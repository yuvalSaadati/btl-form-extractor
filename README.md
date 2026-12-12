# BTL-283 Form Extraction

Extract structured data from Israeli National Insurance BTL-283 forms (PDF/JPEG) with Hebrew or English values. The project uses Azure Document Intelligence, the native Azure OpenAI Python SDK, Pydantic and Streamlit. No additional cloud resources or orchestration frameworks are required.

## 1. Setup

From the project root, using Windows PowerShell and Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-notebook.txt
Copy-Item .env.example .env
```

If `.env` already exists, keep it instead of copying the example. Configure the existing Azure resources:

```ini
AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT=<endpoint>
AZURE_DOCUMENT_INTELLIGENCE_KEY=<key>
AZURE_OPENAI_ENDPOINT=<endpoint>
AZURE_OPENAI_API_KEY=<key>
AZURE_OPENAI_API_VERSION=2024-10-21
AZURE_OPENAI_DEPLOYMENT=gpt-4o
AZURE_OPENAI_MINI_DEPLOYMENT=gpt-4o-mini
AZURE_OPENAI_RESPONSE_MODE=json_schema
```

Use your actual deployment names and supported API version. Do not commit credentials or evaluation reports containing personal information.

## 2. Run the application

```powershell
python -m streamlit run app.py
```

Open http://localhost:8501, upload a form, select the deployment and extract its fields. The UI presents the final JSON, extraction decisions, OCR evidence and validation warnings.

## 3. Extraction and validation

The pipeline uses deterministic extraction first and GPT only when necessary:

1. **OCR:** Azure Document Intelligence `prebuilt-layout` extracts text, coordinates, confidence scores and selection marks.
2. **Template mapping:** Match the document to the calibrated BTL-283 template and associate OCR sources with field regions. If matching fails, use compact OCR context for GPT extraction.
3. **Deterministic extraction:** Resolve fields by location, reconstruct Hebrew text, dates, numeric codes and selected checkboxes.
4. **Field quality assessment:** Route missing, ambiguous or unreliable fields to GPT. Initial confidence thresholds are 0.95 for ID, 0.90 for default fields and 0.80 for free text; these are configurable heuristics.
5. **Selective GPT extraction:** Send only requested field paths, candidate evidence and compact OCR context in at most one logical GPT request per document. Reliable deterministic fields cannot be overwritten.
6. **Merge and validate:** Check GPT evidence against original OCR, reject unsupported proposals and return structured JSON with a separate review report.

Validation checks include Israeli ID format and checksum (including checksum-supported O/o-to-zero OCR correction), calendar dates and date ordering, phone and time formats, selected checkboxes, missing core fields, spatial consistency, evidence IDs and confidence. The combined medical code is stored in `natureOfAccident` as 1–8 digits; `medicalDiagnoses` stays empty for schema compatibility. The output contains 35 string leaf fields. Invalid or uncertain values are flagged for review rather than silently invented; graphical signatures require visual verification.

## 4. Run tests and evaluation

The bundled sample dataset contains 14 labeled synthetic documents, covering Hebrew and English, complete, partial, PO box, invalid, scanned, rotated and blank forms. Each document is paired with a ground-truth JSON of the same base filename.

```powershell
python -m pytest -q
python -m btl.evaluate --data datasets/sample/documents --expected datasets/sample/ground_truth --deployment gpt-4o --output evaluation_gpt4o.json
python -m btl.evaluate --data datasets/sample/documents --expected datasets/sample/ground_truth --deployment gpt-4o-mini --output evaluation_gpt4o_mini.json
```


## 5. Evaluation results: GPT-4o vs GPT-4o Mini

Source: executed outputs in `btl_model_comparison.ipynb`. Both deployments evaluated all 14 documents (490 field instances, including correctly empty fields); no documents were skipped. Both had identical deterministic metrics and requested field sets, with 243 field instances routed to GPT in each run.

| Metric | Deterministic only | GPT-4o pipeline | GPT-4o Mini pipeline |
|---|---:|---:|---:|
| Exact field accuracy | 81.63% | **94.29%** | 81.63% |
| Nonempty precision | 96.84% | 96.02% | 96.84% |
| Nonempty recall | 75.41% | **92.35%** | 75.41% |
| F1 | 84.79% | **94.15%** | 84.79% |
| Correct fields | 400/490 | **462/490** | 400/490 |
| Deterministic errors corrected | — | **62** | 0 |
| New errors introduced | — | 0 | 0 |
| Accuracy on jointly requested fields | — | **90.12%** | 64.61% |
| Mean GPT request time | — | 11.54 s | **9.47 s** |
| Mean end-to-end time | — | 30.27 s | **28.64 s** |

Accuracy measures matching field values over all fields; precision and recall focus on nonempty values, and F1 combines precision and recall. Metrics are micro-aggregated over paired documents.

**Conclusion:** GPT-4o improved exact accuracy by 12.65 percentage points over the deterministic baseline, correcting 62 errors without introducing new ones. Mini did not improve final accuracy in this experiment. The largest gap was on the two rotated forms, which accounted for 59 of the 62 additional correct fields obtained with GPT-4o. Mini was faster on average, but its recall was substantially lower. GPT-4o is the preferred deployment for this dataset.
