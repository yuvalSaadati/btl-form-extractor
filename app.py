import json
import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from btl.pipeline import run
from btl.schema import Form
from btl.evaluate import compare

load_dotenv(Path(__file__).with_name('.env'))
st.set_page_config(page_title='National Insurance Form Extractor', layout='wide')
st.title('National Insurance Form Extractor | חילוץ טפסים')
st.caption('Azure Document Intelligence + Azure OpenAI · Hebrew / English')
st.info('Use only authorized documents. Files are transmitted to the configured Azure resources. Results require human review.')
main = os.getenv('AZURE_OPENAI_DEPLOYMENT', 'gpt-4o')
mini = os.getenv('AZURE_OPENAI_MINI_DEPLOYMENT')
model = st.selectbox('Azure deployment', list(dict.fromkeys([main] + ([mini] if mini else []))))
with st.expander('Reference template: BTL-283'):
    st.image(str(Path(__file__).parent/'templates'/'283_regions.png'), caption='Blue: text regions · Green: selection marks', width=650)
file = st.file_uploader('Upload a PDF or JPG', type=['pdf','jpg','jpeg'])
if file:
    import hashlib
    key = (hashlib.sha256(file.getvalue()).hexdigest(), model)
    if st.session_state.get('result_key') != key:
        st.session_state.pop('result', None)
        st.session_state.pop('result_key', None)
    if file.type.startswith('image/'):
        st.image(file.getvalue(), width=450)
    if st.button('Extract fields', type='primary'):
        st.session_state.pop('result', None)
        try:
            with st.spinner('Analyzing document and extracting fields…'):
                st.session_state.result = run(file.getvalue(), model)
                st.session_state.result_key = key
        except KeyError as e:
            st.error(f'Missing configuration: {e.args[0]}')
        except Exception as e:
            st.error(f'Extraction failed ({type(e).__name__}). Check file, Azure configuration, deployment and permissions. Sensitive error payloads are not displayed.')
    if 'result' in st.session_state:
        form, report, ocr, evidence = st.session_state.result
        st.caption(f"OCR: {report['ocr_seconds']}s | Extraction: {report['extraction_seconds']}s | Template: {report['template_status']}")
        if report['template_status'] == 'fallback':
            st.warning('Template not matched; the selective GPT stage requests all active fields using compact OCR context. ' + report['template_reason'])
        a,b,c = st.columns(3)
        a.metric('Fields populated', f"{report['filled_fields']}/{report['total_fields']}")
        r = report['text_evidence_match_rate']
        b.metric('OCR text match', f'{r:.0%}' if r is not None else 'N/A')
        c.metric('Validation warnings', len(report['issues']))
        if report['needs_review']:
            st.warning('Manual review recommended. Fill rate and OCR match are not accuracy scores.')
        out, recon, val, raw, spatial, ev = st.tabs(['Extracted JSON','Extraction decisions','Validation','OCR output','Mapped fields','Ground truth evaluation'])
        with out:
            st.json(form, expanded=True)
            st.download_button('Download JSON', json.dumps(form, ensure_ascii=False, indent=2), 'extracted.json', 'application/json')
        with recon:
            trace = report['candidate_extraction']
            st.caption(f"GPT calls: {trace['llm_calls']} | Requested fields: {len(trace['requested_fields'])} | Compact source records: {trace['payload_source_count']} | Payload characters: {trace['payload_characters']}")
            st.dataframe([{'field': p, 'deterministic': d['deterministic']['value'], 'GPT': (d['gpt'] or {}).get('value', 'Not requested'), 'final': d['final']['value'], 'status': d['status'], 'routing reasons': ', '.join(d['reasons'])} for p, d in trace['field_decisions'].items()], use_container_width=True)
            with st.expander('Deterministic JSON before GPT'):
                st.json(trace['deterministic_form'])
            with st.expander('GPT responses (requested fields only)'):
                st.json(trace['raw_gpt_proposals'])
        with val:
            st.caption(report['signature_note'])
            st.dataframe(report['issues'], use_container_width=True)
            with st.expander('Selective extraction trace'):
                st.json(report['candidate_extraction'])
            with st.expander('All missing fields'):
                st.write(report['missing_fields'])
            with st.expander('Field evidence'):
                st.json([{'field': e.field, 'sources': {i: ocr.sources.get(i) for i in e.source_ids}} for e in evidence])
            st.download_button('Download report', json.dumps(report, ensure_ascii=False, indent=2), 'validation.json', 'application/json')
        with raw:
            st.text_area('OCR markdown (raw)', ocr.markdown, height=400, disabled=True)
            with st.expander('Layout sources'):
                st.json(ocr.sources)
        with spatial:
            if ocr.template_context:
                st.write({k:v for k,v in ocr.template_context.items() if k!='fields'})
                st.json(ocr.template_context.get('fields', {}), expanded=False)
            else:
                st.info('No template mapping available.')
        with ev:
            truth = st.file_uploader('Upload manually verified expected JSON', type=['json'], key='truth')
            if truth:
                try:
                    expected = Form.model_validate_json(truth.getvalue()).model_dump()
                    st.json(compare(form, expected))
                except Exception:
                    st.error('Expected JSON must match the required form schema.')
else:
    st.session_state.pop('result', None)
    st.session_state.pop('result_key', None)
