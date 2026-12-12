"""Unified validation-driven selective GPT pipeline."""
from copy import deepcopy
from time import perf_counter
from btl.ocr import analyze_document
from btl.validate import validate
from btl.region_mapper import map_fields
from btl.selective_extraction import extract_selectively


def run_from_ocr(ocr, deployment=None):
    ocr = deepcopy(ocr)
    t = perf_counter()
    ocr.template_context = map_fields(ocr)
    extraction, trace = extract_selectively(ocr, deployment)
    report = validate(extraction, ocr)
    for path in trace['review_retained_fields']:
        report['issues'].append({'field':path,'code':'selective_review_retained', 'message':'GPT did not provide a supported improvement; original value retained for manual review.'})
    for path,item in trace['rejected_gpt_fields'].items():
        report['issues'].append({'field':path,'code':'selective_gpt_rejected','message':item['reason']})
    report['needs_review'] = report['needs_review'] or bool(report['issues'])
    report['candidate_extraction'] = trace
    report['template_status'] = ocr.template_context.get('status')
    report['template_reason'] = ocr.template_context.get('reason', '')
    report['extraction_seconds'] = round(perf_counter()-t,3)
    return extraction.form.model_dump(), report, ocr, extraction.evidence


def run(data, deployment=None):
    t = perf_counter()
    ocr = analyze_document(data)
    duration = round(perf_counter()-t,3)
    result = run_from_ocr(ocr,deployment)
    result[1]['ocr_seconds'] = duration
    return result
