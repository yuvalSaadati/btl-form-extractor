"""Selective, evidence-checked GPT extraction after deterministic extraction."""
from collections import defaultdict
from time import perf_counter
import json
from btl.candidate_extraction import (DOMAIN_RULES, ADDRESS_TARGETS,
    check_shape, collect_candidates, extract_from_candidates, grounded, put,
    scoped_schema, shared_date_only)
from btl.compact_ocr import build_targeted_payload
from btl.field_quality import identify_unreliable_fields
from btl.extract import request_json
from btl.field_utils import RETIRED_MEDICAL_FIELD
from btl.field_utils import DATE_FIELDS, PARTS, parse_full_date
from btl.schema import Evidence, Extraction, Form, flatten

SELECTIVE_PROMPT = DOMAIN_RULES + '\n'  + '''
Extract or verify ONLY the field paths in the response schema. Field context includes
an existing deterministic value, reasons for review, candidate IDs and expected
regions. A deterministic proposal is not necessarily correct. Inspect raw OCR.
Each compact source record is [source_id, kind, page, text, x, y, confidence].
Coordinates are normalized 0–1000, top-left origin, and confidence is 0–1000.
Null coordinates/confidence mean unavailable. Expected regions are [x0,y0,x1,y1]
on page 1. Nearby sources are hints; look at the shared source pool for displaced
fields. Sources marked already_used_source_ids support accepted fields: do not
reuse them as values for other fields. For selected checkboxes cite selected mark
and associated label where available. Respect printed labels and preserve zeros.
Do not mix incompatible dates or assign the same street/PO box entry to both.
A single full date source may support its three components. Return the exact value
supported by cited source IDs, or empty if unclear. Do not invent missing values.
'''


def extract_selectively(ocr, deployment=None):
    start = perf_counter()
    direct, trace = extract_from_candidates(ocr)
    direct_seconds = round(perf_counter() - start, 3)
    form = direct.form.model_dump()
    initial = flatten(form)
    evidence = {e.field: list(e.source_ids) for e in direct.evidence}
    paths = [p for p in initial if p != RETIRED_MEDICAL_FIELD]
    groups = collect_candidates(ocr.template_context if ocr.template_context.get('status') == 'matched' else {}, ocr.sources, paths)
    reasons = identify_unreliable_fields(direct, ocr, trace)
    requested = list(reasons)
    raw, rejected, approved = {}, {}, {}
    calls, size, records, llm_seconds = 0, 0, 0, 0.0
    if requested:
        payload, allowed_ids = build_targeted_payload(ocr, requested, groups, direct, reasons)
        size = len(json.dumps(payload, ensure_ascii=False, separators=(',', ':')))
        records = len(payload['sources'])
        if allowed_ids:
            start = perf_counter()
            raw = request_json(payload, scoped_schema(requested), deployment,
                               system=SELECTIVE_PROMPT, name='extract_unreliable_fields')
            calls = 1
            llm_seconds = round(perf_counter() - start, 3)
            check_shape(raw, requested)
            for p,item in raw.items():
                value, ids = item['value'].strip(), list(dict.fromkeys(item['source_ids']))
                if not value:
                    if ids:
                        rejected[p] = {'proposal':item,'reason':'Empty value cites evidence'}
                    continue
                if not set(ids) <= allowed_ids or not grounded(p, value, ids, ocr.sources, groups[p]):
                    rejected[p] = {'proposal':item,'reason':'Value or cited evidence unsupported'}
                    continue
                approved[p] = (value, ids)

    # Preserve accepted fields. Reject cross-field reuse of word/mark sources,
    # including those that were already used by a reliable deterministic field.
    # Perform a second pass if rejection restores a previous source claim.
    def reject(p, reason):
        if p in approved:
            rejected[p] = {'proposal':raw[p], 'reason':reason}
            del approved[p]
    while True:
        count = len(approved)
        claims = defaultdict(set)
        for p in paths:
            value, ids = approved.get(p, (initial[p], evidence.get(p, [])))
            if value:
                for sid in ids:
                    if ocr.sources.get(sid, {}).get('kind') in ('word','selection_mark'):
                        claims[sid].add(p)
        for fields in claims.values():
            if len(fields) > 1 and not shared_date_only(fields):
                for p in fields:
                    reject(p, 'OCR source already supports an unrelated field')
        # Conservatively reject a second value in the shared address region.
        if all(approved.get(p,(initial[p],[]))[0] for p in ADDRESS_TARGETS):
            for p in ADDRESS_TARGETS:
                reject(p,'Shared address cannot populate both street and PO box')
        # Avoid mixing parts of two complete dates across proposals.
        for prefix in DATE_FIELDS:
            date_paths = [f'{prefix}.{part}' for part in PARTS]
            combined = {part: approved.get(p,(initial[p],[]))[0] for part,p in zip(PARTS,date_paths)}
            if not any(p in approved for p in date_paths):
                continue
            def same(part,a,b):
                return a == b or (part != 'year' and a.isascii() and b.isascii() and a.isdigit() and b.isdigit() and int(a)==int(b))
            full = []
            for p in date_paths:
                for sid in approved.get(p,(initial[p],evidence.get(p,[])))[1]:
                    if d := parse_full_date(ocr.sources[sid]['text']):
                        full.append(d)
            if full and not any(all(not combined[k] or same(k,combined[k],d[k]) for k in PARTS) for d in full):
                for p in date_paths:
                    reject(p,'Date components conflict with complete OCR date')
        if len(approved) == count:
            break

    decisions = {}
    for p in paths:
        before = {'value':initial[p], 'source_ids':evidence.get(p,[])}
        if p in approved:
            value,ids = approved[p]
            put(form,p,value)
            evidence[p] = ids
            status = 'gpt_verified' if value==initial[p] else 'gpt_extracted' if not initial[p] else 'gpt_corrected'
        elif p in reasons:
            # Do not erase a literal OCR-supported deterministic value just
            # because GPT could not improve it. Keep it with a review warning.
            status = 'review_retained' if initial[p] else 'unresolved'
        else:
            status = 'direct' if initial[p] else 'resolved_empty'
        decisions[p] = {'deterministic':before, 'gpt':raw.get(p), 'status':status,
                        'reasons':reasons.get(p,[]),
                        'final':{'value':flatten(form)[p], 'source_ids':evidence.get(p,[])}}
    final = Extraction(form=Form.model_validate(form), evidence=[Evidence(field=p,source_ids=ids) for p,ids in evidence.items() if flatten(form)[p]])
    audit = {**trace, 'strategy':'validation_driven_selective_gpt', 'llm_calls':calls,
             'deterministic_form':direct.form.model_dump(), 'deterministic_seconds':direct_seconds,
             'llm_seconds':llm_seconds,'requested_fields':requested,'routing_reasons':reasons,
             'raw_gpt_proposals':raw,'rejected_gpt_fields':rejected,'field_decisions':decisions,
             'payload_characters':size,'payload_source_count':records,
             'deterministic_unresolved_fields':trace['unresolved_fields'],
             'unresolved_fields':[p for p,d in decisions.items() if d['status']=='unresolved'],
             'review_retained_fields':[p for p,d in decisions.items() if d['status']=='review_retained'],
             'gpt_resolved_fields':list(approved)}
    return final,audit
