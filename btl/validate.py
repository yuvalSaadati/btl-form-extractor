from datetime import date
import re
import unicodedata
from btl.schema import flatten
from btl.field_utils import id_supported, valid_israeli_id
from btl.field_utils import MEDICAL_CODE, RETIRED_MEDICAL_FIELD, valid_medical_code, medical_code_supported

from btl.field_utils import DATE_FIELDS, date_path, component_supported, expand_date_regions
CORE = ('lastName', 'firstName', 'idNumber', 'dateOfInjury.day', 'dateOfInjury.month', 'dateOfInjury.year')

def normalized(s):
    return ''.join(c for c in unicodedata.normalize('NFKC', s).casefold() if c.isalnum())

def validate(extraction, ocr):
    form = extraction.form.model_dump()
    fields = flatten(form)
    filled = {k: v for k, v in fields.items() if v.strip()}
    issues = []
    def warn(path, code, message):
        issues.append({'field': path, 'code': code, 'message': message})
    spatial = expand_date_regions(ocr.template_context)
    evidence = {}
    for e in extraction.evidence:
        if e.field not in filled:
            warn(e.field, 'unexpected_evidence', 'Evidence path not a filled field.')
            continue
        evidence.setdefault(e.field, []).extend(e.source_ids)
    matched = 0
    for path, value in filled.items():
        ids = evidence.get(path, [])
        if not ids or any(i not in ocr.sources for i in ids):
            warn(path, 'missing_or_invalid_evidence', 'Source references missing or invalid.')
            continue
        sources = [ocr.sources[i] for i in ids]
        joined = ' '.join(s['text'] for s in sources)
        target = normalized(value)
        # Leading zero may be omitted by the model for individual day/month values.
        match = bool(target) and target in normalized(joined)
        # Template-derived checkbox labels are grounded by their mapped selected mark.
        if spatial.get('status') == 'matched':
            match = match or any(
                path in region['targets'] and region['kind'] == 'selection_mark'
                and target == normalized(region.get('label') or '')
                and any(c['source_id'] in ids and c['text'] == 'selected'
                        and ocr.sources[c['source_id']]['text'] == 'selected'
                        for c in region['candidates'])
                for region in spatial['fields'].values()
            )
        if path == 'idNumber':
            match = id_supported(value, joined)
            if match and not normalized(value) in normalized(joined):
                warn(path, 'id_ocr_normalized', 'Checksum-supported O/o to zero OCR normalization; review original characters.')
        if date_path(path):
            match = component_supported(path, value, joined)
        if path == MEDICAL_CODE:
            match = medical_code_supported(value, joined)
        if match:
            matched += 1
        else:
            warn(path, 'text_not_matched', 'Value not found literally in cited OCR; review source.')
        if any(s.get('confidence') is not None and s['confidence'] < 0.75 for s in sources):
            warn(path, 'low_ocr_confidence', 'At least one cited line or mark has low OCR confidence.')
        if path == 'gender' and any(s['kind'] == 'selection_mark' for s in sources) and not any(s['kind'] == 'selection_mark' and s['text'] == 'selected' for s in sources):
            warn(path, 'unchecked_option', 'No selected mark among cited sources.')
    if spatial.get('status') == 'matched':
        for path,value in filled.items():
            regions = [r for r in spatial['fields'].values() if path in r['targets']]
            if not regions:
                continue
            words = [c['text'] for r in regions if r['kind']=='word' for c in r['candidates']]
            selected = [r['label'] for r in regions if r['kind']=='selection_mark' and any(c['text']=='selected' for c in r['candidates'])]
            supported = normalized(value) in normalized(' '.join(words + selected))
            if path == 'idNumber':
                supported = id_supported(value, ' '.join(words))
            if date_path(path):
                supported = component_supported(path, value, ' '.join(words))
            if path == MEDICAL_CODE:
                candidates = [c for r in regions if r['kind'] == 'word' for c in r['candidates']]
                ordered = sorted(candidates, key=lambda c: c.get('x', 0))
                supported = medical_code_supported(value, ' '.join(c['text'] for c in ordered))
            if not supported:
                warn(path,'region_value_not_matched','Value not found in expected region candidates; check alignment, OCR and field assignment.')
    for path in CORE:
        if path not in filled:
            warn(path, 'missing_core_field', 'Core field absent or unreadable; review document.')
    if form['medicalInstitutionFields']['medicalDiagnoses']:
        warn(RETIRED_MEDICAL_FIELD, 'reserved_field_nonempty', 'Use natureOfAccident only; medicalDiagnoses must be empty.')
    code = form['medicalInstitutionFields']['natureOfAccident']
    if code and not valid_medical_code(code):
        warn(MEDICAL_CODE, 'invalid_medical_code', 'Expected 1–8 ASCII digits, preserving leading zeros.')
    if form['idNumber'] and not valid_israeli_id(form['idNumber']):
        warn('idNumber', 'invalid_id', 'Expected nine-digit Israeli ID with valid checksum.')
    for path in ('landlinePhone', 'mobilePhone'):
        if form[path] and not re.fullmatch(r'(?:0[0-9]{8,9}|\+972[0-9]{8,9})', re.sub(r'[\s()\-]', '', form[path])):
            warn(path, 'phone_format', 'Unexpected Israeli phone format; review.')
    parsed = {}
    for path in DATE_FIELDS:
        d = form[path]
        if not any(d.values()):
            continue
        if not all(d.values()):
            warn(path, 'partial_date', 'Date is partially populated.')
        try:
            for k, limits in [('day', (1, 31)), ('month', (1, 12)), ('year', (1, 9999))]:
                if d[k] and (not d[k].isascii() or not d[k].isdigit() or not limits[0] <= int(d[k]) <= limits[1]):
                    raise ValueError()
            if d['year'] and len(d['year']) != 4:
                warn(path, 'ambiguous_year', 'Year is not four digits; century not assumed.')
            elif all(d.values()):
                parsed[path] = date(int(d['year']), int(d['month']), int(d['day']))
                if parsed[path] > date.today():
                    warn(path, 'future_date', 'Date is in the future.')
        except ValueError:
            warn(path, 'invalid_date', 'Invalid date component or calendar date.')
    for a, b in [('dateOfBirth', 'dateOfInjury'), ('dateOfInjury', 'formFillingDate'), ('dateOfInjury', 'formReceiptDateAtClinic')]:
        if a in parsed and b in parsed and parsed[a] > parsed[b]:
            warn(b, 'date_order', f'Date precedes {a}.')
    if form['timeOfInjury'] and not re.fullmatch(r'(?:[01]?[0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9])?', form['timeOfInjury'].strip()):
        warn('timeOfInjury', 'time_format', 'Expected 24-hour HH:MM; review original notation.')
    return {'total_fields': len(fields), 'filled_fields': len(filled), 'field_fill_rate': len(filled)/len(fields), 'missing_fields': [k for k in fields if k not in filled], 'text_evidence_match_rate': matched/len(filled) if filled else None, 'needs_review': bool(issues) or not form['signature'], 'signature_note': 'OCR cannot reliably establish whether a graphical signature is present; visually review.', 'issues': issues}
