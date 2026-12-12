"""Deterministic template extraction; no model requests.

Only leaf paths are routed; a region may map to multiple leaf paths. Source IDs
are preserved throughout. No network requests are made by the direct stage.
"""
from collections import defaultdict
import re
from btl.extract import SYSTEM
from btl.schema import Evidence, Extraction, Form, blank_form, flatten
from btl.validate import normalized
from btl.field_utils import normalize_id_number, id_supported
from btl.field_utils import (MEDICAL_CODE, RETIRED_MEDICAL_FIELD, MEDICAL_REGION,
                         resolve_medical_code, medical_code_supported, ordered_digits)
from btl.field_utils import (DATE_FIELDS, date_path, component_supported,
                       expand_date_regions, direct_full_date)

# These shared regions require interpretation even if they have just one word.
INTERPRET_REGIONS = {'street_or_poBox', 'injury_date_repeat',
                     'accidentLocation.other_text', 'medical.checked'}
# A conservative subset of common printed labels; not an exhaustive label detector.
PRINTED_LABELS = {'שם משפחה','שם פרטי','ת.ז.','ת.ז','מספר זהות','מין','יום','חודש','שנה',
                  'רחוב','תא דואר','רחוב / תא דואר','מספר בית','מס\' בית','כניסה','דירה',
                  'ישוב','יישוב','מיקוד','טלפון קווי','טלפון נייד','סוג העבודה','חתימה',
                  'תאריך הפגיעה','תאריך לידה','האיבר שנפגע','שם המבקש','כתובת מקום התאונה',
                  'last name','first name','id number','signature','day','month','year',
                  'מהות התאונה (אבחנות רפואיות)', 'אבחנות רפואיות','מהות התאונה',
                  'תיאור התאונה','נסיבות הפגיעה','תאריך מילוי הטופס','תאריך קבלת הטופס בקופה'}
LABELS = {normalized(x) for x in PRINTED_LABELS}

# Reuse the shared domain rules for both scoped requests.
DOMAIN_RULES = SYSTEM.replace(
    'Return exactly the requested JSON object.', 'Return only the requested field paths.')


def usable(region, candidate, sources):
    sid = candidate.get('source_id')
    if sid not in sources:
        return False
    text = str(candidate.get('text', '')).strip()
    if region['kind'] == 'selection_mark':
        return text == 'selected' and bool(region.get('label')) and region['name'] != 'medical.checked'
    return bool(normalized(text)) and normalized(text) not in LABELS


def collect_candidates(context, sources, paths):
    """Index usable regions by actual schema leaf, not by region name."""
    groups = {path: [] for path in paths}
    for name, config in context.get('fields', {}).items():
        region = {'name': name, 'kind': config['kind'], 'label': config.get('label'),
                  'targets': config['targets']}
        region['candidates'] = [c for c in config['candidates'] if usable(region, c, sources)]
        if not region['candidates']:
            continue
        for path in region['targets']:
            if path in groups:
                groups[path].append(region)
    return groups


def scoped_schema(paths):
    """Only requested dotted leaf paths appear in the strict output schema."""
    item = {'type': 'object', 'properties': {'value': {'type': 'string'},
            'source_ids': {'type': 'array', 'items': {'type': 'string'}}},
            'required': ['value', 'source_ids'], 'additionalProperties': False}
    return {'type': 'object', 'properties': {path: item for path in paths},
            'required': list(paths), 'additionalProperties': False}


def check_shape(answer, paths):
    if not isinstance(answer, dict) or set(answer) != set(paths):
        raise ValueError('Scoped extraction returned unexpected or missing fields')
    for item in answer.values():
        if (not isinstance(item, dict) or set(item) != {'value', 'source_ids'}
                or not isinstance(item['value'], str) or not isinstance(item['source_ids'], list)
                or not all(isinstance(x, str) for x in item['source_ids'])):
            raise ValueError('Invalid scoped extraction item')


ADDRESS_TARGETS = {'address.street', 'address.poBox'}
PO_BOX_PATTERN = re.compile(
    r'(?:תא\s+דואר|ת\.?\s*ד\.?|P\.?\s*O\.?\s*Box)'
    r'\s*[:.]?\s*([0-9]+)', re.IGNORECASE
)
PO_BOX_LABELS = {normalized(s) for s in (
    'PO Box', 'PO', 'Box', 'תא דואר', 'ת.ד.', 'תיבת דואר', 'דואר', 'תא'
)}


def resolve_street_or_pobox(groups, owners):
    """Resolve a clearly classified shared address region as a single decision.

    Return (chosen field, value, source IDs), or None for ambiguous input.
    A plain alphabetic singleton is a street heuristic, not proof of a street.
    """
    street_regions = groups.get('address.street', [])
    box_regions = groups.get('address.poBox', [])
    if len(street_regions) != 1 or street_regions != box_regions:
        return None
    region = street_regions[0]
    if (region['name'] != 'street_or_poBox' or region['kind'] != 'word'
            or set(region['targets']) != ADDRESS_TARGETS):
        return None
    candidates = region['candidates']
    if not candidates or any(owners.get(c['source_id']) != ADDRESS_TARGETS
                             for c in candidates):
        return None
    # PO box markers can be split into multiple OCR words. Try the two
    # horizontal reading orders; accept only one unique explicit match.
    ordered = sorted(candidates, key=lambda c: c.get('x', 0))
    matches = {}
    for sequence in (ordered, list(reversed(ordered)), candidates):
        text = ' '.join(c['text'].strip() for c in sequence)
        match = PO_BOX_PATTERN.fullmatch(text)
        if match:
            matches[match.group(1)] = [c['source_id'] for c in sequence]
    if len(matches) == 1:
        value, ids = next(iter(matches.items()))
        return 'address.poBox', value, ids
    if matches or len(candidates) != 1:
        return None
    c = candidates[0]
    text = c['text'].strip()
    if (re.fullmatch(r'[א-תA-Za-z\s]+', text)
            and normalized(text) not in PO_BOX_LABELS | LABELS):
        return 'address.street', text, [c['source_id']]
    return None


def resolve_single_value(path, regions, owners):
    """Only an unshared, unambiguous, non-placeholder singleton is direct."""
    if len(regions) != 1:
        return None
    r = regions[0]
    if len(r['candidates']) != 1 or len(r['targets']) != 1 or r['name'] in INTERPRET_REGIONS:
        return None
    c = r['candidates'][0]
    if len(owners[c['source_id']]) != 1:
        return None
    text = c['text'].strip()
    if r['kind'] == 'selection_mark':
        if r['name'] == 'accidentLocation.other':
            return None
        return r['label'], [c['source_id']]
    if path in ('mobilePhone', 'landlinePhone') and text == '0':
        return None
    # A singleton can be part of a number or a combined date, not necessarily complete.
    if path == 'idNumber':
        text = normalize_id_number(text)
        if text is None:
            return None
    if path in ('mobilePhone', 'landlinePhone') and not re.fullmatch(r'(?:0[0-9]{8,9}|\+972[0-9]{8,9})', re.sub(r'[\s()-]', '', text)):
        return None
    if path.endswith(('.day', '.month')) and not re.fullmatch(r'[0-9]{1,2}', text):
        return None
    if path.endswith('.year') and not re.fullmatch(r'[0-9]{1,4}', text):
        return None
    return text, [c['source_id']]



MULTI_WORD_FIELDS = {
    'firstName', 'lastName', 'address.city', 'jobType',
    'accidentAddress', 'injuredBodyPart', 'accidentDescription',
}
MULTI_LINE_FIELDS = {'accidentDescription'}
LINE_TOLERANCE = 0.005


def _reconstruct_words(path, regions, owners, *, multiline=False):
    """Reconstruct spatially ordered, exclusively owned text fragments.

    This is a conservative reading-order heuristic, not semantic validation.
    Ambiguous mixed-script, overlapping-center or non-text inputs fall back.
    """
    if not regions:
        return None
    candidates = {}
    for region in regions:
        if (region['kind'] != 'word' or region['targets'] != [path]
                or region['name'] in INTERPRET_REGIONS):
            return None
        for c in region['candidates']:
            sid = c['source_id']
            text = c['text'].strip()
            if (owners.get(sid) != {path} or not normalized(text)
                    or normalized(text) in LABELS
                    or c.get('x') is None or c.get('y') is None):
                return None
            if sid in candidates and candidates[sid] != c:
                return None
            candidates[sid] = c
    if len(candidates) < 2:
        return None
    lines = []
    for c in sorted(candidates.values(), key=lambda c: c['y']):
        if not lines or c['y'] - lines[-1][0]['y'] > LINE_TOLERANCE:
            lines.append([c])
        else:
            lines[-1].append(c)
    if not multiline and len(lines) != 1:
        return None
    values, ids = [], []
    for line in lines:
        text = ' '.join(c['text'] for c in line)
        hebrew = bool(re.search(r'[א-ת]', text))
        english = bool(re.search(r'[A-Za-z]', text))
        if hebrew == english:  # mixed scripts or no identifiable direction
            return None
        ordered = sorted(line, key=lambda c: c['x'], reverse=hebrew)
        if any(abs(a['x'] - b['x']) < 0.001 for a, b in zip(ordered, ordered[1:])):
            return None  # cannot establish distinct reading positions
        values.append(' '.join(c['text'].strip() for c in ordered))
        ids.extend(c['source_id'] for c in ordered)
    return ' '.join(values), ids


def resolve_multi_word_value(path, region, owners):
    if path not in MULTI_WORD_FIELDS:
        return None
    return _reconstruct_words(path, [region], owners)


def resolve_multiline_value(path, regions, owners):
    if path not in MULTI_LINE_FIELDS:
        return None
    return _reconstruct_words(path, regions, owners, multiline=True)


def direct_value(path, regions, owners):
    """Route singleton, multiline and multi-word cases independently."""
    if path == MEDICAL_CODE:
        return resolve_medical_code(regions, owners)
    if path == RETIRED_MEDICAL_FIELD:
        return None
    if len(regions) == 1 and len(regions[0]['candidates']) == 1:
        return resolve_single_value(path, regions, owners)
    if path in MULTI_LINE_FIELDS:
        return resolve_multiline_value(path, regions, owners)
    if len(regions) == 1:
        return resolve_multi_word_value(path, regions[0], owners)
    return None


def grounded(path, value, ids, sources, regions=()):
    """Reject unknown/irrelevant IDs and obvious unsupported values; not a proof of accuracy."""
    if not value.strip() or not ids or any(i not in sources for i in ids):
        return False
    target = normalized(value)
    if not target or target in LABELS:
        return False
    if path in ('mobilePhone', 'landlinePhone') and target == '0':
        return False
    selected = [r['label'] for r in regions if r['kind'] == 'selection_mark'
                and any(c['source_id'] in ids and c['text'] == 'selected' for c in r['candidates'])]
    if any(target == normalized(label or '') for label in selected):
        return True
    text = ' '.join(sources[i]['text'] for i in ids if sources[i]['kind'] != 'selection_mark')
    if path == RETIRED_MEDICAL_FIELD:
        return False
    if path == 'idNumber':
        return id_supported(value, text)
    if path == MEDICAL_CODE:
        # Do not let GPT truncate a coherent longer code or choose a substring.
        for r in regions:
            if r['name'] == MEDICAL_REGION and r['kind'] == 'word':
                full = ordered_digits(r['candidates'])
                if full and value != full[0]:
                    return False
        return medical_code_supported(value, text)
    if date_path(path):
        return component_supported(path, value, text)
    if path in ('gender', 'accidentLocation', 'medicalInstitutionFields.healthFundMember'):
        # A checkbox-derived answer requires a selected mark, not just a printed label.
        # For accidentLocation free text, allow textual evidence from the other-text region.
        if not any(sources[i]['kind'] == 'selection_mark' and sources[i]['text'] == 'selected' for i in ids):
            if path != 'accidentLocation' or not any(r['name'] == 'accidentLocation.other_text' for r in regions):
                return False
    return target in normalized(text)


def put(form, path, value):
    keys = path.split('.')
    node = form
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value


def shared_date_only(paths):
    return len({p.rsplit('.', 1)[0] for p in paths}) == 1 and all(p.endswith(('.day','.month','.year')) for p in paths)


def extract_from_candidates(ocr):
    """Produce the independent, location-based extraction only."""
    matched = ocr.template_context.get('status') == 'matched'
    ocr.template_context = expand_date_regions(ocr.template_context)
    form = blank_form().model_dump()
    paths = [p for p in flatten(form) if p != RETIRED_MEDICAL_FIELD]
    groups = collect_candidates(ocr.template_context if matched else {}, ocr.sources, paths)
    owners = defaultdict(set)
    for path, regions in groups.items():
        for r in regions:
            for c in r['candidates']:
                owners[c['source_id']].add(path)
    evidence = []
    used = set()
    stages = {}
    ambiguous = {}
    resolved_empty = {RETIRED_MEDICAL_FIELD}

    def accept(path, value, ids, stage):
        put(form, path, value)
        ids = list(dict.fromkeys(ids))
        evidence.append(Evidence(field=path, source_ids=ids))
        used.update(ids)
        stages[path] = stage

    # Resolve full dates atomically before the single-field loop.
    for prefix in DATE_FIELDS:
        answer = direct_full_date(prefix, groups, owners, ocr.sources)
        if answer is None:
            continue
        parts, ids = answer
        if all(grounded(f'{prefix}.{part}', value, ids, ocr.sources, groups[f'{prefix}.{part}'])
               for part, value in parts.items()):
            for part, value in parts.items():
                accept(f'{prefix}.{part}', value, ids, 'direct')

    # Treat street/PO box as one mutually exclusive physical region.
    address_answer = resolve_street_or_pobox(groups, owners)
    if address_answer:
        path, value, ids = address_answer
        if grounded(path, value, ids, ocr.sources, groups[path]):
            accept(path, value, ids, 'direct')
            resolved_empty.update(ADDRESS_TARGETS - {path})

    for path, regions in groups.items():
        if path in stages or path in resolved_empty or not regions:
            continue
        answer = direct_value(path, regions, owners)
        if answer and grounded(path, *answer, ocr.sources, regions):
            accept(path, *answer, 'direct')
        else:
            ambiguous[path] = regions

    trace = {'llm_calls': 0, 'direct_fields': [p for p in paths if p in stages],
             'ambiguous_fields': list(ambiguous), 'used_source_ids': sorted(used),
             'resolved_empty_fields': sorted(resolved_empty),
             'unresolved_fields': [p for p in paths if p not in stages and p not in resolved_empty]}
    return Extraction(form=Form.model_validate(form), evidence=evidence), trace
