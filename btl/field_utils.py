"""Shared date, Israeli ID and medical-code parsing and evidence utilities."""
import re
from copy import deepcopy


# Date utilities
DATE_FIELDS = ('dateOfBirth', 'dateOfInjury', 'formFillingDate', 'formReceiptDateAtClinic')
PARTS = ('day', 'month', 'year')
FULL_DATE = re.compile(r'(?<![0-9])(?:[0-9]{8}|[0-9]{1,2}\s*[/.-]\s*[0-9]{1,2}\s*[/.-]\s*[0-9]{4})(?![0-9])')


def date_path(path):
    prefix, _, part = path.rpartition('.')
    return (prefix, part) if prefix in DATE_FIELDS and part in PARTS else None


def parse_full_date(text):
    """Split explicit dates, retaining invalid calendar values for validation.

    The matched form has a fixed DD/MM/YYYY order. No century is invented.
    """
    text = text.strip().strip('_').strip()
    if re.fullmatch(r'[0-9]{8}', text):
        return dict(zip(PARTS, (text[:2], text[2:4], text[4:])))
    match = re.fullmatch(r'([0-9]{1,2})\s*([/.-])\s*([0-9]{1,2})\s*\2\s*([0-9]{4})', text)
    if match:
        return {'day': match[1].zfill(2), 'month': match[3].zfill(2), 'year': match[4]}
    return None


def component_supported(path, value, text):
    """Check the correct component, rather than any substring of a full date."""
    info = date_path(path)
    if not info or not re.fullmatch(r'[0-9]{1,4}', value):
        return False
    _, part = info
    if part != 'year' and len(value) > 2:
        return False
    def same(a, b):
        return a == b if part == 'year' else int(a) == int(b)
    full = [parse_full_date(m.group()) for m in FULL_DATE.finditer(text)]
    full = [d for d in full if d]
    if full:
        return any(same(value, d[part]) for d in full)
    numbers = re.findall(r'[0-9]+', text)
    if any(same(value, n) for n in numbers if len(n) <= (4 if part == 'year' else 2)):
        return True
    # A single component can also be split into separate digit tokens.
    if re.fullmatch(r'[0-9]+(?:\s+[0-9]+)+', text.strip()):
        joined = ''.join(numbers)
        return len(joined) <= (4 if part == 'year' else 2) and same(value, joined)
    return False


def expand_date_regions(context):
    """Promote a full-date word assigned to one date cell to all three targets.

    Do not create artificial OCR words or source IDs. Keep the original
    candidate and its confidence. Already shared date regions need no change.
    """
    if context.get('status') != 'matched':
        return context
    fields = deepcopy(context.get('fields', {}))
    for name, region in list(fields.items()):
        targets = region.get('targets', [])
        if region.get('kind') != 'word' or len(targets) != 1:
            continue
        info = date_path(targets[0])
        if not info:
            continue
        prefix, _ = info
        full = [c for c in region['candidates'] if parse_full_date(c['text'])]
        if not full:
            continue
        region['candidates'] = [c for c in region['candidates'] if not parse_full_date(c['text'])]
        fields[f'{name}.__full_date'] = {**region, 'targets': [f'{prefix}.{part}' for part in PARTS], 'candidates': full}
    return {**context, 'fields': fields}


def direct_full_date(prefix, groups, owners, sources):
    """Resolve a full date only when all its candidate evidence agrees.

    Competing dates, partial extra candidates, or cross-field ownership are
    left to the selective GPT stage rather than silently overridden.
    """
    paths = {f'{prefix}.{part}' for part in PARTS}
    ids = list(dict.fromkeys(c['source_id'] for path in sorted(paths)
                             for region in groups[path] for c in region['candidates']))
    if not ids:
        return None
    dates = []
    for sid in ids:
        if not owners[sid] <= paths or sources[sid]['kind'] != 'word':
            return None
        parsed = parse_full_date(sources[sid]['text'])
        if parsed is None:
            return None
        dates.append(parsed)
    if any(d != dates[0] for d in dates[1:]):
        return None
    return dates[0], ids


# Israeli ID utilities
def valid_israeli_id(value):
    value = re.sub(r'[\s-]', '', value)
    if not re.fullmatch(r'[0-9]{9}', value) or value == '000000000':
        return False
    digits = [int(c) * (1 + i % 2) for i, c in enumerate(value)]
    return sum(n if n < 10 else n - 9 for n in digits) % 10 == 0


def normalize_id_number(text):
    text = text.strip()
    if re.fullmatch(r'[0-9]{9}', text):
        return text
    corrected = text.replace('O', '0').replace('o', '0')
    if re.fullmatch(r'[0-9]{9}', corrected) and valid_israeli_id(corrected):
        return corrected
    return None


def id_supported(value, text):
    if not re.fullmatch(r'[0-9]{9}', value):
        return False
    # Support individual OCR words, adjacent fragments, and full labelled lines.
    for run in re.findall(r'(?<![\w])[0-9Oo]+(?:[ \t]+[0-9Oo]+)*(?![\w])', text):
        if normalize_id_number(''.join(run.split())) == value:
            return True
    return False


# Medical code utilities
MEDICAL_CODE = 'medicalInstitutionFields.natureOfAccident'
RETIRED_MEDICAL_FIELD = 'medicalInstitutionFields.medicalDiagnoses'
MEDICAL_REGION = 'medical_combined_codes'


def valid_medical_code(value):
    return bool(re.fullmatch(r'[0-9]{1,8}', value))


def ordered_digits(candidates):
    """Reconstruct numeric fragments left to right; return None if not coherent."""
    if not candidates or any(not re.fullmatch(r'[0-9]+', c['text'].strip()) for c in candidates):
        return None
    if len(candidates) > 1:
        if any(c.get('x') is None or c.get('y') is None for c in candidates):
            return None
        if max(c['y'] for c in candidates) - min(c['y'] for c in candidates) > .005:
            return None
        candidates = sorted(candidates, key=lambda c: c['x'])
        if any(b['x'] - a['x'] < .001 for a,b in zip(candidates, candidates[1:])):
            return None
    return ''.join(c['text'].strip() for c in candidates), [c['source_id'] for c in candidates]


def resolve_medical_code(regions, owners):
    if len(regions) != 1:
        return None
    r = regions[0]
    if r['name'] != MEDICAL_REGION or r['kind'] != 'word' or r['targets'] != [MEDICAL_CODE]:
        return None
    if any(owners.get(c['source_id']) != {MEDICAL_CODE} for c in r['candidates']):
        return None
    answer = ordered_digits(r['candidates'])
    return answer if answer and valid_medical_code(answer[0]) else None


def medical_code_supported(value, text):
    """Require an entire numeric value, not a substring of a longer code."""
    if not valid_medical_code(value):
        return False
    text = text.strip()
    if re.fullmatch(r'[0-9]+(?:\s+[0-9]+)*', text):
        return ''.join(text.split()) == value
    # Fallback can cite a line with its printed medical heading. Match only a
    # whole numeric run, including possible space-separated fragments.
    return any(''.join(m.split()) == value for m in re.findall(r'(?<![\w/.-])[0-9]+(?:[ \t]+[0-9]+)*(?![\w/.-])', text))
