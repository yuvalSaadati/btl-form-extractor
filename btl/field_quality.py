"""Route missing and questionable deterministic fields, not the entire form."""
import os
from btl.schema import flatten
from btl.validate import validate
from btl.field_utils import DATE_FIELDS, PARTS
from btl.field_utils import RETIRED_MEDICAL_FIELD
from btl.candidate_extraction import ADDRESS_TARGETS


def confidence_threshold(path):
    if path == 'idNumber':
        key, default = 'ID', .95
    elif path in ('accidentDescription', 'accidentAddress', 'injuredBodyPart', 'jobType', 'signature'):
        key, default = 'TEXT', .80
    else:
        key, default = 'DEFAULT', .90
    value = float(os.getenv('BTL_CONFIDENCE_' + key, str(default)))
    if not 0 <= value <= 1:
        raise ValueError('Confidence thresholds must be between zero and one')
    return value


def identify_unreliable_fields(extraction, ocr, trace):
    values = flatten(extraction.form.model_dump())
    ids = {e.field: e.source_ids for e in extraction.evidence}
    empty = set(trace['resolved_empty_fields'])
    reasons = {}
    def add(path, reason):
        if path in values and path != RETIRED_MEDICAL_FIELD:
            if reason not in reasons.setdefault(path, []):
                reasons[path].append(reason)
    for p, value in values.items():
        if p in empty:
            continue
        if not value:
            add(p, 'ambiguous_candidates' if p in trace['ambiguous_fields'] else 'missing_value')
            continue
        scores = [ocr.sources.get(s, {}).get('confidence') for s in ids.get(p, [])]
        if not scores or any(s is None for s in scores):
            add(p, 'unknown_confidence')
        if any(s is not None and s < confidence_threshold(p) for s in scores):
            add(p, 'low_ocr_confidence')
    for issue in validate(extraction, ocr)['issues']:
        field = issue['field']
        if field in DATE_FIELDS:
            for part in PARTS:
                add(f'{field}.{part}', issue['code'])
        elif field not in empty:
            add(field, issue['code'])
    # Related fields need to be evaluated together, not mixed blindly.
    for prefix in DATE_FIELDS:
        group = [f'{prefix}.{part}' for part in PARTS]
        if any(p in reasons for p in group):
            for p in group:
                if p not in reasons:
                    add(p, 'related_date_component')
    if any(p in reasons for p in ADDRESS_TARGETS):
        for p in sorted(ADDRESS_TARGETS):
            if p not in reasons:
                add(p, 'related_shared_address')
    return {p: reasons[p] for p in values if p in reasons}
