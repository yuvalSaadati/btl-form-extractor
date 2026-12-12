import pytest
from btl.ocr import OCRResult
from btl.schema import flatten
from btl.field_utils import DATE_FIELDS, parse_full_date, component_supported, expand_date_regions
from btl.candidate_extraction import extract_from_candidates
from btl.validate import validate
import btl.selective_extraction as selective_extraction


def make_ocr(entries):
    sources, fields = {}, {}
    for name, targets, sid, text in entries:
        sources[sid] = {'kind': 'word', 'page': 1, 'text': text, 'confidence': .977}
        fields[name] = {'kind': 'word', 'targets': targets, 'label': None,
                        'candidates': [{'source_id': sid, 'text': text, 'confidence': .977, 'x': .35, 'y': .355}]}
    return OCRResult('', sources, template_context={'status': 'matched', 'fields': fields})


@pytest.mark.parametrize('prefix', DATE_FIELDS)
@pytest.mark.parametrize('raw', ['05041981', '05/04/1981', '5-4-1981'])
def test_full_date_direct(prefix, raw, monkeypatch):
    path = prefix + '.month'
    ocr = make_ocr([(path, [path], 'p1-w43', raw)])
    extracted, trace = extract_from_candidates(ocr)
    assert extracted.form.model_dump()[prefix] == {'day': '05', 'month': '04', 'year': '1981'}
    assert trace['llm_calls'] == 0
    assert set(trace['direct_fields']) == {prefix + '.' + k for k in ('day', 'month', 'year')}
    assert trace['used_source_ids'] == ['p1-w43']
    assert all(e.source_ids == ['p1-w43'] for e in extracted.evidence)
    assert len(extracted.evidence) == 3
    report = validate(extracted, ocr)
    assert report['text_evidence_match_rate'] == 1
    assert not any(i['code'] in ('region_value_not_matched', 'text_not_matched') for i in report['issues'])
    assert ocr.sources['p1-w43']['text'] == raw
    assert expand_date_regions(ocr.template_context) == ocr.template_context


def test_invalid_date_preserved_and_warned(monkeypatch):
    p = 'dateOfBirth.month'
    ocr = make_ocr([(p, [p], 'w', '31022025')])
    extracted, _ = extract_from_candidates(ocr)
    assert extracted.form.dateOfBirth.day == '31'
    assert extracted.form.dateOfBirth.month == '02'
    assert any(i['code'] == 'invalid_date' for i in validate(extracted, ocr)['issues'])


def test_conflicting_injury_dates_not_direct(monkeypatch):
    prefix = 'dateOfInjury'
    parts = [prefix + '.' + k for k in ('day', 'month', 'year')]
    ocr = make_ocr([(parts[1], [parts[1]], 'w1', '05042024'),
                    ('injury_date_repeat', parts, 'w2', '06042024')])
    extracted, trace = extract_from_candidates(ocr)
    assert not set(parts) & set(trace['direct_fields'])
    assert not any(extracted.form.dateOfInjury.model_dump().values())


def test_single_partial_date_component_still_direct(monkeypatch):
    p = 'dateOfBirth.month'
    ocr = make_ocr([(p, [p], 'w', '04')])
    extracted, trace = extract_from_candidates(ocr)
    assert extracted.form.dateOfBirth.model_dump() == {'day': '', 'month': '04', 'year': ''}
    assert trace['direct_fields'] == [p]


def test_wrong_component_not_grounded():
    assert component_supported('dateOfBirth.month', '04', '05041981')
    assert not component_supported('dateOfBirth.month', '05', '05041981')
    assert not component_supported('dateOfBirth.year', '198', '05041981')
    assert not component_supported('dateOfBirth.day', '19', '05041981')
    assert parse_full_date('0504198') is None
    assert parse_full_date('123456789') is None


def test_unmatched_fallback_full_date_evidence(monkeypatch):
    ocr = OCRResult('', {'w': {'kind': 'word', 'page': 1, 'text': '05041981'}})
    def fake(payload, schema, deployment=None, *, system, name):
        assert name == 'extract_unreliable_fields'
        ans = {p: {'value': '', 'source_ids': []} for p in schema['properties']}
        for part, value in parse_full_date('05041981').items():
            ans['dateOfBirth.' + part] = {'value': value, 'source_ids': ['w']}
        return ans
    monkeypatch.setattr(selective_extraction, 'request_json', fake)
    extracted, trace = selective_extraction.extract_selectively(ocr)
    assert extracted.form.dateOfBirth.model_dump() == parse_full_date('05041981')
    assert trace['llm_calls'] == 1
    assert validate(extracted, ocr)['text_evidence_match_rate'] == 1
