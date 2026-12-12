import random
import re
import pytest
from btl import candidate_extraction as candidate, selective_extraction
from btl.ocr import OCRResult
from btl.field_utils import MEDICAL_CODE, RETIRED_MEDICAL_FIELD, valid_medical_code
from btl.region_mapper import load_template
from btl.schema import blank_form, Extraction, Evidence
from btl.validate import validate
from btl.evaluate import compare
from scripts.generate_dataset import make_case


def fixture(parts):
    sources, words = {}, []
    for i, text in enumerate(parts):
        sid = f'w{i}'
        sources[sid] = {'kind': 'word', 'page': 1, 'text': text, 'confidence': .996}
        words.append({'source_id': sid, 'text': text, 'x': .38 + .05*i, 'y': .94339})
    # Deliberately reverse OCR candidate order; physical order is left to right.
    fields = {'medical_combined_codes': {'kind': 'word', 'targets': [MEDICAL_CODE], 'candidates': words[::-1]}}
    return OCRResult('', sources, {1: {'width': 1, 'height': 1.29}}, {'status': 'matched', 'fields': fields})


def empty_response(schema):
    assert RETIRED_MEDICAL_FIELD not in schema['properties']
    return {p: {'value': '', 'source_ids': []} for p in schema['properties']}


@pytest.mark.parametrize('parts,value', [(['5678'],'5678'),(['0'],'0'),(['12345678'],'12345678'),(['0001','0023'],'00010023'),(list('01234567'),'01234567'),(['01','2'],'012')])
def test_direct_code(monkeypatch, parts, value):
    ocr = fixture(parts)
    extraction, trace = candidate.extract_from_candidates(ocr)
    assert extraction.form.medicalInstitutionFields.natureOfAccident == value
    assert extraction.form.medicalInstitutionFields.medicalDiagnoses == ''
    assert trace['llm_calls'] == 0
    assert trace['direct_fields'] == [MEDICAL_CODE]
    assert RETIRED_MEDICAL_FIELD in trace['resolved_empty_fields']
    assert extraction.evidence[0].source_ids == list(ocr.sources)
    assert validate(extraction, ocr)['text_evidence_match_rate'] == 1
    assert not any(i['field'] == MEDICAL_CODE for i in validate(extraction, ocr)['issues'])


@pytest.mark.parametrize('parts,answer', [(['123456789'],'12345678'),(['1234','56789'],'1234'),(['ABCD'],'ABCD'),(['12A4'],'124')])
def test_invalid_code_not_accepted(monkeypatch, parts, answer):
    ocr = fixture(parts)
    def fake(payload, schema, deployment=None, **kwargs):
        assert kwargs['name'] == 'extract_unreliable_fields'
        result = empty_response(schema)
        if MEDICAL_CODE in result:
            result[MEDICAL_CODE] = {'value': answer, 'source_ids': [next(iter(ocr.sources))]}
        return result
    monkeypatch.setattr(selective_extraction, 'request_json', fake)
    extraction, trace = selective_extraction.extract_selectively(ocr)
    assert extraction.form.medicalInstitutionFields.natureOfAccident == ''
    assert MEDICAL_CODE in trace['rejected_gpt_fields']


def test_fallback_medical_code(monkeypatch):
    ocr = OCRResult('', {'l1': {'kind': 'line', 'page': 1, 'text': 'מהות התאונה 00123456'}})
    def fake(payload, schema, deployment=None, **kwargs):
        assert kwargs['name'] == 'extract_unreliable_fields'
        assert len(schema['properties']) == 34
        answer = empty_response(schema)
        answer[MEDICAL_CODE] = {'value': '00123456', 'source_ids': ['l1']}
        return answer
    monkeypatch.setattr(selective_extraction, 'request_json', fake)
    extraction, trace = selective_extraction.extract_selectively(ocr)
    assert extraction.form.medicalInstitutionFields.natureOfAccident == '00123456'
    assert extraction.form.medicalInstitutionFields.medicalDiagnoses == ''
    assert trace['llm_calls'] == 1


def test_legacy_label_migration():
    a, b = blank_form(), blank_form()
    a.medicalInstitutionFields.natureOfAccident = '5678'
    b.medicalInstitutionFields.medicalDiagnoses = '5678'
    report = compare(a.model_dump(), b.model_dump())
    assert report['exact_field_accuracy'] == 1
    assert report['legacy_medical_label_migrated']
    assert b.medicalInstitutionFields.medicalDiagnoses == '5678'
    b.medicalInstitutionFields.natureOfAccident = '1234'
    with pytest.raises(ValueError, match='Conflicting'):
        compare(a.model_dump(), b.model_dump())


def test_template_and_generated_labels():
    assert load_template()['fields']['medical_combined_codes']['targets'] == [MEDICAL_CODE]
    values = [make_case(random.Random(seed), 'he', 'complete')[0]['medicalInstitutionFields'] for seed in range(100)]
    assert all(valid_medical_code(v['natureOfAccident']) and v['medicalDiagnoses'] == '' for v in values)
    assert {len(v['natureOfAccident']) for v in values} == set(range(1,9))


def test_validate_invalid_code():
    f = blank_form(); f.medicalInstitutionFields.natureOfAccident = '123456789'
    f.medicalInstitutionFields.medicalDiagnoses = '5678'
    report = validate(Extraction(form=f, evidence=[]), OCRResult('', {}))
    assert {'invalid_medical_code', 'reserved_field_nonempty'} <= {i['code'] for i in report['issues']}
