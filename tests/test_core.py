import pytest
from pydantic import ValidationError
from btl.schema import Form, Extraction, Evidence, blank_form, flatten
from btl.field_utils import valid_israeli_id
from btl.validate import validate
from btl.ocr import OCRResult
from btl.evaluate import compare


def test_schema_required_strings():
    data = blank_form().model_dump()
    assert len(flatten(data)) == 35
    data['firstName'] = None
    with pytest.raises(ValidationError):
        Form.model_validate(data)


def test_id_checksum():
    assert valid_israeli_id('123456782')
    assert not valid_israeli_id('123456789')
    assert not valid_israeli_id('000000000')


def test_evidence_and_dates():
    form = blank_form()
    form.firstName = 'דני'
    form.lastName = 'Smith'
    form.dateOfInjury.day = '31'
    form.dateOfInjury.month = '02'
    form.dateOfInjury.year = '2025'
    ocr = OCRResult('', {'p1-l1': {'text': 'שם פרטי דני', 'kind': 'line', 'confidence': .98}})
    result = validate(Extraction(form=form, evidence=[Evidence(field='firstName', source_ids=['p1-l1'])]), ocr)
    assert result['filled_fields'] == 5
    assert result['text_evidence_match_rate'] == 0.2
    assert {'invalid_date', 'missing_or_invalid_evidence'} <= {i['code'] for i in result['issues']}


def test_compare_nonempty():
    a, b = blank_form(), blank_form()
    a.firstName = b.firstName = 'דני'
    a.lastName = 'Wrong'
    b.lastName = 'Right'
    b.idNumber = '123456782'
    r = compare(a.model_dump(), b.model_dump())
    assert r['nonempty_precision'] == 0.5
    assert r['nonempty_recall'] == 1/3
    assert len(r['mismatches']) == 2


def test_blank_metrics():
    form = blank_form().model_dump()
    r = compare(form, form)
    assert r['exact_field_accuracy'] == 1
    assert r['nonempty_recall'] is None


def test_schema_strict_all_required():
    schema = Extraction.model_json_schema()
    for s in [schema, *schema['$defs'].values()]:
        if s.get('type') == 'object':
            assert set(s['required']) == set(s['properties'])
            assert s['additionalProperties'] is False


def test_pipeline_offline(monkeypatch):
    import btl.pipeline as pipeline
    form = blank_form()
    form.firstName = 'Alice'
    ocr = OCRResult('First name: Alice', {'p1-l1': {'text': 'First name: Alice', 'kind': 'line', 'confidence': .99}})
    monkeypatch.setattr(pipeline, 'analyze_document', lambda data: ocr)
    import btl.selective_extraction as selective_extraction
    def fake(payload, schema, deployment=None, *, system, name):
        assert name == 'extract_unreliable_fields'
        answer = {p: {'value': '', 'source_ids': []} for p in schema['properties']}
        answer['firstName'] = {'value': 'Alice', 'source_ids': ['p1-l1']}
        return answer
    monkeypatch.setattr(selective_extraction, 'request_json', fake)
    result, report, _, _ = pipeline.run(b'fake PDF', 'test-deployment')
    assert result['firstName'] == 'Alice'
    assert result['lastName'] == ''
    assert report['text_evidence_match_rate'] == 1
