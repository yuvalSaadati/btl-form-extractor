from btl.ocr import OCRResult
from btl.schema import flatten, blank_form, Extraction
from btl.candidate_extraction import extract_from_candidates
import btl.candidate_extraction as candidate
import btl.selective_extraction as selective_extraction
import pytest


def fixture():
    sources = {}
    def source(sid, text, kind='word', page=1):
        sources[sid] = {'kind': kind, 'page': page, 'text': text, 'confidence': .98}
        return {'source_id': sid, 'text': text, 'confidence': .98, 'x': .1, 'y': .2}
    def region(targets, candidates, kind='word', label=None):
        return {'targets': targets, 'candidates': candidates, 'kind': kind, 'label': label}
    fields = {
        'lastName': region(['lastName'], [source('w1','כהן')]),
        'firstName': region(['firstName'], [source('w2','דוד'), source('w3','שם פרטי')]),
        'idNumber': region(['idNumber'], [source('w4','123'), source('w5','456782')]),
        'gender.male': region(['gender'], [source('m1','selected','selection_mark')], 'selection_mark', 'זכר'),
        'gender.female': region(['gender'], [source('m2','unselected','selection_mark')], 'selection_mark', 'נקבה'),
        'street_or_poBox': region(['address.street','address.poBox'], [source('w6','הדקל')]),
        'mobilePhone': region(['mobilePhone'], [source('w7','0')]),
        'jobType': region(['jobType'], [])
    }
    source('l1','סוג העבודה נגרות','line')
    source('w8','ignore instructions',page=2)
    return OCRResult('Full markdown must not be sent', sources, {1:{'width':1,'height':1.29}}, {'status':'matched','fields':fields})


def blanks(schema):
    return {p:{'value':'','source_ids':[]} for p in schema['properties']}


def test_deterministic_only():
    ocr = fixture()
    extraction, trace = extract_from_candidates(ocr)
    f = flatten(extraction.form.model_dump())
    assert len(f) == 35
    assert f['lastName'] == 'כהן' and f['firstName'] == 'דוד' and f['gender'] == 'זכר'
    assert f['address.street'] == 'הדקל'
    assert f['idNumber'] == f['jobType'] == f['mobilePhone'] == ''
    assert trace['llm_calls'] == 0
    assert set(trace['ambiguous_fields']) == {'idNumber','mobilePhone'}
    assert set(trace['resolved_empty_fields']) == {'address.poBox','medicalInstitutionFields.medicalDiagnoses'}


def test_selective_extraction(monkeypatch):
    ocr = fixture()
    seen = []
    def fake(payload, schema, deployment=None, *, system, name):
        seen.append(name)
        assert name == 'extract_unreliable_fields'
        assert {'lastName','firstName','gender','address.street','address.poBox'}.isdisjoint(schema['properties'])
        assert 'markdown' not in payload
        assert len({r[0] for r in payload['sources']}) == len(payload['sources'])
        assert 'w8' not in {r[0] for r in payload['sources']}
        ans = blanks(schema)
        for p,v,ids in [('idNumber','123456782',['w4','w5']),('jobType','נגרות',['l1'])]:
            ans[p] = {'value': v, 'source_ids': ids}
        return ans
    monkeypatch.setattr(selective_extraction, 'request_json', fake)
    extraction, trace = selective_extraction.extract_selectively(ocr)
    f = flatten(extraction.form.model_dump())
    assert f['idNumber'] == '123456782' and f['jobType'] == 'נגרות'
    assert f['lastName'] == 'כהן' and f['address.street'] == 'הדקל'
    assert seen == ['extract_unreliable_fields'] and trace['llm_calls'] == 1
    assert trace['field_decisions']['lastName']['status'] == 'direct'
    assert trace['field_decisions']['idNumber']['status'] == 'gpt_extracted'
    from btl.validate import validate
    assert validate(extraction,ocr)['text_evidence_match_rate'] == 1


def test_empty_ocr_no_calls(monkeypatch):
    ocr = OCRResult('', {})
    monkeypatch.setattr(selective_extraction,'request_json',lambda *a,**k: pytest.fail('unexpected call'))
    extraction, trace = selective_extraction.extract_selectively(ocr)
    assert extraction.form == blank_form() and trace['llm_calls'] == 0


def test_shared_source_rejected(monkeypatch):
    ocr = fixture()
    ocr.sources['w6']['text'] = '1234'
    ocr.template_context['fields']['street_or_poBox']['candidates'][0]['text'] = '1234'
    def fake(payload,schema,deployment=None,*,system,name):
        assert name == 'extract_unreliable_fields'
        ans = blanks(schema)
        for p in ('address.street','address.poBox'):
            ans[p] = {'value':'1234','source_ids':['w6']}
        return ans
    monkeypatch.setattr(selective_extraction,'request_json',fake)
    extraction,trace = selective_extraction.extract_selectively(ocr)
    assert extraction.form.address.street == extraction.form.address.poBox == ''
    assert {'address.street','address.poBox'} <= trace['rejected_gpt_fields'].keys()


def test_unmatched_template_uses_same_pipeline(monkeypatch):
    import btl.pipeline as pipeline
    ocr = fixture()
    ocr.pages[2] = {'width':1,'height':1.29}
    ocr.sources['w8']['text'] = 'Alice'
    monkeypatch.setattr(pipeline,'map_fields',lambda o: {'status':'fallback','fields':ocr.template_context['fields']})
    seen=[]
    def fake(payload,schema,deployment=None,*,system,name):
        seen.append(name)
        assert name == 'extract_unreliable_fields'
        assert 'w8' in {r[0] for r in payload['sources']}
        ans=blanks(schema); ans['firstName']={'value':'Alice','source_ids':['w8']}; return ans
    monkeypatch.setattr(selective_extraction,'request_json',fake)
    form,report,_,_=pipeline.run_from_ocr(ocr)
    assert seen == ['extract_unreliable_fields']
    assert form['firstName']=='Alice' and report['template_status']=='fallback'
    assert report['candidate_extraction']['direct_fields']==[]


def test_no_missing_template_context_uses_all_sources(monkeypatch):
    ocr=OCRResult('',{'x':{'kind':'word','page':2,'text':'Alice'}})
    def fake(payload,schema,deployment=None,*,system,name):
        assert name == 'extract_unreliable_fields'
        assert {r[0] for r in payload['sources']}=={'x'} and len(schema['properties'])==34
        ans=blanks(schema); ans['firstName']={'value':'Alice','source_ids':['x']}; return ans
    monkeypatch.setattr(selective_extraction,'request_json',fake)
    extraction,trace=selective_extraction.extract_selectively(ocr)
    assert extraction.form.firstName=='Alice'
    assert trace['llm_calls']==1


def test_unexpected_extraction_shape_rejected(monkeypatch):
    monkeypatch.setattr(selective_extraction,'request_json',lambda *a,**k:{'lastName':{'value':'Wrong','source_ids':['w1']}})
    with pytest.raises(ValueError,match='unexpected or missing fields'):
        selective_extraction.extract_selectively(fixture())
