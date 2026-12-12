"""Regression tests for the unified selective pipeline (no live Azure calls)."""
import pytest
from btl.ocr import OCRResult
from btl import selective_extraction as r
from btl.candidate_extraction import extract_from_candidates
from btl.field_quality import identify_unreliable_fields
from btl.schema import flatten, blank_form, Extraction, Evidence
from btl.field_utils import RETIRED_MEDICAL_FIELD
from btl.validate import validate


def fixture():
    sources = {sid: {'kind':'word','page':1,'text':text,'confidence':conf}
               for sid,text,conf in [('a','לוי',.98),('b','כהן',.98),('c','דוד',.82),('d','חיפה',.98),('e','00123456',.99)]}
    fields = {'lastName': {'kind':'word','targets':['lastName'],'candidates':[{'source_id':'a','text':'לוי','x':.8,'y':.2}]},
              'firstName': {'kind':'word','targets':['firstName'],'candidates':[{'source_id':'c','text':'דוד','x':.6,'y':.2}]},
              'medical_combined_codes': {'kind':'word','targets':['medicalInstitutionFields.natureOfAccident'],'candidates':[{'source_id':'e','text':'00123456','x':.5,'y':.9}]}}
    return OCRResult('Duplicate OCR markdown',sources,{1:{'width':1,'height':1.29}}, {'status':'matched','fields':fields})


def response(schema, items=()):
    result={p:{'value':'','source_ids':[]} for p in schema['properties']}
    for p,value,ids in items:
        result[p]={'value':value,'source_ids':ids}
    return result


@pytest.mark.parametrize('value,ids,expected,status', [('כהן',['b'],'כהן','gpt_corrected'),('דוד',['c'],'דוד','gpt_verified'),('',[],'דוד','review_retained'),('invented',['unknown'],'דוד','review_retained')])
def test_selective_low_confidence(monkeypatch,value,ids,expected,status):
    calls=[]
    def fake(payload,schema,deployment=None,*,system,name):
        calls.append(name)
        assert 'firstName' in schema['properties'] and 'lastName' not in schema['properties']
        assert 'medicalInstitutionFields.natureOfAccident' not in schema['properties']
        assert RETIRED_MEDICAL_FIELD not in schema['properties']
        assert 'low_ocr_confidence' in payload['field_context']['firstName']['reasons']
        assert 'markdown' not in payload
        return response(schema,[('firstName',value,ids),('address.city','חיפה',['d'])])
    monkeypatch.setattr(r,'request_json',fake)
    result,trace=r.extract_selectively(fixture())
    assert result.form.lastName=='לוי' and result.form.firstName==expected
    assert result.form.address.city=='חיפה'
    assert result.form.medicalInstitutionFields.natureOfAccident=='00123456'
    assert trace['field_decisions']['firstName']['status']==status
    assert trace['llm_calls']==1 and calls==['extract_unreliable_fields']


def test_no_request_when_all_fields_resolved(monkeypatch):
    # Isolate the selective stage: a quality check that routes nothing must not call GPT.
    monkeypatch.setattr(r,'identify_unreliable_fields',lambda *a:{})
    monkeypatch.setattr(r,'request_json',lambda *a,**k: pytest.fail('unexpected GPT call'))
    result,trace=r.extract_selectively(fixture())
    assert result.form.lastName=='לוי' and trace['llm_calls']==0


def test_reliable_source_cannot_be_reused(monkeypatch):
    ocr=fixture()
    # Put accepted word inside a nearby region, so it is visible to GPT.
    ocr.sources['a']['polygon']=[.8,.28,.82,.28,.82,.30,.8,.30]
    def fake(payload,schema,deployment=None,*,system,name):
        return response(schema,[('firstName','לוי',['a'])])
    monkeypatch.setattr(r,'request_json',fake)
    result,trace=r.extract_selectively(ocr)
    assert result.form.firstName=='דוד' and result.form.lastName=='לוי'
    assert 'firstName' in trace['rejected_gpt_fields']


def test_quality_routes_invalid_id_and_date():
    form=blank_form();form.idNumber='123456789';form.dateOfBirth.day='31';form.dateOfBirth.month='02';form.dateOfBirth.year='1985'
    ocr=OCRResult('',{'id':{'kind':'word','text':'123456789','confidence':.99},'date':{'kind':'word','text':'31021985','confidence':.99}})
    evidence=[Evidence(field='idNumber',source_ids=['id'])]+[Evidence(field='dateOfBirth.'+p,source_ids=['date']) for p in ('day','month','year')]
    reasons=identify_unreliable_fields(Extraction(form=form,evidence=evidence),ocr,{'resolved_empty_fields':[RETIRED_MEDICAL_FIELD],'ambiguous_fields':[]})
    assert 'invalid_id' in reasons['idNumber']
    assert all('invalid_date' in reasons['dateOfBirth.'+p] for p in ('day','month','year'))


def test_id_ocr_normalization_preserves_evidence():
    from btl.field_utils import normalize_id_number
    assert normalize_id_number('O00060079')=='000060079'
    assert normalize_id_number('O00060078') is None
    ocr=OCRResult('',{'w':{'kind':'word','text':'O00060079','confidence':.828,'page':1}}, {}, {'status':'matched','fields':{'idNumber':{'kind':'word','targets':['idNumber'],'candidates':[{'source_id':'w','text':'O00060079'}]}}})
    result,trace=extract_from_candidates(ocr)
    assert result.form.idNumber=='000060079'
    assert result.evidence[0].source_ids==['w'] and ocr.sources['w']['text']=='O00060079'
    report=validate(result,ocr)
    assert report['text_evidence_match_rate']==1
    assert any(i['code']=='id_ocr_normalized' for i in report['issues'])
    assert 'idNumber' in identify_unreliable_fields(result,ocr,trace)


def test_compact_payload_excludes_duplicate_lines_and_instruction_page():
    from btl.compact_ocr import build_targeted_payload
    from btl.candidate_extraction import collect_candidates
    ocr=fixture()
    ocr.sources.update({'l':{'kind':'line','page':1,'text':'כהן דוד'}, 'p2':{'kind':'word','page':2,'text':'instruction'}})
    result,trace=extract_from_candidates(ocr)
    reasons=identify_unreliable_fields(result,ocr,trace)
    groups=collect_candidates(ocr.template_context,ocr.sources,list(reasons))
    payload,ids=build_targeted_payload(ocr,list(reasons),groups,result,reasons)
    assert {'l','p2'}.isdisjoint(ids)
    assert len(ids)==len(payload['sources'])
    assert all(len(record)==7 for record in payload['sources'])


def test_incompatible_full_date_components_rejected(monkeypatch):
    ocr=OCRResult('',{'a':{'kind':'word','text':'01022024','page':1},'b':{'kind':'word','text':'03042025','page':1}})
    def fake(payload,schema,deployment=None,*,system,name):
        return response(schema,[('dateOfInjury.day','01',['a']),('dateOfInjury.month','04',['b']),('dateOfInjury.year','2025',['b'])])
    monkeypatch.setattr(r,'request_json',fake)
    result,trace=r.extract_selectively(ocr)
    assert not any(result.form.dateOfInjury.model_dump().values())
    assert len(trace['rejected_gpt_fields'])==3
