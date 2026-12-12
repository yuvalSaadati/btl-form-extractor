import pytest
from btl.ocr import OCRResult
from btl.candidate_extraction import extract_from_candidates
from btl.validate import validate
import btl.candidate_extraction as candidate

@pytest.mark.parametrize('texts,street,box', [
    (['הדקל'], 'הדקל', ''),
    (['Herzl'], 'Herzl', ''),
    (['תא דואר 1234'], '', '1234'),
    (['ת.ד. 0042'], '', '0042'),
    (['PO Box 5678'], '', '5678'),
    (['P.O.', 'Box', '0056'], '', '0056'),
    (['1234', 'ת.ד.'], '', '1234'),
])
def test_direct_address(monkeypatch, texts, street, box):
    sources = {f'w{i}': {'kind':'word','page':1,'text':text,'confidence':.982} for i,text in enumerate(texts)}
    candidates = [dict(source_id=sid,text=s['text'],x=i/10) for i,(sid,s) in enumerate(sources.items())]
    context = {'status':'matched','fields':{'street_or_poBox':{'kind':'word','targets':['address.street','address.poBox'],'candidates':candidates}}}
    ocr = OCRResult('',sources,template_context=context)
    result, trace = extract_from_candidates(ocr)
    assert (result.form.address.street,result.form.address.poBox)==(street,box)
    assert trace['llm_calls']==0
    assert set(trace['resolved_empty_fields'])=={'address.poBox' if street else 'address.street','medicalInstitutionFields.medicalDiagnoses'}
    assert not set(['address.street','address.poBox']) & set(trace['unresolved_fields'])
    assert set(trace['used_source_ids'])==set(sources)
    assert validate(result,ocr)['text_evidence_match_rate']==1

@pytest.mark.parametrize('text',['1234','Route 66','PO Box','Box','ת.ד.'])
def test_ambiguous_address(text):
    r={'name':'street_or_poBox','kind':'word','targets':['address.street','address.poBox'],'candidates':[{'text':text,'source_id':'w1'}]}
    groups={p:[r] for p in r['targets']}
    assert candidate.resolve_street_or_pobox(groups,{'w1':set(r['targets'])}) is None

def test_other_owner_prevents_direct():
    r={'name':'street_or_poBox','kind':'word','targets':['address.street','address.poBox'],'candidates':[{'text':'Herzl','source_id':'w1'}]}
    groups={p:[r] for p in r['targets']}
    assert candidate.resolve_street_or_pobox(groups,{'w1':set(r['targets']) | {'address.city'}}) is None
