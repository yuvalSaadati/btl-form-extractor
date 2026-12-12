import pytest
from btl.candidate_extraction import direct_value, grounded
from btl.field_utils import parse_full_date


def region(path, name, words):
    return {'name': name, 'kind': 'word', 'label': None, 'targets': [path],
            'candidates': [{'source_id': sid, 'text': text, 'x': x, 'y': y,
                            'confidence': .982} for sid,text,x,y in words]}


def resolve(path, regions):
    owners = {c['source_id']: {path} for r in regions for c in r['candidates']}
    sources = {c['source_id']: {'kind':'word','text': c['text']} for r in regions for c in r['candidates']}
    answer = direct_value(path, regions, owners)
    if answer:
        assert grounded(path, *answer, sources, regions)
    return answer


def test_last_name_singleton():
    path = 'lastName'
    assert resolve(path, [region(path,path,[('p1-w35','לוי',.88856,.30537)])]) == ('לוי',['p1-w35'])


def test_address_rtl():
    path = 'accidentAddress'
    words = [('p1-w114','אשקלון',.74224,.62352),('p1-w112','הדקל',.83124,.62355),('p1-w113','12',.79104,.62359)]
    assert resolve(path,[region(path,path,words)]) == ('הדקל 12 אשקלון',['p1-w112','p1-w113','p1-w114'])


def test_description_rtl():
    path='accidentDescription'
    words=[('p1-w115','החלקתי',.66626,.64837),('p1-w116','בזמן',.61142,.64835),('p1-w117','העבודה',.56352,.64833),('p1-w118','ונפלתי',.50504,.64834)]
    assert resolve(path,[region(path,path+'.line1',words)]) == ('החלקתי בזמן העבודה ונפלתי',['p1-w115','p1-w116','p1-w117','p1-w118'])


def test_description_multiline():
    path='accidentDescription'
    r1=region(path,path+'.line1',[('a','I',.1,.4),('b','fell',.2,.4)])
    r2=region(path,path+'.line2',[('c','at',.1,.5),('d','work',.2,.5)])
    assert resolve(path,[r2,r1]) == ('I fell at work',['a','b','c','d'])


def test_mixed_script_fallback():
    path='accidentAddress'
    assert resolve(path,[region(path,path,[('a','הדקל',.8,.4),('b','Street',.7,.4)])]) is None


def test_shared_ownership_fallback():
    path='lastName'
    r=region(path,path,[('a','בן',.8,.4),('b','דוד',.7,.4)])
    assert direct_value(path,[r],{'a':{path,'firstName'},'b':{path}}) is None


def test_numeric_fragments_unchanged():
    path='idNumber'
    assert resolve(path,[region(path,path,[('a','123',.1,.4),('b','456782',.2,.4)])]) is None


def test_date_underscore():
    assert parse_full_date('13/01/2024_') == parse_full_date('13012024')
