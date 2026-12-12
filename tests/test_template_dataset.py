import json
import random
import fitz
import pytest
from PIL import features
from btl.schema import Form, flatten
from btl.field_utils import valid_israeli_id
from btl.region_mapper import load_template, map_fields
from btl.ocr import OCRResult
from scripts.generate_dataset import make_case, generate, PROFILES, find_font


def test_regions_target_valid_schema():
    t=load_template(); paths=flatten(make_case(random.Random(1),'en','blank')[0])
    assert len(t['fields'])==47
    for region in t['fields'].values():
        x0,y0,x1,y1=region['region']
        assert 0<=x0<x1<=1 and 0<=y0<y1<=1
        assert set(region['targets'])<=paths.keys()


def test_template_mapper_and_fallback():
    t=load_template(); sources={}
    def source(name,box,text,kind='word'):
        x0,y0,x1,y1=box
        sources[name]={'page':1,'kind':kind,'text':text,'polygon':[x0,y0,x1,y0,x1,y1,x0,y1],'confidence':.98}
    for i,a in enumerate(t['anchors']): source(f'a{i}',a['region'],a['text'])
    source('name',t['fields']['lastName']['region'],'כהן')
    source('mark',t['fields']['gender.male']['region'],'selected','selection_mark')
    ocr=OCRResult('',sources,{1:{'width':1,'height':1.294117647,'angle':0}})
    # Translate normalized y to the page's physical units.
    for s in sources.values(): s['polygon']=[v*(1.294117647 if i%2 else 1) for i,v in enumerate(s['polygon'])]
    r=map_fields(ocr,t)
    assert r['status']=='matched'
    assert r['fields']['lastName']['candidates'][0]['text']=='כהן'
    assert r['fields']['gender.male']['candidates'][0]['text']=='selected'
    ocr.pages[1]['angle']=5
    assert map_fields(ocr,t)['status']=='fallback'


def test_labels_profiles():
    for lang in ('he','en'):
        for profile in PROFILES:
            data,marks=make_case(random.Random(42),lang,profile)
            assert len(flatten(Form.model_validate(data).model_dump()))==35
            if profile=='blank': assert not any(flatten(data).values()) and not marks
            elif profile=='invalid': assert not valid_israeli_id(data['idNumber']) and data['dateOfBirth']['day']=='31'
            else: assert valid_israeli_id(data['idNumber'])
            if profile=='po_box': assert data['address']['poBox'] and not data['address']['street']


def test_generate_paired_pdf(tmp_path):
    if not features.check('raqm'): pytest.skip('Hebrew raster rendering requires libraqm')
    try: font=find_font()
    except RuntimeError: pytest.skip('No system Hebrew font')
    a=generate(tmp_path/'a',2,42,'mixed','complete','pdf',font)
    b=generate(tmp_path/'b',2,42,'mixed','complete','pdf',font)
    assert a==b
    for case in a:
        p=tmp_path/'a'/case['document']; label=tmp_path/'a'/case['label']
        assert label.read_bytes()==(tmp_path/'b'/case['label']).read_bytes()
        Form.model_validate_json(label.read_text(encoding='utf-8'))
        with fitz.open(p) as doc:
            assert len(doc)==2 and not doc[0].get_text().strip() and doc[0].get_images()
    with pytest.raises(FileExistsError): generate(tmp_path/'a',1)
