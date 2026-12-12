"""Spatial hints for aligned BTL-283 forms; no additional OCR requests."""
import json
from pathlib import Path
import unicodedata

TEMPLATE_PATH = Path(__file__).resolve().parents[1]/'templates'/'283_template.json'

def load_template(path=TEMPLATE_PATH):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def center(poly, width, height):
    if not poly or len(poly)<4 or len(poly)%2 or not width or not height:
        return None
    return (sum(poly[::2])/len(poly[::2])/width, sum(poly[1::2])/len(poly[1::2])/height)

def inside(point, r, pad=0):
    return point is not None and r[0]-pad<=point[0]<=r[2]+pad and r[1]-pad<=point[1]<=r[3]+pad

def clean(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())

def map_fields(ocr, template=None):
    template = template or load_template()
    p = template['page_number']
    meta = ocr.pages.get(p, {})
    w,h = meta.get('width'),meta.get('height')
    context={'form_type':template['form_type'],'status':'fallback','reason':'','matched_anchors':0,'anchor_count':len(template['anchors']),'fields':{}}
    if not w or not h:
        context['reason']='Missing OCR page geometry'; return context
    if abs((w/h)/(template['width']/template['height'])-1)>.035 or abs(meta.get('angle') or 0)>2:
        context['reason']='Page dimensions or orientation differ from reference'; return context
    candidates=[]
    for sid,source in ocr.sources.items():
        if source.get('page')!=p or source.get('kind') not in ('word','selection_mark'):
            continue
        xy=center(source.get('polygon'),w,h)
        if xy:
            candidates.append((sid,source,xy))
    matched=sum(any(s['kind']=='word' and clean(a['text']) in clean(s['text']) and inside(xy,a['region'],.018) for _,s,xy in candidates) for a in template['anchors'])
    context['matched_anchors']=matched
    if matched<4:
        context['reason']='Too few reference labels at expected positions'; return context
    context['status']='matched'; context['reason']='Reference anchors matched; regions are advisory, not proof of alignment'
    for name,config in template['fields'].items():
        items=[]
        for sid,s,xy in candidates:
            if s['kind']!=config['kind'] or not inside(xy,config['region'],.003 if config['kind']=='selection_mark' else 0):
                continue
            items.append({'source_id':sid,'text':s['text'],'confidence':s.get('confidence'),'x':round(xy[0],5),'y':round(xy[1],5)})
        # Numeric cells read left to right, not by OCR order; other candidates keep OCR order.
        if name=='idNumber' or name in ('landlinePhone','mobilePhone') or name.endswith(('.day','.month','.year')):
            items.sort(key=lambda a:a['x'])
        context['fields'][name]={'targets':config['targets'],'kind':config['kind'],'label':config.get('label'),'candidates':items}
    return context
