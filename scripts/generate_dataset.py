"""Generate raster BTL-283 test documents and independent exact-schema labels.
No Azure credentials or network calls needed. Run as a module from the root.
"""
import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path
from io import BytesIO
import os
import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont, ImageFilter, features
from btl.schema import blank_form, Form, flatten
from btl.validate import valid_israeli_id
from btl.region_mapper import load_template

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'templates/283_raw.pdf'
BASE_W, BASE_H = 918, 1188
SCALE = 2
DATA = {
    'he': {'first_m':['דוד','אורי','נועם','יואב'], 'first_f':['מיכל','יעל','נועה','תמר'], 'last':['כהן','לוי','ישראלי','ברק'], 'street':['הדקל','הזית','התמר','הגפן'], 'city':['אשקלון','חיפה','באר שבע','רחובות'], 'jobs':['נגרות','טכנאות','תחזוקה','אריזה'], 'desc':['החלקתי בזמן העבודה ונפלתי','נפגעתי בעת הרמת ארגז','נפלתי בזמן סידור ציוד'], 'body':['יד ימין','ברך שמאל','גב תחתון'], 'address':['רחוב הדקל 12 אשקלון','רחוב הזית 7 חיפה']},
    'en': {'first_m':['David','Daniel','Adam','Noah'], 'first_f':['Maya','Sarah','Emma','Anna'], 'last':['Cohen','Levi','Barak','Testman'], 'street':['Palm','Olive','Cedar','Oak'], 'city':['Ashkelon','Haifa','Rehovot','Beer Sheva'], 'jobs':['Carpentry','Maintenance','Packing','Technician'], 'desc':['Slipped and fell while working','Injured while lifting a box','Fell while arranging equipment'], 'body':['Right hand','Left knee','Lower back'], 'address':['12 Palm Street, Ashkelon','7 Olive Street, Haifa']}
}
LOCATIONS = {'factory':'במפעל','road_work':'ת. דרכים בעבודה','commute':'ת. דרכים בדרך לעבודה/מהעבודה','no_vehicle':'תאונה בדרך ללא רכב','other':'אחר'}
FUNDS = {'clalit':'כללית','meuhedet':'מאוחדת','maccabi':'מכבי','leumit':'לאומית','not_member':'הנפגע אינו חבר בקופת חולים'}
PROFILES = ('complete','partial','po_box','invalid','scan','rotated','blank')


def date_parts(d):
    return {'day':f'{d.day:02d}', 'month':f'{d.month:02d}', 'year':str(d.year)}


def synthetic_id(rng):
    # Artificial numbers, not sourced from any person; checksum validity is not identity validity.
    prefix = f'000{rng.randrange(1,100000):05d}'
    return next(prefix+str(i) for i in range(10) if valid_israeli_id(prefix+str(i)))


def make_case(rng, lang, profile):
    f = blank_form().model_dump()
    marks = []
    if profile == 'blank':
        return f, marks
    v = DATA[lang]; female = rng.choice([True,False]); injury = date(2024,1,1)+timedelta(days=rng.randrange(365))
    f.update(firstName=rng.choice(v['first_f' if female else 'first_m']), lastName=rng.choice(v['last']), idNumber=synthetic_id(rng), gender='נקבה' if female else 'זכר', dateOfBirth=date_parts(date(1975,1,1)+timedelta(days=rng.randrange(10000))), dateOfInjury=date_parts(injury), formFillingDate=date_parts(injury+timedelta(days=1)), formReceiptDateAtClinic=date_parts(injury+timedelta(days=2)), timeOfInjury=f'{rng.randrange(7,18):02d}:{rng.choice([0,15,30,45]):02d}', jobType=rng.choice(v['jobs']), accidentAddress=rng.choice(v['address']), accidentDescription=rng.choice(v['desc']), injuredBodyPart=rng.choice(v['body']), signature='TEST', mobilePhone=f'050000{rng.randrange(10000):04d}', landlinePhone=f'03000{rng.randrange(10000):04d}')
    f['address'].update(street=rng.choice(v['street']),houseNumber=str(rng.randrange(1,100)),entrance=rng.choice(['A','B']),apartment=str(rng.randrange(1,30)),city=rng.choice(v['city']),postalCode=f'{rng.randrange(1000000,10000000)}')
    loc=rng.choice(list(LOCATIONS)); fund=rng.choice(list(FUNDS)); f['accidentLocation']=LOCATIONS[loc]
    f['medicalInstitutionFields']['healthFundMember']=FUNDS[fund]
    # One 1–8 digit synthetic code across both groups; retain leading zeros.
    n = rng.randint(1, 8)
    f['medicalInstitutionFields']['natureOfAccident'] = ''.join(str(rng.randrange(10)) for _ in range(n))
    marks=['gender.female' if female else 'gender.male',f'accidentLocation.{loc}',f'health.{fund}','medical.checked']
    if fund!='not_member': marks.append('health.member')
    if profile=='po_box':
        f['address']['street']=''; f['address']['houseNumber']=''; f['address']['entrance']=''; f['address']['apartment']=''; f['address']['poBox']=str(rng.randrange(100,9999))
    if profile=='partial':
        for k in ('landlinePhone','signature','accidentDescription','accidentAddress','gender'): f[k]=''
        f['address']['entrance']=''; f['dateOfBirth']['day']=''; f['formReceiptDateAtClinic']={'day':'','month':'','year':''}
        f['medicalInstitutionFields']={'healthFundMember':'','natureOfAccident':'','medicalDiagnoses':''}
        marks=[m for m in marks if not m.startswith(('gender.','health.','medical.'))]
    if profile=='invalid':
        f['idNumber']=f['idNumber'][:-1]+str((int(f['idNumber'][-1])+1)%10)
        f['dateOfBirth']={'day':'31','month':'02','year':'1990'}
    return Form.model_validate(f).model_dump(), marks


def find_font(explicit=None):
    candidates=[explicit,os.getenv('BTL_FONT'),Path(os.getenv('WINDIR','C:/Windows'))/'Fonts/arial.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/noto/NotoSansHebrew-Regular.ttf','/System/Library/Fonts/Supplemental/Arial.ttf']
    for p in candidates:
        if p and Path(p).is_file(): return str(p)
    raise RuntimeError('No Hebrew-capable system font found. Pass --font PATH to Arial or DejaVu Sans.')


def base_image():
    with fitz.open(TEMPLATE) as doc:
        pix=doc[0].get_pixmap(matrix=fitz.Matrix(3,3),alpha=False)
        return Image.frombytes('RGB',(pix.width,pix.height),pix.samples)


def text_layout(text, rtl, use_raqm):
    """Return visual text, explicit Pillow layout engine and drawing kwargs.

    Keep the original logical-order string in the ground truth JSON.
    """
    if use_raqm:
        return text, ImageFont.Layout.RAQM, {'direction': 'rtl' if rtl else 'ltr'}
    if rtl:
        from bidi.algorithm import get_display
        text = get_display(text, base_dir='R')
    return text, ImageFont.Layout.BASIC, {}


def render_case(base, form, marks, lang, font_path, profile, rng):
    im=base.copy(); draw=ImageDraw.Draw(im); color=rng.choice([(18,42,120),(20,55,105),(30,30,35)])
    fields=load_template()['fields']; flat=flatten(form)
    use_raqm = bool(features.check('raqm'))
    def region(name):
        return tuple(round(x*(BASE_W if i%2==0 else BASE_H)*SCALE) for i,x in enumerate(fields[name]['region']))
    def text_box(rect, text, size=16, align='center', rtl=False):
        if not text: return
        x0,y0,x1,y1=rect
        display, engine, kwargs = text_layout(text, rtl, use_raqm)
        for s in range(size*SCALE, 8*SCALE-1,-1):
            font=ImageFont.truetype(font_path,s,layout_engine=engine)
            box=draw.textbbox((0,0),display,font=font,**kwargs)
            tw,th=box[2]-box[0],box[3]-box[1]
            if tw<=x1-x0-5*SCALE and th<=y1-y0-2*SCALE: break
        else: raise ValueError(f'Text does not fit: {text!r}')
        x=x1-3*SCALE-tw if align=='right' else x0+3*SCALE if align=='left' else (x0+x1-tw)/2
        y=(y0+y1-th)/2
        draw.text((round(x-box[0]),round(y-box[1])),display,font=font,fill=color,**kwargs)
    def put(name,text,size=16,align='center',rtl=False): text_box(region(name),text,size,align,rtl)
    def cells(rect,text,n):
        if not text: return
        x0,y0,x1,y1=rect
        for i,c in enumerate(text):
            if i>=n: raise ValueError('Too many digits for region')
            a=round(x0+i*(x1-x0)/n); b=round(x0+(i+1)*(x1-x0)/n)
            text_box((a,y0,b,y1),c,15)
    # Explicit synthetic watermark outside the fill areas; not part of ground truth.
    text_box((300*SCALE,15*SCALE,620*SCALE,45*SCALE),'SYNTHETIC TEST - NOT FOR SUBMISSION',12)
    for key in ('lastName','firstName','address.city','jobType','accidentAddress','injuredBodyPart','signature'):
        put(key,flat[key],17,'right' if lang=='he' and key!='signature' else 'left',lang=='he' and key!='signature')
    for key in ('address.houseNumber','address.entrance','address.apartment','address.postalCode','timeOfInjury'):
        put(key,flat[key],15)
    if flat['address.poBox']:
        put('street_or_poBox',('ת.ד. ' if lang=='he' else 'P.O. Box ')+flat['address.poBox'],15,'right' if lang=='he' else 'left',lang=='he')
    else: put('street_or_poBox',flat['address.street'],16,'right' if lang=='he' else 'left',lang=='he')
    for key in ('dateOfBirth','dateOfInjury','formFillingDate','formReceiptDateAtClinic'):
        for part,n in [('day',2),('month',2),('year',4)]: cells(region(f'{key}.{part}'),form[key][part],n)
    if all(form['dateOfInjury'].values()): put('injury_date_repeat','/'.join(form['dateOfInjury'][p] for p in ('day','month','year')),14)
    cells(region('idNumber'),form['idNumber'],9)
    for key in ('mobilePhone','landlinePhone'):
        if form[key]:
            # Replace the template's tiny printed 0 placeholder when a value is present.
            x0,y0,_,_=region(key)
            draw.rectangle((x0+3*SCALE,y0+2*SCALE,x0+17*SCALE,y0+12*SCALE),fill='white')
            cells(region(key),form[key],10)
    put('accidentDescription.line1',form['accidentDescription'],16,'right' if lang=='he' else 'left',lang=='he')
    code=form['medicalInstitutionFields']['natureOfAccident']
    if len(code) > 4:
        cells((346*SCALE,1110*SCALE,433*SCALE,1131*SCALE),code[:-4],4)
    if code:
        cells((476*SCALE,1110*SCALE,563*SCALE,1131*SCALE),code[-4:],4)
    for key in marks:
        x0,y0,x1,y1=region(key); w=x1-x0; h=y1-y0
        draw.line([(x0+int(.15*w),y0+int(.5*h)),(x0+int(.42*w),y0+int(.82*h)),(x0+int(.9*w),y0+int(.12*h))],fill=color,width=3*SCALE,joint='curve')
    if profile=='scan':
        im=im.resize((BASE_W,BASE_H),Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(.5))
        buf=BytesIO(); im.save(buf,format='JPEG',quality=48); buf.seek(0)
        with Image.open(buf) as jpg: im=jpg.convert('RGB')
    elif profile=='rotated':
        im=im.rotate(rng.choice([-4,4]),resample=Image.Resampling.BICUBIC,fillcolor='white',expand=True)
    return im


def generate(out, count=14, seed=42, language='mixed', profile='mixed', output_format='mixed', font=None):
    if count<1: raise ValueError('count must be positive')
    if not features.check('raqm') and language != 'en':
        try:
            from bidi.algorithm import get_display
        except ImportError as exc:
            raise RuntimeError('Install python-bidi: python -m pip install python-bidi') from exc
    out=Path(out)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Output directory is not empty: {out}. Choose a new path.')
    font_path=find_font(font); base=base_image(); rng=random.Random(seed)
    docs=out/'documents'; labels=out/'ground_truth'; docs.mkdir(parents=True); labels.mkdir()
    manifest=[]
    for i in range(count):
        # Two successive mixed cases per profile: one Hebrew, one English.
        kind=PROFILES[(i//2)%len(PROFILES)] if profile=='mixed' else profile
        lang=('he' if i%2==0 else 'en') if language=='mixed' else language
        fmt=('pdf' if (i//2)%2==0 else 'jpg') if output_format=='mixed' else output_format
        form,marks=make_case(rng,lang,kind)
        im=render_case(base,form,marks,lang,font_path,kind,rng)
        stem=f'form_{i+1:04d}_{lang}_{kind}'
        file=docs/f'{stem}.{fmt}'
        if fmt=='pdf':
            # Rasterize the filled page to force OCR; preserve the original instructions page.
            buf=BytesIO(); im.save(buf,format='PNG')
            with fitz.open() as doc, fitz.open(TEMPLATE) as original:
                p=doc.new_page(width=612,height=612*im.height/im.width)
                p.insert_image(p.rect,stream=buf.getvalue())
                doc.insert_pdf(original,from_page=1,to_page=1)
                doc.save(file,deflate=True)
        else: im.save(file,format='JPEG',quality=88)
        label=labels/f'{stem}.json'; label.write_text(json.dumps(form,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        manifest.append({'document':str(file.relative_to(out).as_posix()),'label':str(label.relative_to(out).as_posix()),'language':lang,'profile':kind,'selected_checkboxes':marks,'filled_fields':sum(bool(v) for v in flatten(form).values())})
    (out/'manifest.json').write_text(json.dumps({'seed':seed,'synthetic':True,'cases':manifest},ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('datasets/synthetic'))
    p.add_argument('--count',type=int,default=14); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--language',choices=['mixed','he','en'],default='mixed')
    p.add_argument('--profile',choices=['mixed',*PROFILES],default='mixed')
    p.add_argument('--format',choices=['mixed','pdf','jpg'],default='mixed')
    p.add_argument('--font',help='Path to a Hebrew-capable TTF font')
    a=p.parse_args(); cases=generate(a.out,a.count,a.seed,a.language,a.profile,a.format,a.font)
    print(f'Generated {len(cases)} documents and labels in {a.out}')
if __name__=='__main__': main()
