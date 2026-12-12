"""Rebuild the manually calibrated BTL-283 map and an annotated preview.
Coordinates are measured on the provided blank PDF rendered at 1.5x (918x1188).
Run from project root: python scripts/build_template.py
"""
import json
from pathlib import Path
import pymupdf as fitz
ROOT = Path(__file__).resolve().parents[1]
# Rectangles describe value areas, not label positions. Combined source areas
# intentionally map to multiple schema leaves via `targets`.
REGIONS = {
    'formFillingDate.day': (89,118,136,153), 'formFillingDate.month': (137,118,188,153), 'formFillingDate.year': (188,118,279,153),
    'formReceiptDateAtClinic.day': (312,123,359,157), 'formReceiptDateAtClinic.month': (359,123,409,157), 'formReceiptDateAtClinic.year': (409,123,499,157),
    'dateOfInjury.day': (366,240,409,275), 'dateOfInjury.month': (409,240,455,275), 'dateOfInjury.year': (455,240,537,275),
    'lastName': (615,342,828,384), 'firstName': (376,342,598,384), 'idNumber': (100,355,337,386),
    'dateOfBirth.day': (251,405,294,439), 'dateOfBirth.month': (294,405,340,439), 'dateOfBirth.year': (340,405,422,439),
    'street_or_poBox': (607,500,835,529), 'address.houseNumber': (522,500,606,529), 'address.entrance': (454,500,521,529), 'address.apartment': (370,500,453,529), 'address.city': (154,500,369,529), 'address.postalCode': (69,500,153,529),
    'mobilePhone': (149,550,370,581), 'landlinePhone': (537,550,753,581),
    'injury_date_repeat': (631,643,779,667), 'timeOfInjury': (475,643,583,667), 'jobType': (90,643,379,667),
    'accidentLocation.other_text': (86,684,140,706), 'accidentAddress': (82,728,828,754),
    'accidentDescription.line1': (92,758,644,784), 'accidentDescription.line2': (92,785,824,811),
    'injuredBodyPart': (82,832,829,851), 'signature': (82,977,273,1000),
    'medical_combined_codes': (345,1108,564,1133),
}
CHECKS = {
    'gender.male': (757,422,772,438,'זכר'), 'gender.female': (683,422,698,438,'נקבה'),
    'accidentLocation.factory': (724,688,740,705,'במפעל'), 'accidentLocation.road_work': (655,688,671,705,'ת. דרכים בעבודה'), 'accidentLocation.commute': (531,688,547,705,'ת. דרכים בדרך לעבודה/מהעבודה'), 'accidentLocation.no_vehicle': (319,688,335,705,'תאונה בדרך ללא רכב'), 'accidentLocation.other': (173,688,189,705,'אחר'),
    'health.member': (787,1060,803,1076,'חבר בקופת חולים'), 'health.clalit': (614,1060,630,1076,'כללית'), 'health.meuhedet': (547,1060,563,1076,'מאוחדת'), 'health.maccabi': (467,1060,483,1076,'מכבי'), 'health.leumit': (406,1060,422,1076,'לאומית'), 'health.not_member': (787,1085,803,1101,'הנפגע אינו חבר בקופת חולים'), 'medical.checked': (787,1108,803,1125,'מהות התאונה (אבחנות רפואיות)'),
}
TARGETS = {'street_or_poBox':['address.street','address.poBox'], 'injury_date_repeat':['dateOfInjury.day','dateOfInjury.month','dateOfInjury.year'], 'accidentLocation.other_text':['accidentLocation'], 'accidentDescription.line1':['accidentDescription'], 'accidentDescription.line2':['accidentDescription'], 'medical_combined_codes':['medicalInstitutionFields.natureOfAccident']}
# Multiple independent label words, distributed across the page; match by text and position.
ANCHORS = [('משפחה', (735,325,806,344)), ('פרטי',(535,325,594,344)), ('הפגיעה',(642,237,742,256)), ('כתובת',(745,460,800,477)), ('התאונה',(702,602,793,620)), ('הצהרה',(752,870,803,890)), ('הרפואי',(637,1039,779,1058))]

def norm(r):
    return [round(x / (918 if i%2==0 else 1188), 7) for i,x in enumerate(r)]

def build():
    with fitz.open(ROOT/'templates/283_raw.pdf') as doc:
        page=doc[0]
        if abs(page.rect.width-612)>1 or abs(page.rect.height-792)>1:
            raise ValueError('Reference differs from calibrated BTL-283 page dimensions')
        fields={k:{'region':norm(r),'kind':'word','targets':TARGETS.get(k,[k])} for k,r in REGIONS.items()}
        for k,(*r,label) in CHECKS.items():
            target = ('gender' if k.startswith('gender.') else 'accidentLocation' if k.startswith('accidentLocation.') else 'medicalInstitutionFields.healthFundMember' if k.startswith('health.') else 'medicalInstitutionFields.natureOfAccident')
            fields[k]={'region':norm(r),'kind':'selection_mark','targets':[target],'label':label}
        template={'form_type':'BTL-283 (05.2010)','page_number':1,'width':page.rect.width,'height':page.rect.height,'fields':fields,'anchors':[{'text':t,'region':norm(r)} for t,r in ANCHORS]}
        (ROOT/'templates/283_template.json').write_text(json.dumps(template,ensure_ascii=False,indent=2),encoding='utf-8')
        for f in fields.values():
            x0,y0,x1,y1=f['region']; rect=fitz.Rect(x0*page.rect.width,y0*page.rect.height,x1*page.rect.width,y1*page.rect.height)
            page.draw_rect(rect,color=(0.12,0.5,0.85) if f['kind']=='word' else (0.1,0.6,0.25),width=.8,overlay=True)
        page.get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(ROOT/'templates/283_regions.png')
    print(f'Wrote {len(fields)} regions and preview.')
if __name__=='__main__': build()
