import json
import os

SYSTEM = '''You extract filled values from Israeli National Insurance injury forms in Hebrew or English.
Return exactly the requested JSON object.
All leaf values are strings; use "" for blank, illegible, ambiguous or absent values. Never infer missing values, invent data or copy a printed label as a value. Preserve the source language and spelling. Keep ID and phone leading zeros. Split dates into day/month/year; use digits as shown, no invented century. Preserve partial dates only when the individual components are clear. Distinguish residential address from accident address. Associate selections with their nearest appropriate labels using coordinates and page/table context; ignore unchecked options. Do not infer gender from a name. Do not assume a signature from the printed label or infer a handwritten signature from an empty OCR region. For signature return a readable explicit signature value only if the OCR supports it; otherwise empty. Do not infer a diagnosis or copy example text.
Hebrew labels: שם משפחה=lastName; שם פרטי=firstName; מספר זהות=idNumber; מין=gender; תאריך לידה=dateOfBirth; כתובת=address (רחוב, מספר בית, כניסה, דירה, ישוב, מיקוד, תא דואר); טלפון קווי=landlinePhone; טלפון נייד=mobilePhone; סוג העבודה=jobType; תאריך הפגיעה=dateOfInjury; שעת הפגיעה=timeOfInjury; מקום התאונה=accidentLocation; כתובת מקום התאונה=accidentAddress; תיאור התאונה=accidentDescription; האיבר שנפגע=injuredBodyPart; חתימה=signature; תאריך מילוי הטופס=formFillingDate; תאריך קבלת הטופס בקופה=formReceiptDateAtClinic; חבר בקופת חולים=healthFundMember; מהות התאונה (אבחנות רפואיות)=natureOfAccident: one combined numeric code, 1–8 digits, preserve leading zeros. Do not extract medicalDiagnoses (reserved empty). Medical fields must come from the medical institution section.
''' 

def request_json(payload, schema, deployment=None, *, system, name):
    """Native Azure OpenAI request; used by the selective GPT stage."""
    from openai import AzureOpenAI
    mode = os.getenv('AZURE_OPENAI_RESPONSE_MODE', 'json_schema')
    if mode not in ('json_schema', 'json_object'):
        raise ValueError('Invalid AZURE_OPENAI_RESPONSE_MODE')
    fmt = {'type': 'json_schema', 'json_schema': {'name': name, 'strict': True, 'schema': schema}} if mode == 'json_schema' else {'type': 'json_object'}
    if mode == 'json_object':
        system += '\nJSON schema:\n' + json.dumps(schema, ensure_ascii=False)
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}]
    with AzureOpenAI(azure_endpoint=os.environ['AZURE_OPENAI_ENDPOINT'], api_key=os.environ['AZURE_OPENAI_API_KEY'], api_version=os.getenv('AZURE_OPENAI_API_VERSION', '2024-10-21'), timeout=120, max_retries=int(os.getenv('AZURE_OPENAI_MAX_RETRIES', '6'))) as client:
        response = client.chat.completions.create(model=deployment or os.environ['AZURE_OPENAI_DEPLOYMENT'], messages=messages, response_format=fmt, temperature=0, max_tokens=int(os.getenv('AZURE_OPENAI_MAX_TOKENS', '3000')))
    if os.getenv('BTL_LOG_TOKEN_USAGE', '0') == '1' and response.usage:
        print(f'[{name}] input={response.usage.prompt_tokens}, output={response.usage.completion_tokens}, total={response.usage.total_tokens}')
    choice = response.choices[0]
    if choice.finish_reason != 'stop' or getattr(choice.message, 'refusal', None) or not choice.message.content:
        raise RuntimeError('Extraction incomplete or refused by model. Check output token budget.')
    return json.loads(choice.message.content)

