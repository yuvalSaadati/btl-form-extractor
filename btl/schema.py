from pydantic import BaseModel, ConfigDict

class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

class DateParts(StrictModel):
    day: str
    month: str
    year: str

class Address(StrictModel):
    street: str
    houseNumber: str
    entrance: str
    apartment: str
    city: str
    postalCode: str
    poBox: str

class MedicalFields(StrictModel):
    healthFundMember: str
    natureOfAccident: str
    medicalDiagnoses: str

class Form(StrictModel):
    lastName: str
    firstName: str
    idNumber: str
    gender: str
    dateOfBirth: DateParts
    address: Address
    landlinePhone: str
    mobilePhone: str
    jobType: str
    dateOfInjury: DateParts
    timeOfInjury: str
    accidentLocation: str
    accidentAddress: str
    accidentDescription: str
    injuredBodyPart: str
    signature: str
    formFillingDate: DateParts
    formReceiptDateAtClinic: DateParts
    medicalInstitutionFields: MedicalFields

class Evidence(StrictModel):
    field: str
    source_ids: list[str]

class Extraction(StrictModel):
    form: Form
    evidence: list[Evidence]

def flatten(data, prefix=''):
    result = {}
    for k, v in data.items():
        path = f'{prefix}.{k}' if prefix else k
        if isinstance(v, dict):
            result.update(flatten(v, path))
        else:
            result[path] = v
    return result

def blank_form():
    def blank(model):
        return {k: blank(f.annotation) if isinstance(f.annotation, type) and issubclass(f.annotation, BaseModel) else '' for k, f in model.model_fields.items()}
    return Form.model_validate(blank(Form))
