from fastapi import APIRouter
from pydantic import BaseModel
from app.model import predict_disease_risk
from app.preprocess import preprocess_input

router = APIRouter()

class PatientData(BaseModel):
    age: int
    gender: int
    bmi: float
    blood_pressure: float
    glucose: float

@router.post("/predict")
def predict(data: PatientData):
    input_data = preprocess_input(data)
    prediction = predict_disease_risk(input_data)
    return {"risk": float(prediction)}
