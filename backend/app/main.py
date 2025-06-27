from fastapi import FastAPI
from app.api import router

app = FastAPI(title="Chronic Disease Risk Predictor")
app.include_router(router)
