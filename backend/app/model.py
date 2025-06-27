import numpy as np
from tensorflow.keras.models import load_model
import joblib
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "ml", "models", "tf_model.h5")
model = load_model(MODEL_PATH)

def predict_disease_risk(data):
    prediction = model.predict(np.array([data]))
    return prediction[0][0]
