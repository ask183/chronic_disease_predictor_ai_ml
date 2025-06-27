def preprocess_input(data):
    return [data.age / 100, data.gender, data.bmi / 50, data.blood_pressure / 200, data.glucose / 200]
