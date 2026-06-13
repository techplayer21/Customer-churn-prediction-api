from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("models/model.pkl")
encoders = joblib.load("models/encoders.pkl")
class Customer(BaseModel):
    CreditScore: int
    Geography: str
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float

@app.get("/")
def home():
    return {"message": "Customer Churn API"}

@app.post("/predict")
def predict(customer: Customer):
    data = pd.DataFrame([customer.dict()])
    
    for col in encoders:
        le = encoders[col]
        data[col] = le.transform(data[col])

    prediction = model.predict(data)[0]
    
    probability = model.predict_proba(data)[0][1]
    
    return {
        "prediction": int(prediction),
        "result": "Will Churn" if prediction == 1 else "Will Not Churn",
        "churn_probability": round(float(probability), 4)
    }
    
# Print all routes
HOST = "127.0.0.1"
PORT = 8000

print("\nAvailable Routes:\n")

for route in app.routes:
    print(f"http://{HOST}:{PORT}{route.path}")

print()

