from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

from src.preprocessing import ohe_transform

# init APP
app = FastAPI()

# Load model and Threshold
model = joblib.load("models/rf_model.pkl")
threshold = joblib .load("models/best_threshold.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

#load encoder (sesuai preprocessing)
ohe_default = joblib.load("models/ohe_default_on_file.pkl")
ohe_home = joblib.load("models/ohe_home_ownership.pkl")
ohe_grade = joblib.load("models/ohe_loan_grade.pkl")
ohe_intent = joblib.load("models/ohe_loan_intent.pkl")

# ====================
# input schema
# ====================
class Item(BaseModel):
    person_age: int
    person_income: float
    person_emp_length: float
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_cred_hist_length: float

    person_home_ownership: str
    loan_intent: str
    loan_grade: str
    cb_person_default_on_file: str

# ====================
# endpoint
# ====================
@app.post("/predict")
def predict(data: Item):

    # convert input to dataframe
    df = pd.DataFrame([data.model_dump()])

    # Apply OHE
    df = ohe_transform(df, "cb_person_default_on_file", "default", ohe_default)
    df = ohe_transform(df, "person_home_ownership", "home", ohe_home)
    df = ohe_transform(df, "loan_grade", "grade", ohe_grade)
    df = ohe_transform(df, "loan_intent", "intent", ohe_intent)

    # Align columns with training data
    df_processed = df.reindex(columns= feature_columns, fill_value=0)

    #predict probability 
    proba = model.predict_proba(df_processed)[:, 1][0]

    # apply threshold
    if isinstance(threshold, dict):
        pred = int(proba >= threshold["threshold"])
    else:
        pred = int(proba >= threshold)

    # return result
    return{
        "probability": float(proba),
        "prediction" : pred
    }