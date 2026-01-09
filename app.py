from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# Load trained pipeline
model = joblib.load("trained_model.pkl")

app = FastAPI(title="House Price Predictor API")

# =========================
# INPUT SCHEMA (ALL FEATURES)
# =========================
class HouseInput(BaseModel):
    Order: int
    PID: int
    MS_SubClass: int
    Lot_Frontage: float
    Lot_Area: float
    Overall_Qual: int
    Overall_Cond: int
    Year_Built: int
    Year_Remod_Add: int
    Mas_Vnr_Area: float
    BsmtFin_SF_1: float
    BsmtFin_SF_2: float
    Bsmt_Unf_SF: float
    Total_Bsmt_SF: float
    First_Flr_SF: float
    Second_Flr_SF: float
    Low_Qual_Fin_SF: float
    Gr_Liv_Area: float
    Bsmt_Full_Bath: float
    Bsmt_Half_Bath: float
    Full_Bath: int
    Half_Bath: int
    Bedroom_AbvGr: int
    Kitchen_AbvGr: int
    TotRms_AbvGrd: int
    Fireplaces: int
    Garage_Yr_Blt: float
    Garage_Cars: float
    Garage_Area: float
    Wood_Deck_SF: float
    Open_Porch_SF: float
    Enclosed_Porch: float
    ThreeSsn_Porch: float
    Screen_Porch: float
    Pool_Area: float
    Misc_Val: float
    Mo_Sold: int
    Yr_Sold: int


@app.get("/")
def health():
    return {"status": "API running"}


@app.post("/predict")
def predict_price(data: HouseInput):

    df = pd.DataFrame([{
        "Order": data.Order,
        "PID": data.PID,
        "MS SubClass": data.MS_SubClass,
        "Lot Frontage": data.Lot_Frontage,
        "Lot Area": data.Lot_Area,
        "Overall Qual": data.Overall_Qual,
        "Overall Cond": data.Overall_Cond,
        "Year Built": data.Year_Built,
        "Year Remod/Add": data.Year_Remod_Add,
        "Mas Vnr Area": data.Mas_Vnr_Area,
        "BsmtFin SF 1": data.BsmtFin_SF_1,
        "BsmtFin SF 2": data.BsmtFin_SF_2,
        "Bsmt Unf SF": data.Bsmt_Unf_SF,
        "Total Bsmt SF": data.Total_Bsmt_SF,
        "1st Flr SF": data.First_Flr_SF,
        "2nd Flr SF": data.Second_Flr_SF,
        "Low Qual Fin SF": data.Low_Qual_Fin_SF,
        "Gr Liv Area": data.Gr_Liv_Area,
        "Bsmt Full Bath": data.Bsmt_Full_Bath,
        "Bsmt Half Bath": data.Bsmt_Half_Bath,
        "Full Bath": data.Full_Bath,
        "Half Bath": data.Half_Bath,
        "Bedroom AbvGr": data.Bedroom_AbvGr,
        "Kitchen AbvGr": data.Kitchen_AbvGr,
        "TotRms AbvGrd": data.TotRms_AbvGrd,
        "Fireplaces": data.Fireplaces,
        "Garage Yr Blt": data.Garage_Yr_Blt,
        "Garage Cars": data.Garage_Cars,
        "Garage Area": data.Garage_Area,
        "Wood Deck SF": data.Wood_Deck_SF,
        "Open Porch SF": data.Open_Porch_SF,
        "Enclosed Porch": data.Enclosed_Porch,
        "3Ssn Porch": data.ThreeSsn_Porch,
        "Screen Porch": data.Screen_Porch,
        "Pool Area": data.Pool_Area,
        "Misc Val": data.Misc_Val,
        "Mo Sold": data.Mo_Sold,
        "Yr Sold": data.Yr_Sold
    }])

    prediction = model.predict(df)

    return {"predicted_price": float(prediction[0])}
