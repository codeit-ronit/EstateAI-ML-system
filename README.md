# 🏠 EstateAI (End-to-End ML Project)

## 📌 Overview
This project is a complete **end-to-end machine learning system** that predicts house prices using structured housing data.  
It covers the **entire ML lifecycle** — from data ingestion and preprocessing to model training, experiment tracking, and API deployment.

The final model is deployed as a **REST API using FastAPI**, making it production-ready and usable by frontend or external systems.

---

## 🚀 Tech Stack
- **Python**
- **Pandas, NumPy**
- **Scikit-learn**
- **ZenML** (ML Pipelines & Orchestration)
- **MLflow** (Experiment Tracking)
- **FastAPI** (Model Deployment)
- **Uvicorn** (ASGI Server)

---

## 🧠 Machine Learning Pipeline
Implemented using **ZenML**, the pipeline includes:

1. **Data Ingestion**
   - Loads raw housing data
2. **Missing Value Handling**
   - Mean / most-frequent imputation
3. **Feature Engineering**
   - Numerical & categorical separation
4. **Outlier Detection**
5. **Train-Test Split**
6. **Model Training**
   - Linear Regression with preprocessing pipeline
7. **Model Evaluation**
   - RMSE & R² metrics
8. **Experiment Tracking**
   - Logged using MLflow

---

## 📊 Experiment Tracking (MLflow)
- Tracks parameters, metrics, and artifacts
- Multiple runs stored locally
- Enables comparison between experiments

---

## 🌐 API Deployment (FastAPI)

The trained model is deployed as a REST API.

### Endpoints:
- `GET /` → Health Check
- `POST /predict` → Predict house price

---

## 🔁 Prediction Flow

1. User sends JSON input to `/predict`
2. FastAPI validates input
3. Input converted to Pandas DataFrame
4. Same preprocessing pipeline applied
5. Trained model generates prediction
6. API returns predicted price

---

### Example Request:
```json
{
  "Order": 1,
  "PID": 5286,
  "MS_SubClass": 20,
  "Lot_Frontage": 80,
  "Lot_Area": 9600,
  "Overall_Qual": 7,
  "Overall_Cond": 5,
  "Year_Built": 2005,
  "Year_Remod_Add": 2005,
  "Mas_Vnr_Area": 200,
  "BsmtFin_SF_1": 900,
  "BsmtFin_SF_2": 0,
  "Bsmt_Unf_SF": 300,
  "Total_Bsmt_SF": 1200,
  "First_Flr_SF": 1200,
  "Second_Flr_SF": 0,
  "Low_Qual_Fin_SF": 0,
  "Gr_Liv_Area": 1200,
  "Bsmt_Full_Bath": 1,
  "Bsmt_Half_Bath": 0,
  "Full_Bath": 2,
  "Half_Bath": 1,
  "Bedroom_AbvGr": 3,
  "Kitchen_AbvGr": 1,
  "TotRms_AbvGrd": 6,
  "Fireplaces": 1,
  "Garage_Yr_Blt": 2005,
  "Garage_Cars": 2,
  "Garage_Area": 500,
  "Wood_Deck_SF": 0,
  "Open_Porch_SF": 50,
  "Enclosed_Porch": 0,
  "ThreeSsn_Porch": 0,
  "Screen_Porch": 0,
  "Pool_Area": 0,
  "Misc_Val": 0,
  "Mo_Sold": 6,
  "Yr_Sold": 2010
}
```

---

## ✅ Example Response

```json
{
  "predicted_price": 200.23
}
```

Note: The predicted value is in a normalized scale due to preprocessing during training.

---

## ▶️ How to Run Locally

```bash
# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Train the model
python run_pipeline.py

# Start API server
uvicorn app:app --reload
```

---

## 📄 Open Swagger UI in Browser

Visit [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to access the interactive API documentation.

---

## 👩‍💻 Author

**Ronit Kumar Choudhary**  
B.Tech CSE (AI)  
Aspiring ML Engineer | MLOps Enthusiast
