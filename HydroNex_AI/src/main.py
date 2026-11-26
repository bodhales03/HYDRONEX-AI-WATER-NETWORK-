
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ==========================================
# 1. CREATE FASTAPI APP
# ==========================================

app = FastAPI(
    title="HydroNex AI",
    description="Intelligent Water Network Command Center",
    version="1.0.0"
)


# ==========================================
# 2. CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5501",
        "http://localhost:5501"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==========================================
# 3. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "flow_forecasting_model.pkl"

DATA_PATH = BASE_DIR / "dataset" / "2018_SCADA_Flows.csv"

ANOMALY_PATH = BASE_DIR / "dataset" / "potential_anomalies.csv"


# ==========================================
# 4. LOAD MACHINE LEARNING MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model file not found: {MODEL_PATH}")

forecast_model = joblib.load(MODEL_PATH)


# ==========================================
# 5. INPUT MODEL
# ==========================================

class FlowInput(BaseModel):
    Lag_1: float = Field(ge=0, allow_inf_nan=False)
    Rolling_Mean_7: float = Field(ge=0, allow_inf_nan=False)
    Rolling_Std_7: float = Field(ge=0, allow_inf_nan=False)


# ==========================================
# 6. HOME API
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Welcome to HydroNex AI",
        "status": "Backend running"
    }


# ==========================================
# 7. MANUAL FLOW PREDICTION API
# ==========================================

@app.post("/predict")
def predict_flow(data: FlowInput):

    try:
        input_data = pd.DataFrame([{
            "Lag_1": data.Lag_1,
            "Rolling_Mean_7": data.Rolling_Mean_7,
            "Rolling_Std_7": data.Rolling_Std_7
        }])

        prediction = forecast_model.predict(input_data)[0]

        return {
            "predicted_flow": round(float(prediction), 4),
            "unit": "m³/hour"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ==========================================
# 8. AUTOMATIC SCADA PREDICTION API
# ==========================================

@app.get("/predict-latest")
def predict_latest():

    try:

        if not DATA_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="SCADA dataset not found"
            )

        data = pd.read_csv(
            DATA_PATH,
            sep=";",
            decimal=",",
            parse_dates=["Timestamp"]
        )

        if "Timestamp" not in data.columns or "p227" not in data.columns:
            raise HTTPException(
                status_code=400,
                detail="Required columns Timestamp and p227 are missing"
            )

        daily_flow = (
            data.set_index("Timestamp")["p227"]
            .resample("D")
            .mean()
            .dropna()
        )

        if len(daily_flow) < 7:
            raise HTTPException(
                status_code=400,
                detail="Not enough historical data"
            )

        latest_values = daily_flow.tail(7)

        input_data = pd.DataFrame([{
            "Lag_1": float(latest_values.iloc[-1]),
            "Rolling_Mean_7": float(latest_values.mean()),
            "Rolling_Std_7": float(latest_values.std())
        }])

        prediction = forecast_model.predict(input_data)[0]

        prediction_date = (
            daily_flow.index[-1] + pd.Timedelta(days=1)
        )

        return {
            "last_observed_date": str(daily_flow.index[-1].date()),

            "prediction_for": str(prediction_date.date()),

            "lag_1": round(
                float(input_data.iloc[0]["Lag_1"]), 4
            ),

            "rolling_mean_7": round(
                float(input_data.iloc[0]["Rolling_Mean_7"]), 4
            ),

            "rolling_std_7": round(
                float(input_data.iloc[0]["Rolling_Std_7"]), 4
            ),

            "predicted_flow": round(float(prediction), 4),

            "unit": "m³/hour"
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ==========================================
# 9. POTENTIAL ANOMALY ALERT API
# ==========================================

@app.get("/anomalies")
def get_anomalies():

    try:

        if not ANOMALY_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="potential_anomalies.csv not found. Create this file from your notebook first."
            )

        anomalies = pd.read_csv(
            ANOMALY_PATH,
            parse_dates=["Timestamp"]
        )

        required_columns = [
            "Timestamp",
            "p227",
            "p235",
            "PUMP_1",
            "Anomaly",
            "Anomaly_Score"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in anomalies.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Missing columns: {missing_columns}"
            )

        # Isolation Forest: -1 means anomaly

        anomalies = anomalies[
            anomalies["Anomaly"] == -1
        ].copy()

        total_anomalies = len(anomalies)

        anomalies = anomalies.sort_values(
            "Timestamp",
            ascending=False
        )

        latest = anomalies.head(20).copy()

        latest["Timestamp"] = latest["Timestamp"].astype(str)

        return {
            "total_anomalies": int(total_anomalies),

            "displayed_records": int(len(latest)),

            "message": (
                "Potential unusual flow readings. "
                "These are not confirmed water leaks."
            ),

            "alerts": latest.to_dict(orient="records")
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
    
# ==========================================
# 10. FULL HISTORICAL FLOW ANALYTICS API
# ==========================================

@app.get("/historical-flow")
def get_historical_flow():

    try:
        if not DATA_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="SCADA dataset not found"
            )

        data = pd.read_csv(
            DATA_PATH,
            sep=";",
            decimal=",",
            parse_dates=["Timestamp"]
        )

        required_columns = ["Timestamp", "p227", "p235"]

        missing_columns = [
            col for col in required_columns
            if col not in data.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Missing columns: {missing_columns}"
            )

        data = data.dropna(
            subset=["Timestamp", "p227", "p235"]
        )

        daily_flow = (
            data.set_index("Timestamp")[["p227", "p235"]]
            .resample("D")
            .mean()
            .dropna()
            .reset_index()
        )

        daily_flow["Timestamp"] = (
            daily_flow["Timestamp"].dt.strftime("%Y-%m-%d")
        )

        records = daily_flow.to_dict(orient="records")
        if not records:
            raise HTTPException(
        status_code=404,
        detail="No valid historical flow records found"
    )

        return {
            "total_days": len(records),
            "start_date": records[0]["Timestamp"],
            "end_date": records[-1]["Timestamp"],
            "unit": "m³/hour",
            "message": "Daily average historical SCADA flow readings",
            "records": records
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )