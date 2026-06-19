from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import os

# Initialization
app = FastAPI(
    title="Dynamic Surge Pricing API",
    description="ML microservice for predicting real-time price multipliers",
    version="1.0.0"
)

ARTIFACT_PATH = 'models/surge_model.joblib'
artifacts = joblib.load(ARTIFACT_PATH)
model = artifacts['model']
encoder = artifacts['encoder']

class RideRequest(BaseModel):
    hours: int
    day_of_week: int
    weather: str    
    demand_density: int
    supply_density: int

@app.get("/")
def home():
    return {"status": "healthy", "service": "Surge Pricing Engine"}


@app.post("/predict-fare")
def predict_fare(request: RideRequest):
    try:
        input_data = {
            'hours': request.hours,
            'day_of_week': request.day_of_week,
            'demand_density': request.demand_density,
            'supply_density': request.supply_density,
            'supply_demand_ratio': request.supply_density / request.demand_density
        }

        weather_df = pd.DataFrame([{'weather': request.weather}])
        encoded = encoder.transform(weather_df)

        encoded_cols = encoder.get_feature_names_out(['weather'])
        encoded_df = pd.DataFrame(encoded, columns=encoded_cols)

        base_features_df = pd.DataFrame([input_data])
        final_features_df = pd.concat([base_features_df, encoded_df], axis=1)

        pred_multiplier = model.predict(final_features_df)[0]

        return {
            "success": True,
            "calculated_surge_multiplier": float(round(pred_multiplier, 2)),
            "market_state": {
                "supply_demand_ratio": round(input_data['supply_demand_ratio'], 2),
                "is_surge_active": bool(pred_multiplier > 1.05)
            }
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference model processing error: {str(e)}")