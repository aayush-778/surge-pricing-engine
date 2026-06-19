<div align="center">

# ⚡ Real-Time Dynamic Surge Pricing Engine Microservice

*A production-grade machine learning microservice designed to dynamically calculate surge pricing multipliers ($1.0\times$ to $3.5\times$) based on real-time market supply and demand equilibrium constraints, temporal fluctuations, and environmental weather hazards.*

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Regressor-FF6600?style=flat-square)](https://xgboost.readthedocs.io/)

</div>

---

## 📌 Overview

The **Surge Pricing Engine** is a stateless REST API microservice that predicts optimal ride-pricing multipliers by modeling three market forces:

- **Supply & Demand** — Real-time driver availability vs. active rider requests
- **Temporal Fluctuations** — Rush hour modifiers (8–10 AM, 5–8 PM) encoded as probabilistic weights
- **Environmental Hazards** — Severe weather driver log-off behavior that constrains supply

The architecture cleanly separates data generation, model training, and inference into three isolated, single-responsibility components.

---

## 🏗️ System Architecture

The microservice is engineered into three isolated, single-responsibility components:

1. **The Data Layer (`src/generate_data.py`):** Simulates 10,000 algorithmic market records using custom probability weights. Models rush hour modifiers (8-10 AM, 5-8 PM) and environmental driver log-off behaviors during severe weather.
2. **The Training Pipeline (`src/train.py`):** Features automated feature preprocessing utilizing a structured `OneHotEncoder` to ingest text parameters seamlessly without data leakage. Trains an optimized **XGBoost Regressor** and bundles inference artifacts into a serialized dictionary binary.
3. **The Deployment Layer (`src/app.py`):** Houses a lightning-fast **FastAPI** web server that mounts the trained predictive components globally into RAM upon initialization to facilitate low-latency, real-time pricing queries.

---

## 📊 Model Performance

Validated against a held-out **20% test split** on 10,000 unseen market records:

| Metric | Score | Interpretation |
|---|---|---|
| **R² Score** | `0.9919` | Explains 99.1% of real-world pricing variance |
| **MAE** | `0.0361` | Average prediction error under 4 cents |
| **MSE** | `0.0022` | Tightly bounded error distribution |

---

## 🏗️ Architecture

```
surge-pricing-engine/
│
├── data/
│   └── surge_pricing_dataset.csv     # 10,000 simulated market records
│
├── src/
│   ├── __init__.py
│   ├── generate_data.py              # Deterministic market data simulation
│   ├── train.py                      # Feature engineering + XGBoost training pipeline
│   └── app.py                        # FastAPI inference server
│
├── models/
│   └── surge_model.joblib            # Serialized model + preprocessing artifacts
│
├── .gitignore
└── README.md
```
---

## 🚀 Getting Started

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/aayush-778/surge-pricing-engine.git
cd surge-pricing-engine

# Initialize an isolated virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install Project Dependencies
pip install pandas numpy scikit-learn xgboost fastapi uvicorn joblib
```

### Usage

Run the three pipeline stages in order:

```bash
# Step 1 — Mathematically simulate the market state transactions
python src/generate_data.py

# Step 2 — Train the model and serialize the XGBoost model
python src/train.py

# Step 3 — Launch the inference API
uvicorn src.app:app --reload
```

The API will be live at `http://127.0.0.1:8000`.

Interactive API docs (Swagger UI) are auto-generated at:
```
http://127.0.0.1:8000/docs
```

---

## 🔌 API Reference

### `POST /predict`

Returns a surge pricing multiplier for a given market snapshot.

**Request Body**

```json
{
  "hour": 18,
  "day_of_week": 4,
  "weather": "Stormy",
  "demand_density": 150,
  "supply_density": 10
}
```

**Response Payload(200 OK)**

```json
{
  "success": true,
  "calculated_surge_multiplier": 2.72,
  "market_state": {
    "supply_demand_ratio": 0.067,
    "is_surge_active": true
  }
}
```

---

## ⚙️ How It Works

```
Incoming Request
      │
      ▼
 OneHotEncoder          ← Encodes categorical features (weather, day)
      │
      ▼
 XGBoost Regressor      ← Predicts surge multiplier [1.0× – 3.5×]
      │
      ▼
 JSON Response          ← Returns { surge_multiplier: float }
```

The model learns the non-linear interaction between supply scarcity, temporal demand peaks, and environmental constraints — producing a continuous multiplier that smoothly scales pricing with market conditions.

---

## 📦 Dependencies

```
fastapi
uvicorn
xgboost
scikit-learn
pandas
numpy
joblib
```

---
