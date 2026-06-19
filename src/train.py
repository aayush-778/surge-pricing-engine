import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import joblib
import os

def train_pipeline():
    print("Starting model training pipeline...")

    data_path = 'data/surge_pricing_dataset.csv'
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Run generate_data.py first.")
    
    df = pd.read_csv(data_path)

    X = df.drop(columns=['surge_multiplier'])
    y = df['surge_multiplier']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Handling categorical data (weather)
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    X_train_encoded = encoder.fit_transform(X_train[['weather']])
    X_test_encoded = encoder.transform(X_test[['weather']])

    encoded_cols = encoder.get_feature_names_out(['weather'])
    X_train_encoded_df = pd.DataFrame(X_train_encoded, columns=encoded_cols, index=X_train.index)
    X_test_encoded_df = pd.DataFrame(X_test_encoded, columns=encoded_cols, index=X_test.index)

    X_train_final = pd.concat([X_train.drop(columns=['weather']), X_train_encoded_df], axis=1)
    X_test_final = pd.concat([X_test.drop(columns=['weather']), X_test_encoded_df], axis=1)

    # training and tuning xgboost
    print("Training XGBoost model...")
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )

    model.fit(X_train_final, y_train)
    print("Training complete.")

    # Evaluation of model
    y_pred = model.predict(X_test_final)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nModel error calculation...")
    print("MAE: ", mae)
    print("MSE: ", mse)
    print("R2 score: ", r2)

    # saving both model and encoder so api can process it
    os.makedirs('models', exist_ok=True)

    artifacts = {
        'model': model,
        'encoder': encoder
    }

    model_path = 'models/surge_model.joblib'
    joblib.dump(artifacts, model_path)


if __name__=='__main__':
    train_pipeline()



