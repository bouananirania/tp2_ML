import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, r2_score

datasets = {
    "min": "air_quality_cleaned_min.xlsx",
    "max": "air_quality_cleaned_max.xlsx",
    "mean": "air_quality_cleaned_mean.xlsx",
    "with deleted NAN": "air_quality_cleaned.xlsx"
}

models = {
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1, max_iter=5000),
    "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000)
}

for dname, file in datasets.items():
    df = pd.read_excel(file)
    X = df.drop(columns=['AQI'])
    y = df['AQI']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    print(f"\nDataset {dname.upper()}")
    for mname, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        print(f"{mname} → MSE: {mse:.4f}, R²: {r2:.4f}")
