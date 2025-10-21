import pandas as pd
import numpy as np

df = pd.read_excel("air_quality_dataset.xlsx")

cols_check = ['AQI', 'PM2.5', 'PM10', 'Ozone', 'NO2', 'CO', 'SO2', 'Temperature', 'Humidity']

df[cols_check] = df[cols_check].replace(r'^\s*$', np.nan, regex=True)

df[cols_check] = df[cols_check].apply(pd.to_numeric, errors='coerce')

for col in cols_check:
    df.loc[df[col] < 0, col] = np.nan

seuils_max = {
    'AQI': 1000,
    'PM2.5': 1000,
    'PM10': 1000,
    'Ozone': 500,
    'NO2': 500,
    'CO': 100,
    'SO2': 500,
    'Temperature': 70,   
    'Humidity': 100      
}

for col, max_val in seuils_max.items():
    df.loc[df[col] > max_val, col] = np.nan

# === Création des 3 datasets ===
df_min = df.copy()
df_max = df.copy()
df_mean = df.copy()

for col in cols_check:
    
    min_val = df[col].min(skipna=True)
    max_val = df[col].max(skipna=True)
    mean_val = df[col].mean(skipna=True)

    
    df_min[col] = df_min[col].fillna(min_val)
    df_max[col] = df_max[col].fillna(max_val)
    df_mean[col] = df_mean[col].fillna(mean_val)



# Sauvegarde des 3 datasets
df_min.to_excel("air_quality_cleaned_min.xlsx", index=False)
df_max.to_excel("air_quality_cleaned_max.xlsx", index=False)
df_mean.to_excel("air_quality_cleaned_mean.xlsx", index=False)

