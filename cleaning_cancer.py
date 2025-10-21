import pandas as pd
import numpy as np

df = pd.read_excel("breast-cancer.xlsx")

cols_numeric = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean', 
    'compactness_mean', 'concavity_mean', 'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se', 'compactness_se', 'concavity_se',
    'concave_points_se', 'symmetry_se', 'fractal_dimension_se', 'radius_worst', 'texture_worst', 'perimeter_worst',
    'area_worst', 'smoothness_worst', 'compactness_worst', 'concavity_worst', 'concave_points_worst',
    'symmetry_worst', 'fractal_dimension_worst'
]

cols_check = ['diagnosis'] + cols_numeric


df[cols_check] = df[cols_check].replace(r'^\s*$', np.nan, regex=True)


df[cols_numeric] = df[cols_numeric].apply(pd.to_numeric, errors='coerce')


for col in cols_numeric:
    df.loc[df[col] < 0, col] = np.nan


seuils_max = {
    'radius_mean': 50, 'texture_mean': 50, 'perimeter_mean': 400, 'area_mean': 3000, 'smoothness_mean': 1,
    'compactness_mean': 1, 'concavity_mean': 1, 'concave_points_mean': 1, 'symmetry_mean': 1, 'fractal_dimension_mean': 1,
    'radius_se': 10, 'texture_se': 10, 'perimeter_se': 100, 'area_se': 500, 'smoothness_se': 1,
    'compactness_se': 1, 'concavity_se': 1, 'concave_points_se': 1, 'symmetry_se': 1, 'fractal_dimension_se': 1,
    'radius_worst': 50, 'texture_worst': 50, 'perimeter_worst': 400, 'area_worst': 3000, 'smoothness_worst': 1,
    'compactness_worst': 1, 'concavity_worst': 1, 'concave_points_worst': 1, 'symmetry_worst': 1, 'fractal_dimension_worst': 1
}


for col, max_val in seuils_max.items():
    df.loc[df[col] > max_val, col] = np.nan


df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})


df_min = df.copy()
df_max = df.copy()
df_mean = df.copy()


for col in cols_numeric:
    min_val = df[col].min(skipna=True)
    max_val = df[col].max(skipna=True)
    mean_val = df[col].mean(skipna=True)

    df_min[col] = df_min[col].fillna(min_val)
    df_max[col] = df_max[col].fillna(max_val)
    df_mean[col] = df_mean[col].fillna(mean_val)

# Résumé
print(f"Valeurs uniques de diagnosis : {df['diagnosis'].dropna().unique()}")

# Sauvegarde des 3 versions
df_min.to_excel("breast_cancer_cleaned_min.xlsx", index=False)
df_max.to_excel("breast_cancer_cleaned_max.xlsx", index=False)
df_mean.to_excel("breast_cancer_cleaned_mean.xlsx", index=False)

