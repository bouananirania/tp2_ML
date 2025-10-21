from matplotlib import pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns

datasets = {
    "min": "breast_cancer_cleaned_min.xlsx",
    "max": "breast_cancer_cleaned_max.xlsx",
    "mean": "breast_cancer_cleaned_mean.xlsx",
    "with deleted NAN" : "breast_cancer_cleaned.xlsx"
}

for name, file in datasets.items():
    df = pd.read_excel(file)
    X = df.drop(columns=['diagnosis'])
    y = df['diagnosis']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = LogisticRegression(max_iter=2000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Dataset {name.upper()} -> Précision : {acc*100:.2f}%")
    