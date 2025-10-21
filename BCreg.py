import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

datasets = {
    "min": "breast_cancer_cleaned_min.xlsx",
    "max": "breast_cancer_cleaned_max.xlsx",
    "mean": "breast_cancer_cleaned_mean.xlsx",
    "with deleted NAN" : "breast_cancer_cleaned.xlsx"
}

models = {
    "L1": LogisticRegression(penalty='l1', solver='liblinear', max_iter=2000),
    "L2": LogisticRegression(penalty='l2', solver='lbfgs', max_iter=2000),
    "ElasticNet": LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, max_iter=2000)
}

for dname, file in datasets.items():
    df = pd.read_excel(file)
    X = df.drop(columns=['diagnosis'])
    y = df['diagnosis']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    print(f"\nDataset {dname.upper()}")
    for mname, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"{mname} → {acc*100:.2f}%")
