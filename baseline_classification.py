#libraries import
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, recall_score, roc_auc_score

# 1. Loading the dataset (update path to your downloaded CSV this is for my laptop)
df = pd.read_csv("data/Drinking_Water_Quality_Distribution_Monitoring_Data.csv")

features = [
    "Turbidity (NTU)",
    "Residual Free Chlorine (mg/L)",
    "Fluoride (mg/L)",
]
target_col = "Coliform (Quanti-Tray) (MPN /100mL)"

# 2. Data preprocessing: Clean numeric columns & create binary contamination label
df = df.dropna(subset=[target_col]).copy()
for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["contaminated"] = (df[target_col].astype(str).str.strip() != "<1").astype(int)

X = df[features]
y = df["contaminated"]

# 3. Stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Leakage-free pipelines with class balancing
models = {
    "Logistic Regression": LogisticRegression(class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=42
    ),
}

for name, clf in models.items():
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", clf),
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)[:, 1]

#Final results checking    
    print(f"\n=== {name} ===")
    print(f"Recall (Sensitivity): {recall_score(y_test, preds):.3f}")
    print(f"ROC-AUC:              {roc_auc_score(y_test, probs):.3f}")
    print(classification_report(y_test, preds, zero_division=0))
