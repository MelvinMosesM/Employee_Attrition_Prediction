import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt
import pickle

# ---------------- Load and Preprocess ----------------
df = pd.read_csv("Employee_Attrition.csv")

df.drop(columns=["EmployeeCount","Over18","EmployeeNumber","StandardHours"], inplace=True)

# Encode categorical features
categorical_cols = df.select_dtypes(include=['object']).columns
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Features and Target
X = df.drop(columns=['Attrition','PerformanceRating'])
y = df['Attrition']

# ---------------- Feature Importance ----------------
rf_temp = RandomForestClassifier(random_state=42)
rf_temp.fit(X, y)
importances = pd.Series(rf_temp.feature_importances_, index=X.columns).sort_values(ascending=False)

# Select top 10
top10_features = list(importances.head(10).index)
X_top10 = X[top10_features]

# ---------------- Scale Features ----------------
scaler_all = StandardScaler()
X_scaled = X.copy()
X_scaled[X_scaled.columns] = scaler_all.fit_transform(X_scaled)

scaler_top10 = StandardScaler()
X_top10_scaled = X_top10.copy()
X_top10_scaled[X_top10_scaled.columns] = scaler_top10.fit_transform(X_top10_scaled)

# ---------------- Train/Test Split ----------------
x_train_all, x_test_all, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
x_train_top10, x_test_top10, _, _ = train_test_split(X_top10_scaled, y, test_size=0.2, random_state=42)

# Apply SMOTE
smote = SMOTE(random_state=42)
X_train_all_sm, y_train_all_sm = smote.fit_resample(x_train_all, y_train)
X_train_top10_sm, y_train_top10_sm = smote.fit_resample(x_train_top10, y_train)

# ---------------- Train Models ----------------
rf_all = RandomForestClassifier(random_state=42)
rf_all.fit(X_train_all_sm, y_train_all_sm)

rf_top10 = RandomForestClassifier(random_state=42)
rf_top10.fit(X_train_top10_sm, y_train_top10_sm)

# ---------------- Evaluation Function ----------------
def evaluate_model(model, x_test, y_test, title):
    y_pred = model.predict(x_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    roc = roc_auc_score(y_test, model.predict_proba(x_test)[:,1])
    
    print(f"\n{title} Results")
    print("-"*50)
    print("Accuracy:", acc)
    print("ROC-AUC:", roc)
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", cm)
    
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Attrition','Attrition'],
                yticklabels=['No Attrition','Attrition'])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {title}")
    plt.show()
    
    return {"accuracy": acc, "roc_auc": roc, "f1": report["1"]["f1-score"], "precision": report["1"]["precision"], "recall": report["1"]["recall"]}

# ---------------- Evaluate Both ----------------
results_all = evaluate_model(rf_all, x_test_all, y_test, "All Features")
results_top10 = evaluate_model(rf_top10, x_test_top10, y_test, "Top 10 Features")

# ---------------- Compare ----------------
comparison_df = pd.DataFrame([results_all, results_top10], index=["All Features", "Top 10 Features"])
print("\nComparison Table:\n", comparison_df)

plt.figure(figsize=(7,4))
sns.barplot(data=comparison_df.reset_index().melt(id_vars="index"), x="variable", y="value", hue="index")
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.show()
