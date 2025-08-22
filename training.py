import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import pickle

# Load data
df = pd.read_csv("Employee_Attrition.csv")

# Drop unwanted columns
df.drop(columns=["EmployeeCount","Over18","EmployeeNumber","StandardHours"], inplace=True)

# Encode categorical features
categorical_cols = df.select_dtypes(include=['object']).columns
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Separate features and target
X = df.drop(columns=['Attrition','PerformanceRating'])
y = df['Attrition']

# Identify numeric columns
numeric_cols = X.select_dtypes(include=['int64','float64']).columns

# ---------------- Feature Importance ----------------
rf_temp = RandomForestClassifier(random_state=42)
rf_temp.fit(X, y)
importances = pd.Series(rf_temp.feature_importances_, index=X.columns).sort_values(ascending=False)

# Select top 10 features
top10_features = list(importances.head(10).index)
print("Top 10 features:", top10_features)

X_top10 = X[top10_features]

# Scale numeric features of top10
numeric_cols_top10 = X_top10.select_dtypes(include=['int64','float64']).columns
scaler_top10 = StandardScaler()
X_top10[numeric_cols_top10] = scaler_top10.fit_transform(X_top10[numeric_cols_top10])

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(X_top10, y, test_size=0.2, random_state=42)

# Apply SMOTE
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(x_train, y_train)

# Train RandomForest
rf_top10 = RandomForestClassifier(random_state=42)
rf_top10.fit(X_train_sm, y_train_sm)

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# ----------------- Evaluation -----------------
y_pred = rf_top10.predict(x_test)

# Accuracy
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

# Classification report
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# Plot confusion matrix nicely
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Attrition','Attrition'],
            yticklabels=['No Attrition','Attrition'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Top 10 Features")
plt.show()

# Save model, scaler, label encoders, top10 features
with open("models/rf_top10_attrition_model.pkl", "wb") as f:
    pickle.dump(rf_top10, f)
with open("models/scaler_top10.pkl", "wb") as f:
    pickle.dump(scaler_top10, f)
with open("models/label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)
with open("models/top10_features.pkl", "wb") as f:
    pickle.dump(top10_features, f)


# ---------------- Performance Rating Prediction ----------------
y_perf = df['PerformanceRating']

# Feature importance for Performance Rating
rf_temp_perf = RandomForestClassifier(random_state=42)
rf_temp_perf.fit(X, y_perf)
importances_perf = pd.Series(rf_temp_perf.feature_importances_, index=X.columns).sort_values(ascending=False)

top10_features_perf = list(importances_perf.head(10).index)
print("\nTop 10 features for Performance Rating:", top10_features_perf)

X_top10_perf = X[top10_features_perf]

# Scale
scaler_perf = StandardScaler()
X_top10_perf[X_top10_perf.columns] = scaler_perf.fit_transform(X_top10_perf)

# Train-test split
x_train_p, x_test_p, y_train_p, y_test_p = train_test_split(X_top10_perf, y_perf, test_size=0.2, random_state=42)

# SMOTE (only if imbalance)
smote_perf = SMOTE(random_state=42)
X_train_p_sm, y_train_p_sm = smote_perf.fit_resample(x_train_p, y_train_p)

# Train model
rf_perf = RandomForestClassifier(random_state=42)
rf_perf.fit(X_train_p_sm, y_train_p_sm)

# Evaluate
y_pred_p = rf_perf.predict(x_test_p)
print("\nPerformance Rating Model Accuracy:", accuracy_score(y_test_p, y_pred_p))
print("Classification Report:\n", classification_report(y_test_p, y_pred_p))

cm_perf = confusion_matrix(y_test_p, y_pred_p)
sns.heatmap(cm_perf, annot=True, fmt='d', cmap='Greens',
            xticklabels=sorted(y_perf.unique()),
            yticklabels=sorted(y_perf.unique()))
plt.title("Confusion Matrix - Performance Rating (Top 10 Features)")
plt.show()

# Save
with open("models/rf_top10_perf_model.pkl", "wb") as f:
    pickle.dump(rf_perf, f)
with open("models/scaler_top10_perf.pkl", "wb") as f:
    pickle.dump(scaler_perf, f)
with open("models/top10_features_perf.pkl", "wb") as f:
    pickle.dump(top10_features_perf, f)

# Save label encoders (common for both tasks)
with open("models/label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

