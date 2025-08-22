# 🚀 Employee_Attrition_Prediction
This project focuses on predicting employee attrition using machine learning models. The goal is to help organizations identify employees at risk of leaving and understand the key drivers of attrition, enabling proactive HR strategies.
 

![Python](https://img.shields.io/badge/Python-3.10-blue.svg)  
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-RandomForest-green.svg)  
![HR Analytics](https://img.shields.io/badge/Domain-HR%20Analytics-orange.svg)  

---

## 📌 Project Overview  
This project predicts **employee attrition** using machine learning. The aim is to help organizations identify employees at risk of leaving and understand the **key drivers of attrition**.  

Two approaches were compared:  
- **All Features Model** → Maximum accuracy but less interpretable.  
- **Top 10 Features Model** → Slightly lower accuracy but simpler, faster, and easier to explain.  

---

## ⚙️ Workflow  
1. **Data Preprocessing**  
   - Removed irrelevant columns (`EmployeeNumber`, `Over18`, etc.)  
   - Encoded categorical features with Label Encoding  
   - Balanced classes using **SMOTE**  

2. **Feature Selection**  
   - Used **Random Forest feature importance** to extract the top 10 most impactful features.  

3. **Model Training & Evaluation**  
   - Trained **Random Forest Classifiers** on both all features and top 10 features  
   - Compared **Accuracy, ROC-AUC, Precision, Recall, F1-score**  

---

## 📊 Results  
| Model              | Accuracy | ROC-AUC | F1 (Attrition class) |
|--------------------|----------|---------|----------------------|
| **All Features**   | 87%      | 0.76    | 0.32                 |
| **Top 10 Features**| 82%      | 0.69    | 0.30                 |

🔑 **Key Attrition Drivers:** `OverTime`, `JobSatisfaction`, `Age`, `MonthlyIncome`, `YearsAtCompany`  

---

## ✅ Why This Matters  
- **All Features:** Best accuracy, but less transparent  
- **Top 10 Features:** More interpretable, efficient, and actionable in HR contexts  
- Shows the trade-off between **predictive performance vs interpretability**  

---
## 🚀 Future Improvements  
- ✅ Add cross-validation for robust evaluation  
- ✅ Deploy via **Streamlit** for interactive predictions  
- ✅ Integrate **SHAP/Explainable AI** for better feature-level insights  

---

## 👨‍💻 Author  
Developed by Melvin Moses M on HR Analytics & Predictive Modeling.  

---  
