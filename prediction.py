import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- Load Data ----------------
df = pd.read_csv("Employee_Attrition.csv")

# Load Attrition model & files
with open("models/rf_top10_attrition_model.pkl", "rb") as f:
    model_attr = pickle.load(f)
with open("models/scaler_top10.pkl", "rb") as f:
    scaler_attr = pickle.load(f)
with open("models/top10_features.pkl", "rb") as f:
    top10_features_attr = pickle.load(f)

# Load Performance model & files
with open("models/rf_top10_perf_model.pkl", "rb") as f:
    model_perf = pickle.load(f)
with open("models/scaler_top10_perf.pkl", "rb") as f:
    scaler_perf = pickle.load(f)
with open("models/top10_features_perf.pkl", "rb") as f:
    top10_features_perf = pickle.load(f)

# Label encoders (common)
with open("models/label_encoders.pkl", "rb") as f:
    label_encoders = pickle.load(f)

# ---------------- Streamlit Page Config ----------------
st.set_page_config(page_title="Employee Attrition Dashboard", layout="wide")

# ---------------- Sidebar ----------------
menu = st.sidebar.selectbox("🚪 Navigation",
                            ["Home", "Predict Employee Attrition", "Predict Performance Rating"])

# ---------------- Filters ----------------
st.sidebar.markdown("### 🔍 Filters (for KPIs)")
dept_filter = st.sidebar.multiselect("Department", options=df["Department"].unique())
jobrole_filter = st.sidebar.multiselect("Job Role", options=df["JobRole"].unique())
gender_filter = st.sidebar.multiselect("Gender", options=df["Gender"].unique())

# Apply filters
df_filtered = df.copy()
if dept_filter:
    df_filtered = df_filtered[df_filtered["Department"].isin(dept_filter)]
if jobrole_filter:
    df_filtered = df_filtered[df_filtered["JobRole"].isin(jobrole_filter)]
if gender_filter:
    df_filtered = df_filtered[df_filtered["Gender"].isin(gender_filter)]

# ---------------- PAGE 1: Home ----------------
if menu == "Home":
    st.title("👨‍💼📊 Employee Attrition Insights Dashboard")

    # KPIs
    total_employees = len(df_filtered)
    attrition_count = df_filtered['Attrition'].value_counts().get("Yes", 0)
    attrition_rate = (attrition_count / total_employees) * 100 if total_employees > 0 else 0
    avg_income = df_filtered['MonthlyIncome'].mean() if total_employees > 0 else 0
    avg_years = df_filtered['YearsAtCompany'].mean() if total_employees > 0 else 0

    # ---------- KPI CARDS ----------
    st.subheader("Key Metrics")
    col1, col2, col3, col4 = st.columns(4)


    with col1:
        st.markdown(f"""
            <div style="background:#AED6F1;padding:15px;border-radius:10px;text-align:center">
                <h4 style="color:#154360;">Total Employees</h4>
                <h2 style="color:#154360;">{total_employees}</h2>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div style="background:#F5B7B1;padding:15px;border-radius:10px;text-align:center">
                <h4 style="color:#641E16;">Attrition Rate (%)</h4>
                <h2 style="color:#641E16;">{attrition_rate:.2f}%</h2>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div style="background:#ABEBC6;padding:15px;border-radius:10px;text-align:center">
                <h4 style="color:#0B5345;">Avg Monthly Income</h4>
                <h2 style="color:#0B5345;">₹{avg_income:,.0f}</h2>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
            <div style="background:#F9E79F;padding:15px;border-radius:10px;text-align:center">
                <h4 style="color:#7D6608;">Avg Years at Company</h4>
                <h2 style="color:#7D6608;">{avg_years:.1f}</h2>
            </div>
        """, unsafe_allow_html=True)

    
    # ---------- TABS ----------
    tab1, tab2, tab3 = st.tabs(["📊 Bar Charts", "🥧 Pie Charts", "🔍 Additional Analysis"])

    # ---------------- Tab 1: Bar Charts ----------------
    with tab1:
        st.subheader("Attrition Count by Job Role, Department, Education Field")

        def plot_attrition_bar(column_name, title):
            attrition_counts = df[df['Attrition'] == "Yes"][column_name].value_counts()
            fig, ax = plt.subplots()
            attrition_counts.plot(kind='bar', ax=ax, color='tomato', edgecolor='black')
            ax.set_title(title, fontsize=14)
            ax.set_xlabel(column_name, fontsize=12)
            ax.set_ylabel("Count", fontsize=12)
            plt.xticks(rotation=45, ha='right')
            st.pyplot(fig)

        plot_attrition_bar("JobRole", "Attrition Count by Job Role")
        plot_attrition_bar("Department", "Attrition Count by Department")
        plot_attrition_bar("EducationField", "Attrition Count by Education Field")

    # ---------------- Tab 2: Pie Charts ----------------
    with tab2:
        st.subheader("Attrition by Gender and Marital Status")

        def plot_attrition_pie(column_name, title):
            attrition_counts = df[df['Attrition'] == "Yes"][column_name].value_counts()
            fig, ax = plt.subplots()
            attrition_counts.plot(kind='pie', autopct='%1.1f%%', startangle=90,
                                  colors=['skyblue', 'lightgreen', 'orange'], ax=ax)
            ax.set_ylabel("")
            ax.set_title(title, fontsize=14)
            st.pyplot(fig)

        plot_attrition_pie("Gender", "Attrition by Gender")
        plot_attrition_pie("MaritalStatus", "Attrition by Marital Status")
        plot_attrition_pie("OverTime", "Attrition by OverTime")

    # ---------------- Tab 3: Additional Analysis ----------------
    with tab3:
        st.subheader("🔍 Additional Attrition Insights")

        # 1. Attrition by Age Group
        with st.expander("Attrition by Age Group"):
            df['AgeGroup'] = pd.cut(df['Age'], bins=[18,25,35,45,55,65],
                                    labels=['18-25','26-35','36-45','46-55','56-65'])
            age_attrition = df[df['Attrition']=="Yes"]['AgeGroup'].value_counts()
            fig, ax = plt.subplots()
            age_attrition.plot(kind='bar', color='coral', edgecolor='black', ax=ax)
            ax.set_title("Attrition by Age Group")
            ax.set_xlabel("Age Group")
            ax.set_ylabel("Count")
            st.pyplot(fig)

        # 2. Attrition vs Monthly Income
        with st.expander("Attrition vs Monthly Income"):
            fig, ax = plt.subplots(figsize=(6,4))
            sns.boxplot(x='Attrition', y='MonthlyIncome', data=df, ax=ax, palette=['lightgreen','tomato'])
            ax.set_title("Attrition vs Monthly Income")
            st.pyplot(fig)

        # 3. Attrition by Job Satisfaction
        with st.expander("Attrition by Job Satisfaction"):
            fig, ax = plt.subplots()
            df[df['Attrition']=="Yes"]["JobSatisfaction"].value_counts().sort_index().plot(
                kind='bar', color='skyblue', ax=ax)
            ax.set_title("Attrition by Job Satisfaction")
            ax.set_xlabel("Job Satisfaction Level")
            ax.set_ylabel("Count")
            st.pyplot(fig)

        # 4. Attrition vs Years at Company
        with st.expander("Attrition vs Years at Company"):
            fig, ax = plt.subplots(figsize=(6,4))
            sns.boxplot(x='Attrition', y='YearsAtCompany', data=df, ax=ax, palette=['lightgreen','tomato'])
            ax.set_title("Attrition vs Years at Company")
            st.pyplot(fig)

        # 5. Correlation Heatmap
        with st.expander("Correlation Heatmap"):
            numeric_cols = df.select_dtypes(include=['int64','float64']).columns
            corr = df[numeric_cols].corr()
            fig, ax = plt.subplots(figsize=(8,6))
            sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
            ax.set_title("Correlation Matrix of Numeric Features")
            st.pyplot(fig)

# ---------------- PAGE 2: Predict Employee Attrition ----------------
elif menu == "Predict Employee Attrition":
    st.title("👨‍💼 Predict Employee Attrition (Top 10 Features)")

    user_input = {}
    for feature in top10_features_attr:
        if feature in label_encoders:  
            # Categorical → dropdown
            options = list(label_encoders[feature].classes_)
            user_input[feature] = st.selectbox(f"{feature}:", options)
        else:  
            # Numeric → bounded input using dataset min/max
            min_val = int(df[feature].min())
            max_val = int(df[feature].max())
            mean_val = int(df[feature].mean())
            user_input[feature] = st.number_input(f"{feature}:", min_value=min_val, max_value=max_val, value=mean_val)

    if st.button("Predict Attrition"):
        input_df = pd.DataFrame([user_input])
        input_df = input_df[top10_features_attr]  # ensure correct order

        # Encode categorical
        for col, le in label_encoders.items():
            if col in input_df.columns:
                input_df[col] = le.transform(input_df[col])

        # Scale numeric
        numeric_cols = input_df.select_dtypes(include=['int64','float64']).columns
        input_df[numeric_cols] = scaler_attr.transform(input_df[numeric_cols])

        # Predict
        pred = model_attr.predict(input_df)[0]
        proba = model_attr.predict_proba(input_df)[0]

        st.write(f"**Prediction:** {'Attrition, Employee is likely to leave' if pred == 1 else 'No Attrition, Employee is likely to stay'}")
        st.write(f"**Probability of Attrition:** {proba[1]*100:.2f}%")



# ---------------- PAGE 3: Predict Performance Rating ----------------
elif menu == "Predict Performance Rating":
    st.title("📈 Predict Employee Performance Rating (Top 10 Features)")

    user_input = {}
    for feature in top10_features_perf:
        if feature in label_encoders:  
            options = list(label_encoders[feature].classes_)
            user_input[feature] = st.selectbox(f"{feature}:", options)
        else:
            min_val = int(df[feature].min())
            max_val = int(df[feature].max())
            mean_val = int(df[feature].mean())
            user_input[feature] = st.number_input(f"{feature}:", min_value=min_val, max_value=max_val, value=mean_val)

    if st.button("Predict Performance Rating"):
        input_df = pd.DataFrame([user_input])
        input_df = input_df[top10_features_perf]  # ensure correct order

        # Encode categorical
        for col, le in label_encoders.items():
            if col in input_df.columns:
                input_df[col] = le.transform(input_df[col])

        # Scale numeric
        numeric_cols = input_df.select_dtypes(include=['int64','float64']).columns
        input_df[numeric_cols] = scaler_perf.transform(input_df[numeric_cols])

        # Predict
        pred = model_perf.predict(input_df)[0]
        proba = model_perf.predict_proba(input_df)[0]

        st.write(f"**Predicted Performance Rating:** {pred}")
    

