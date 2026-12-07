
# Employee Salary & Compensation Estimator

import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Employee Salary Estimator",
    page_icon="💼",
    layout="wide"
)

# Load Model and Dataset
@st.cache_resource
def load_model():
    return joblib.load("models/best_salary_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("dataset/employee_salary_cleaned.csv")

model = load_model()
df = load_data()

# Application Heading
st.title("💼 Employee Salary & Compensation Estimator")

st.write(
    "Predict annual employee compensation using "
    "Machine Learning."
)

st.divider()

# Sidebar
st.sidebar.header("Employee Information")

age = st.sidebar.slider(
    "Age",
    min_value=18,
    max_value=65,
    value=25
)

experience = st.sidebar.slider(
    "Years of Experience",
    min_value=0,
    max_value=40,
    value=2
)

education = st.sidebar.selectbox(
    "Education Level",
    sorted(df["education_level"].dropna().unique())
)

job_role = st.sidebar.selectbox(
    "Job Role",
    sorted(df["job_role"].dropna().unique())
)

city_tier = st.sidebar.selectbox(
    "City Tier",
    sorted(df["city_tier"].dropna().unique())
)

performance = st.sidebar.slider(
    "Performance Score",
    min_value=float(df["performance_score"].min()),
    max_value=float(df["performance_score"].max()),
    value=float(df["performance_score"].median())
)

skills = st.sidebar.slider(
    "Number of Skills",
    min_value=int(df["num_skills"].min()),
    max_value=int(df["num_skills"].max()),
    value=int(df["num_skills"].median())
)

remote_work = st.sidebar.selectbox(
    "Remote Work",
    ["Non-Remote", "Remote"]
)

# Convert Remote Work to Dataset Format
remote_value = 1 if remote_work == "Remote" else 0

# Prepare Input Data
input_data = pd.DataFrame([{
    "age": age,
    "years_experience": experience,
    "education_level": education,
    "job_role": job_role,
    "city_tier": city_tier,
    "performance_score": performance,
    "num_skills": skills,
    "remote_work": remote_value
}])

# Prediction Section
st.subheader("Salary Prediction")

if st.button("Predict Annual Salary", type="primary"):

    predicted_salary = model.predict(input_data)[0]

    # Market Benchmark for Selected Role
    role_data = df[df["job_role"] == job_role]

    market_average = role_data[
        "annual_salary_usd"
    ].mean()

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Estimated Annual Salary",
            f"${predicted_salary:,.2f}"
        )

    with col2:
        st.metric(
            "Role Average Salary",
            f"${market_average:,.2f}"
        )

    st.divider()

    st.subheader("Salary Benchmarking")

    benchmark_df = pd.DataFrame({
        "Category": ["Predicted Salary", "Role Average"],
        "Salary": [predicted_salary, market_average]
    })

    st.bar_chart(
        benchmark_df.set_index("Category")
    )

    difference = predicted_salary - market_average

    if difference > 0:
        st.success(
            f"Your predicted salary is "
            f"${difference:,.2f} above the role average."
        )
    elif difference < 0:
        st.info(
            f"Your predicted salary is "
            f"${abs(difference):,.2f} below the role average."
        )
    else:
        st.info("Your predicted salary matches the role average.")

    st.caption(
        "Note: This is an estimated salary based on the "
        "trained dataset and is not a guaranteed compensation."
    )

st.divider()

st.subheader("About This Project")

st.write(
    "This application uses a trained Machine Learning "
    "regression model to estimate annual employee salary "
    "based on employee characteristics."
)
