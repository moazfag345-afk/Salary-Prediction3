
import streamlit as st
import joblib
import pandas as pd

from model.preprocess import preprocess_data

model = joblib.load("model/salary_model.pkl")


st.title("Salary Prediction")
st.write("Predict your expected salary based on your information.")

st.divider()

st.subheader("Employee Information")

job_title = st.selectbox(
    "Job Title",
    [
        "Data Analyst",
        "Data Scientist",
        "Data Engineer",
        "Machine Learning Engineer",
        "Software Engineer",
        "AI Engineer",
        "Business Analyst"
    ]
)

experience_years = st.number_input(
    "Years of Experience",
    min_value=0,
    max_value=60,
    value=3
)

education_level = st.selectbox(
    "Education Level",
    ["High School", "Diploma", "Bachelor", "Master", "PhD"]
)

skills_count = st.number_input(
    "Number of Skills",
    min_value=1,
    max_value=50,
    value=5
)

company_size = st.selectbox(
    "Company Size",
    ["Startup", "Small", "Medium", "Large", "Enterprise"]
)
location = st.selectbox(
    "location",
    ["Australia", "Canada", "Sweden",
     "Remote","Singapore","USA","UK","India","Netherlands","Germany"]
 )

remote_work = st.selectbox(
    "Remote Work",
    ["Yes", "No", "Hybrid"]
)

certifications = st.number_input(
    "Number of Certifications",
    min_value=0,
    max_value=50,
    value=2
)

st.divider()

if st.button("Predict Salary", use_container_width=True):

    employee = {
        "job_title": job_title,
        "experience_years": experience_years,
        "education_level": education_level,
        "skills_count": skills_count,
        "company_size": company_size,
        "location": location,
        "remote_work": remote_work,
        "certifications": certifications
    }

    try:
        input_data = preprocess_data(employee)

        prediction = model.predict(input_data)[0]

        st.success("Prediction Completed!")

        st.metric(
            label="Predicted Salary",
            value=f"{prediction:,.2f}"
        )

    except Exception as e:
        st.error(f"Error: {e}")
