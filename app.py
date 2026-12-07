from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Student Wellbeing | Classification Demo",
    page_icon="🎓",
    layout="centered",
)

MODEL_PATH = Path(__file__).parent / "student_depression_best_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

st.title("🎓 Student Wellbeing")
st.subheader("Depression Classification Demo")
st.write(
    "Enter the student's information below to see the classification "
)

st.info(
    "This is an academic machine-learning demonstration. It does not diagnose "
    "depression or replace assessment by a qualified mental-health professional."
)

with st.form("student_form"):
    st.markdown("### Personal information")
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age", min_value=17, max_value=28, value=21, step=1)
        family_background = st.selectbox(
            "Family background",
            ["Lower Middle class", "Middle class", "Rich class"],
        )
        relationship_status = st.selectbox(
            "Relationship status",
            ["Single", "In a Relationship", "Complicated"],
        )

    with col2:
        marital_status = st.selectbox(
            "Marital status", ["Unmarried", "Married", "Separated"]
        )
        living_style = st.selectbox("Living style", ["Bachelor", "Family"])
        friend_circle = st.selectbox("Friend circle", ["Yes", "No"])
        home_division = st.selectbox(
            "Home division",
            [
                "Dhaka", "Chittagong", "Rajshahi", "Khulna",
                "Barisal", "Sylhet", "Rangpur", "Mymensingh",
            ],
        )

    st.markdown("### Academic and financial information")
    col3, col4 = st.columns(2)

    with col3:
        current_semester = st.number_input(
            "Current semester", min_value=0, max_value=13, value=6, step=1
        )
        cgpa = st.number_input(
            "CGPA", min_value=2.25, max_value=4.00, value=3.25, step=0.01,
            format="%.2f",
        )

    with col4:
        cost_without_study = st.number_input(
            "Cost_without_study (dataset field)",
            min_value=0, max_value=32000, value=0, step=100,
            help="The original dataset does not clearly define this field or its unit. Enter a value consistent with the dataset.",
        )

    submitted = st.form_submit_button(
        "Predict classification", type="primary", use_container_width=True
    )

if submitted:
    input_data = pd.DataFrame([{
        "Gender": gender,
        "Age": int(age),
        "Family_background": family_background,
        "Relationship_status": relationship_status,
        "Marital_status": marital_status,
        "Living_style": living_style,
        "Current_semester": int(current_semester),
        "CGPA": float(cgpa),
        "friend_circle": friend_circle,
        "Cost_without_study": int(cost_without_study),
        "Home_division": home_division,
    }])

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    classes = list(model.classes_)
    yes_probability = (
        float(probabilities[classes.index("Yes")]) if "Yes" in classes else None
    )

    st.markdown("---")
    st.markdown("### Model result")

    if str(prediction) == "Yes":
        st.warning("The model classified this record as: **Yes**")
    else:
        st.success("The model classified this record as: **No**")

    if yes_probability is not None:
        st.metric(
            "Model-estimated probability for the 'Yes' class",
            f"{yes_probability * 100:.1f}%",
        )
        st.progress(max(0.0, min(1.0, yes_probability)))


    with st.expander("View submitted input"):
        st.dataframe(input_data, use_container_width=True, hide_index=True)

st.markdown("---")
st.caption(
    "Academic project demo • Model: Support Vector Machine (SVM) • "
)
