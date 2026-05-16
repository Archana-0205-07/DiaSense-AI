import streamlit as st
from src.predict import predict_diabetes


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="DiaSense AI",
    page_icon="🩺",
    layout="wide"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* Main title */
.main-title {
    font-size: 52px;
    font-weight: bold;
    color: #4F8BF9;
    text-align: center;
    margin-top: 10px;
}


/* Subtitle */
.subtitle {
    font-size: 20px;
    color: #CCCCCC;
    text-align: center;
    margin-bottom: 40px;
}


/* Result text */
.result-text {
    font-size: 30px;
    font-weight: bold;
    text-align: center;
}


/* Success */
.success-text {
    color: #00E676;
}


/* Danger */
.danger-text {
    color: #FF5252;
}


/* Footer */
.footer {
    text-align: center;
    color: #AAAAAA;
    margin-top: 40px;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- TITLE ----------------

st.markdown(
    '<div class="main-title">🩺 DiaSense AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Diabetes Prediction System using Machine Learning</div>',
    unsafe_allow_html=True
)


# ---------------- SIDEBAR ----------------

st.sidebar.header("Patient Health Details")


pregnancies = st.sidebar.number_input(
    "Pregnancies", 0, 20, 1
)

glucose = st.sidebar.number_input(
    "Glucose Level", 0, 300, 120
)

blood_pressure = st.sidebar.number_input(
    "Blood Pressure", 0, 200, 70
)

skin_thickness = st.sidebar.number_input(
    "Skin Thickness", 0, 100, 20
)

insulin = st.sidebar.number_input(
    "Insulin Level", 0, 900, 80
)

bmi = st.sidebar.number_input(
    "BMI", 0.0, 70.0, 25.0
)

dpf = st.sidebar.number_input(
    "Diabetes Pedigree Function", 0.0, 3.0, 0.5
)

age = st.sidebar.number_input(
    "Age", 1, 120, 30
)


# ---------------- MAIN LAYOUT ----------------

col1, col2 = st.columns([2, 1])


# LEFT SECTION
with col1:

    st.subheader("Prediction Dashboard")

    if st.button("Predict Diabetes", use_container_width=True):

        input_data = [
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            dpf,
            age
        ]

        prediction, probability = predict_diabetes(input_data)

        diabetic_probability = probability[0][1] * 100

        st.write("### Prediction Result")

        # High risk
        if prediction == 1:

            st.markdown(
                f'<p class="result-text danger-text">⚠️ High Risk of Diabetes</p>',
                unsafe_allow_html=True
            )

            st.error(
                f"Diabetes Probability: {diabetic_probability:.2f}%"
            )

            st.progress(int(diabetic_probability))

            colA, colB = st.columns(2)

            with colA:
                st.metric("Glucose", glucose)

            with colB:
                st.metric("BMI", bmi)

            st.write("### Health Recommendations")
            st.write("✔ Consult a healthcare professional")
            st.write("✔ Maintain healthy diet")
            st.write("✔ Exercise regularly")
            st.write("✔ Monitor blood sugar levels")

        # Low risk
        else:

            healthy_probability = 100 - diabetic_probability

            st.markdown(
                f'<p class="result-text success-text">✅ Low Risk of Diabetes</p>',
                unsafe_allow_html=True
            )

            st.success(
                f"Healthy Probability: {healthy_probability:.2f}%"
            )

            st.progress(int(healthy_probability))

            colA, colB = st.columns(2)

            with colA:
                st.metric("Glucose", glucose)

            with colB:
                st.metric("BMI", bmi)

            st.write("### Healthy Lifestyle Tips")
            st.write("✔ Continue balanced diet")
            st.write("✔ Stay physically active")
            st.write("✔ Regular health checkups")
            st.write("✔ Maintain healthy sleep")


# RIGHT SECTION
with col2:

    st.subheader("Project Information")

    st.write("""
    AI-powered diabetes prediction system built using Machine Learning.

    ### Technologies
    - Python
    - Scikit-learn
    - Streamlit
    - Pandas
    - NumPy

    ### Models Tested
    - Logistic Regression
    - Random Forest
    - SVM

    ### Best Model
    Logistic Regression
    """)


# ---------------- FOOTER ----------------

st.markdown(
    """
    <div class="footer">
    Developed with ❤️ by Archana Yennepally | Machine Learning Project
    </div>
    """,
    unsafe_allow_html=True
)