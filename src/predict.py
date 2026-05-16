import joblib
import pandas as pd


# Load trained model
model = joblib.load("models/diabetes_model.pkl")

# Load scaler
scaler = joblib.load("models/scaler.pkl")


def predict_diabetes(input_data):

    columns = [
        'Pregnancies',
        'Glucose',
        'BloodPressure',
        'SkinThickness',
        'Insulin',
        'BMI',
        'DiabetesPedigreeFunction',
        'Age'
    ]

    # Convert input into DataFrame
    input_df = pd.DataFrame([input_data], columns=columns)

    # Scale input
    scaled_input = scaler.transform(input_df)

    # Predict
    prediction = model.predict(scaled_input)

    # Prediction probability
    probability = model.predict_proba(scaled_input)

    return prediction[0], probability