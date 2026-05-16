import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


# Load dataset
def load_data(path):

    df = pd.read_csv(path)

    return df


# Clean dataset
def clean_data(df):

    # Columns where zero values are invalid
    columns = [
        'Glucose',
        'BloodPressure',
        'SkinThickness',
        'Insulin',
        'BMI'
    ]

    # Replace 0 with NaN
    for col in columns:
        df[col] = df[col].replace(0, np.nan)

    # Fill missing values using median
    for col in columns:
        df[col] = df[col].fillna(df[col].median())

    return df


# Separate input and output
def split_features_target(df):

    X = df.drop("Outcome", axis=1)

    y = df["Outcome"]

    return X, y


# Scale features
def scale_features(X_train, X_test):

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    return scaler, X_train_scaled, X_test_scaled