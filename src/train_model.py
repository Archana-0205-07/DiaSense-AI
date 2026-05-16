import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from preprocess import (
    load_data,
    clean_data,
    split_features_target,
    scale_features
)


# Load dataset
df = load_data("data/diabetes.csv")

print("Dataset Loaded Successfully")
print(df.head())


# Clean dataset
df = clean_data(df)

print("\nDataset Cleaned Successfully")


# Split features and target
X, y = split_features_target(df)


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nData Split Completed")


# Scale data
scaler, X_train_scaled, X_test_scaled = scale_features(
    X_train,
    X_test
)

print("\nFeature Scaling Completed")


# Create models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(probability=True)
}


best_model = None
best_accuracy = 0
best_model_name = ""


# Train and evaluate models
for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, predictions)

    print(f"{name} Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Save best model
    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_model = model
        best_model_name = name


# Create models directory if not exists
os.makedirs("models", exist_ok=True)


# Save best model
joblib.dump(best_model, "models/diabetes_model.pkl")

# Save scaler
joblib.dump(scaler, "models/scaler.pkl")


print("\n===================================")
print(f"Best Model: {best_model_name}")
print(f"Best Accuracy: {best_accuracy:.4f}")
print("Model Saved Successfully")
print("===================================")