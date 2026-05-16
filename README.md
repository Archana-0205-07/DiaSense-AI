# 🩺 DiaSense AI

DiaSense AI is a Machine Learning-based web application that predicts the likelihood of diabetes using patient health data.  
The project uses multiple Machine Learning algorithms and provides predictions through a professional Streamlit dashboard interface.

---

# 🚀 Features

- Diabetes prediction using Machine Learning
- Professional Streamlit web application
- Data preprocessing and feature scaling
- Multiple ML model comparison
- Prediction probability analysis
- Responsive and modern UI
- Health recommendations based on prediction
- Modular project architecture

---

# 🧠 Machine Learning Models Used

The following models were trained and evaluated:

- Logistic Regression
- Random Forest Classifier
- Support Vector Machine (SVM)

### ✅ Best Performing Model
Logistic Regression achieved the best accuracy for this dataset.

---

# 📊 Dataset

Dataset used:
Pima Indians Diabetes Dataset

Features include:
- Pregnancies
- Glucose Level
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

Target:
- Outcome (0 = Non-Diabetic, 1 = Diabetic)

---

# 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Matplotlib
- Seaborn

---

# 📁 Project Structure

```bash
DiaSense-AI/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   └── diabetes.csv
│
├── models/
│   ├── diabetes_model.pkl
│   └── scaler.pkl
│
├── notebooks/
│
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   └── predict.py
│
├── assets/
│   └── screenshots/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore