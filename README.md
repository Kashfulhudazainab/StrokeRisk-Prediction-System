# StrokeRisk AI – Stroke Risk Prediction System

## Project Overview

StrokeRisk AI is a machine-learning-based web application developed to predict stroke risk using patient health and demographic information.

The application uses Logistic Regression for prediction and SHAP (SHapley Additive exPlanations) to provide explanations of model predictions.

**Project Track:** CS-451 – Track B (Product Development)

## Main Features

- Stroke-risk prediction using patient information.
- Low Risk and High Risk classification.
- Numerical risk probability display.
- SHAP-based prediction explanations.
- Interactive graphs and prediction analysis.
- Input validation for numerical fields.
- Web-based interface developed using Streamlit.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- SHAP
- Streamlit
- Matplotlib
- Altair
- Joblib

## Dataset

The project uses the publicly available Stroke Prediction Dataset by fedesoriano from Kaggle.

The dataset contains 5,110 records and 12 columns, including demographic and health-related information.

The target variable is `stroke`, which represents the dataset's stroke classification.

## Machine Learning Model

The implemented model is Logistic Regression.

The project includes:
- Data cleaning and preprocessing.
- Exploratory data analysis.
- Stratified training and testing split.
- Model training and prediction.
- Model evaluation.
- SHAP-based explainability.

## Model Evaluation

Results from the current 1,022-record test evaluation:

| Metric | Result |
|---|---:|
| Accuracy | 74.56% |
| Stroke Precision | 13.79% |
| Stroke Recall | 80.00% |
| Stroke F1-score | 23.53% |

The model uses a 0.50 probability threshold for Low Risk and High Risk classification.

These are model evaluation results, not clinical performance guarantees.

## Application Deployment

**Live Application:**  
https://strokerisk-prediction-system-nd8j8vksdkeujtoje6movf.streamlit.app/

## Repository Structure

```text
StrokeRisk-Prediction-System/
│
├── model/
│   └── stroke_risk_model.pkl
│
├── app.py
├── requirements.txt
├── shap_background.npy
└── README.md
```

## Installation and Running Instructions

### 1. Clone the repository

```bash
git clone https://github.com/Kashfulhudazainab/StrokeRisk-Prediction-System.git
```

### 2. Open the project folder

```bash
cd StrokeRisk-Prediction-System
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Limitations

- The dataset contains imbalanced stroke and non-stroke classes.
- The model produces false-positive and false-negative predictions.
- Stroke prediction precision is relatively low.
- The system has not undergone independent clinical validation.
- The application is not intended for medical diagnosis.

## Responsible Use

StrokeRisk AI is an educational project. Its predictions should not replace professional medical advice, diagnosis, or treatment.

## AI Use Statement

AI-assisted tools were used during project development for assistance with selected coding, debugging, and documentation tasks. The development team reviewed and tested the implementation and remains responsible for the submitted work.

## Team Members

- Fatima Bibi
- Kashful Huda Zainab

## Project Type

Academic Software Engineering Project – CS-451, Track B (Product Development).
