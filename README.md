# 🩺 Diabetes Disease Prediction

## Project Overview

This is a machine learning project that predicts whether a person is likely to have diabetes based on diagnostic health measurements. The project is built as **Task 4: Disease Prediction from Medical Data** for the **CodeAlpha Machine Learning Internship**.

A **Random Forest Classifier** is trained on the PIMA Indian Diabetes Dataset, and the model is deployed using **Streamlit** for an interactive web interface.

---

## Objective

To build a simple, beginner-friendly machine learning model that can accurately predict diabetes (Outcome: 0 or 1) based on medical parameters such as glucose level, BMI, age, insulin, and more.

---

## Dataset

**Source:** PIMA Indian Diabetes Dataset

**File:** `dataset/dataset.csv`

**Number of records:** 768

**Target variable:**
- `0` → No Diabetes
- `1` → Diabetes

### Features

| Column | Description |
|--------|-------------|
| Pregnancies | Number of times pregnant |
| Glucose | Plasma glucose concentration (mg/dL) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin fold thickness (mm) |
| Insulin | 2-Hour serum insulin (mu U/ml) |
| BMI | Body mass index (kg/m²) |
| DiabetesPedigreeFunction | Diabetes pedigree function (genetic risk) |
| Age | Age in years |
| Outcome | Target (0 or 1) |

---

## Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning |
| Streamlit | Web application |
| Joblib | Model serialization |

---

## Machine Learning Workflow

1. **Data Loading** – Load dataset using Pandas
2. **Exploration** – Check shape, missing values, and column names
3. **Feature-Target Split** – Separate features (X) and target (y)
4. **Train-Test Split** – 80% training, 20% testing
5. **Model Training** – Train a `RandomForestClassifier`
6. **Evaluation** – Accuracy, Precision, Recall, F1-Score, Confusion Matrix
7. **Model Saving** – Save trained model as `.pkl` using Joblib
8. **Deployment** – Build Streamlit UI for real-time predictions

---

## Folder Structure

```
CodeAlpha_Disease_Prediction/
│
├── app.py                  # Streamlit web application
├── train_model.py          # Model training script
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
│
├── dataset/
│   └── dataset.csv         # PIMA Indian Diabetes Dataset
│
├── models/
│   └── diabetes_model.pkl  # Trained model file
│
└── screenshots/
    └── output.png          # Screenshot of the running app
```

---

## Installation

### 1. Clone or navigate to the project directory

```bash
cd CodeAlpha_Disease_Prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## How to Run

### Step 1: Train the model

```bash
python train_model.py
```

This will:
- Load and explore the dataset
- Train a Random Forest classifier
- Print evaluation metrics
- Save the model to `models/diabetes_model.pkl`

### Step 2: Run the Streamlit app

```bash
streamlit run app.py
```

This will open a web browser with the prediction interface.

---

## Model Evaluation Metrics

After running `train_model.py`, you will see output similar to:

| Metric | Value |
|--------|-------|
| Accuracy | ~0.75 – 0.80 |
| Precision | ~0.70 – 0.78 |
| Recall | ~0.60 – 0.70 |
| F1-Score | ~0.65 – 0.74 |

*(Actual values depend on the random state and dataset split.)*

The model also prints:
- **Confusion Matrix** – True Negatives, False Positives, False Negatives, True Positives
- **Classification Report** – Per-class precision, recall, and F1-score

---

## Screenshots

![Application Screenshot](screenshots/output.png)

---

## LinkedIn Video Explanation Script

> "Hi everyone! For my CodeAlpha Machine Learning Internship, I built a Diabetes Disease Prediction system as Task 4.
>
> The project uses the PIMA Indian Diabetes Dataset which contains medical records of 768 patients with 8 features like glucose level, BMI, age, and insulin.
>
> I used a Random Forest Classifier from Scikit-learn to train the model. After splitting the data into 80% training and 20% testing, the model achieved around 77% accuracy.
>
> The trained model is saved using Joblib and loaded into a Streamlit web application. The app has a clean interface where users can enter patient health metrics and get an instant prediction – either 'likely to have diabetes' or 'not likely to have diabetes'.
>
> The tech stack includes Python, Pandas, NumPy, Scikit-learn, Streamlit, and Joblib. The code is beginner-friendly and well-structured.
>
> You can find the full project on my GitHub. Thanks for watching!"

---

## Conclusion

This project demonstrates a complete end-to-end machine learning workflow — from data loading and preprocessing to model training, evaluation, and deployment. It serves as an excellent beginner-friendly introduction to supervised classification using Random Forest and real-world medical data.

---

**Author:** AJ  
**Internship:** CodeAlpha Machine Learning Internship  
**Task:** 4 — Disease Prediction from Medical Data
