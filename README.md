# EduGuard AI

## Student Dropout Prediction and Early Warning System

A machine learning-based academic research prototype
designed to identify students at risk of dropping out
and support early academic intervention.

## Features

- Interactive analytics dashboard
- Individual student dropout risk prediction
- Low, Medium and High risk classification
- Bulk student prediction using CSV files
- Early warning and intervention recommendations
- What-if analysis
- Student prediction history
- Downloadable prediction reports
- Machine learning model comparison

## Model Performance

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Random Forest | 89.2% | 0.937 |
| Logistic Regression | 89.1% | 0.938 |
| Gradient Boosting | 89.2% | 0.941 |

Selected Model: Random Forest
Selection based on validation ROC-AUC.

## Dataset

UCI Predict Students' Dropout and Academic Success

- Total records: 4424
- Known outcomes: 3630
- Graduates: 2209
- Dropouts: 1421
- Enrolled: 794

Dataset:
https://archive.ics.uci.edu/dataset/697

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Plotly
- SQLite

## Installation and Usage

Tested with Python 3.9.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Limitations

This project is an academic research prototype.
Risk scores are not calibrated probabilities.
Predictions should support counselling, not penalties.
Local institutional validation is required.

## Author

Pulkit Pal


## Live Demo

[Launch EduGuard AI](https://eduguard-ai-pulkit.streamlit.app)

The application is deployed on Streamlit Community Cloud.

