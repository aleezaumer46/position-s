# Position Salary Predictor (Streamlit App)

A local Streamlit web application that predicts employee compensation from seniority level (`Position_Salaries.csv`) using Polynomial Regression (`degree=3`), compared against a Linear Regression baseline.

## Regression Curve

![Position Level vs Salary Prediction](assets/salary_curve.png)

## Evaluation Summary

- **Linear Regression (20% Test Split):** `R² = 0.8451`, `MAE = $82,607.76`
- **Polynomial Regression (`degree=3`, 20% Test Split):** `R² = 0.8763`, `MAE = $70,635.25`
- **Polynomial Regression (Full 10-Level Curve):** `R² = 0.9769`

## Project Files

- `salary_model.py` — Loads `Position_Salaries.csv`, fits Linear & Polynomial models, saves `model.pkl` & `assets/salary_curve.png`
- `app.py` — Interactive Streamlit UI for selecting a reference role or custom seniority level
- `salary.ipynb` — Exploratory regression notebook
- `tests/test_salary.py` — Automated `pytest` checks for dataset, model accuracy, and Streamlit UI

## Running Locally

```bash
pip install -r requirements.txt
python salary_model.py
streamlit run app.py
pytest -v
```
