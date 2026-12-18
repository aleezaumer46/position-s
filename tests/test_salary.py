"""Automated tests for Position Salary Regression and Streamlit app."""

from streamlit.testing.v1 import AppTest

from salary_model import load_salary_data, predict_salary, train_and_save_model


def test_dataset_and_model_accuracy(tmp_path):
    df = load_salary_data()
    assert len(df) == 10
    assert list(df.columns) == ["Position", "Level", "Salary"]

    metrics = train_and_save_model(save_artifacts=False)
    assert metrics["polynomial_test"]["r2"] > metrics["linear_test"]["r2"]
    assert metrics["polynomial_full_r2"] > 0.97

    lvl6 = predict_salary(6.0)
    lvl9 = predict_salary(9.0)
    assert lvl9 > lvl6 > 100000


def test_streamlit_app_predicts_cleanly():
    at = AppTest.from_file("app.py").run(timeout=15)
    assert not at.exception
    btn = next(b for b in at.button if "Predict Salary" in b.label)
    btn.click().run(timeout=15)
    assert not at.exception
    assert any("Estimated Annual Salary" in s.value for s in at.success)
