"""Local Streamlit web application for Position Salary Prediction."""

import json
import streamlit as st

from salary_model import ASSETS_DIR, METRICS_PATH, load_salary_data, predict_salary

st.set_page_config(page_title="Position Salary Predictor", page_icon="💼", layout="centered")


def main() -> None:
    st.title("Position Salary Predictor")
    st.caption("Polynomial Regression trained on Position_Salaries.csv to estimate compensation by seniority level.")

    df = load_salary_data()
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Polynomial Test R²", f"{metrics['polynomial_test']['r2']:.4f}")
        c2.metric("Linear Test R²", f"{metrics['linear_test']['r2']:.4f}")
        c3.metric("Test MAE", f"${metrics['polynomial_test']['mae']:,.0f}")

    selected_pos = st.selectbox(
        "Reference Position Title",
        options=["Custom Level", *df["Position"].tolist()],
    )
    default_level = 6.5
    if selected_pos != "Custom Level":
        default_level = float(df.loc[df["Position"] == selected_pos, "Level"].iloc[0])

    level = st.number_input("Position Level (1.0 - 12.0)", min_value=1.0, max_value=12.0, value=default_level, step=0.5)

    if st.button("Predict Salary", type="primary", use_container_width=True):
        predicted = predict_salary(level)
        st.success(f"Estimated Annual Salary for Level {level:.1f}: **${predicted:,.2f}**")

    with st.expander("View Reference Salary Dataset"):
        st.dataframe(df, use_container_width=True, hide_index=True)

    curve = ASSETS_DIR / "salary_curve.png"
    if curve.exists():
        st.image(str(curve), caption="Linear vs Polynomial Regression Fit", use_container_width=True)


if __name__ == "__main__":
    main()
