import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="🎓",
    layout="wide"
)

# ---------------- LOAD FILES ----------------
model = joblib.load("student_performance_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")

# ---------------- HEADER ----------------
st.markdown(
    """
    <h1 style='text-align:center;'>🎓 Student Performance Dashboard</h1>
    <p style='text-align:center;color:gray;'>
    ML-based academic performance prediction with visual insights
    </p>
    <hr>
    """,
    unsafe_allow_html=True
)
st.markdown(
    """
    <div style="
        padding:10px;
        border-radius:8px;
        background-color:#e8f5e9;
        border-left:6px solid #2e7d32;
        font-weight:bold;
        margin-bottom:15px;
    ">
        🎯 Model Accuracy: R² = 0.81 (High Predictive Performance)
    </div>
    """,
    unsafe_allow_html=True
)


# ---------------- INPUT SECTION (TOP) ----------------
st.subheader("📥 Student Inputs")

studytime = st.slider(
    "📚 Study Time (1–4)",
    1, 4, 2,
    help="""
    1 = Very low study time (less than 2 hours/day)  
    2 = Low study time  
    3 = Moderate study time  
    4 = High study time (regular and focused study)
    """
)

failures = st.slider(
    "❌ Past Failures",
    0, 3, 0,
    help="""
    Number of subjects the student failed previously.  
    Higher failures usually reduce final performance.
    """
)

absences = st.slider(
    "🏫 Absences",
    0, 100, 5,
    help="""
    Total number of school absences.  
    More absences generally indicate lower engagement.
    """
)

G1 = st.slider(
    "📝 First Period Grade (G1)",
    0, 20, 10,
    help="""
    Grade obtained in the **first evaluation period**.  
    Scale ranges from **0 to 20**.  
    """
)

G2 = st.slider(
    "📝 Second Period Grade (G2)",
    0, 20, 10,
    help="""
    Grade obtained in the **second evaluation period**.  
    Scale ranges from **0 to 20**.  
    """
)

predict_btn = st.button("🔍 Analyze Performance")

st.markdown("---")

# ---------------- RESULT SECTION (BOTTOM) ----------------
st.subheader("📊 Analysis Result")

if predict_btn:
    # Create baseline (average student)
    avg_input = pd.DataFrame([scaler.mean_], columns=feature_names)
    student_input = avg_input.copy()

    # Replace user-controlled values
    if "studytime" in student_input.columns:
        student_input["studytime"] = studytime
    if "failures" in student_input.columns:
        student_input["failures"] = failures
    if "absences" in student_input.columns:
        student_input["absences"] = absences
    if "G1" in student_input.columns:
        student_input["G1"] = G1
    if "G2" in student_input.columns:
        student_input["G2"] = G2

    # Scale inputs
    avg_scaled = scaler.transform(avg_input)
    student_scaled = scaler.transform(student_input)

    # Predictions
    avg_pred = model.predict(avg_scaled)[0]
    student_pred = model.predict(student_scaled)[0]

    # ---------------- GRADE CATEGORY ----------------
    if student_pred < 10:
        label = "Fail ❌"
    elif 10 <= student_pred < 14:
        label = "Average ⚠️"
    elif 14 <= student_pred < 17:
        label = "Good 👍"
    else:
        label = "Excellent 🌟"

    st.metric(
        "Predicted Final Grade (G3)",
        f"{student_pred:.2f}",
        f"{student_pred - avg_pred:.2f} vs Average"
    )

    st.write(f"**Performance Category:** {label}")
    st.caption(
    " 📌 Predictions are generated using a trained Random Forest machine learning model "
    "based on historical student performance data."
)




    # ---------------- GRAPH ----------------
    fig, ax = plt.subplots(figsize=(4, 2.5))
    bars = ax.bar(
        ["Average Student", "This Student"],
        [avg_pred, student_pred],
        color=["#4F81BD", "#2ECC71"]
    )

    ax.set_ylabel("Final Grade (G3)")
    ax.set_title("Performance Comparison")

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.3,
            f"{height:.1f}",
            ha="center",
            fontsize=10
        )

    st.pyplot(fig, use_container_width=False)

    st.info(
        "📌 The graph compares this student's predicted performance "
        "with an average student derived from the training data."
    )

    # ---------------- FEATURE IMPORTANCE ----------------
    st.markdown("---")
    st.subheader("📊 Feature Importance (Model Explanation)")
    st.caption(
    "This chart shows how much each feature contributes to the model’s predictions. "
    "Features with higher importance scores have a stronger influence on the final grade. "
    "The values are learned during model training and remain constant unless the model is retrained."
)

    importances = model.feature_importances_

    feature_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False).head(10)

    fig_imp, ax_imp = plt.subplots(figsize=(6, 4))
    ax_imp.barh(feature_df["Feature"], feature_df["Importance"], color="#6A5ACD")
    ax_imp.invert_yaxis()
    ax_imp.set_xlabel("Importance Score")
    ax_imp.set_title("Top 10 Most Important Features")

    st.pyplot(fig_imp)

