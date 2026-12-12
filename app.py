import os
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import altair as alt


# --------------------------------
# PAGE CONFIGURATION & SHARE URL
# --------------------------------

st.set_page_config(
    page_title="StrokeRisk AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

SHARE_URL = "https://strokerisk-prediction-system-nd8j8vksdkeujtoje6movf.streamlit.app/"


# --------------------------------
# SESSION STATE
# --------------------------------

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "patient_data" not in st.session_state:
    st.session_state.patient_data = None

if "scroll_to_results" not in st.session_state:
    st.session_state.scroll_to_results = False

if "close_sidebar_requested" not in st.session_state:
    st.session_state.close_sidebar_requested = False


def request_sidebar_close():
    st.session_state.close_sidebar_requested = True


# --------------------------------
# LIGHT TEAL THEME & STYLES
# --------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

/* Hide top-right toolbar & menu while keeping sidebar toggle accessible */
[data-testid="stToolbarActions"],
[data-testid="stMainMenu"],
.stDeployButton {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

/* Main page background */
.stApp {
    background: linear-gradient(125deg, #F3FAF8, #E7F4F1, #F7FAF9, #EAF5F2) !important;
    background-size: 300% 300% !important;
    animation: tealBackground 22s ease infinite;
    color: #183B36 !important;
}

@keyframes tealBackground {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Typography */
.stApp, .stApp p, .stApp li, .stApp label,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricDelta"] {
    color: #183B36 !important;
}

.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp h5, .stApp h6 {
    color: #104B43 !important;
    font-weight: 700 !important;
}

.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] * {
    color: #49645E !important;
}

/* Sidebar */
[data-testid="stSidebar"],
[data-testid="stSidebarContent"] {
    background: linear-gradient(180deg, #FFFFFF 0%, #EAF5F2 100%) !important;
    border-right: 1px solid #C6DED7 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #173F38 !important;
    font-weight: 600 !important;
    border-radius: 9px;
    padding: 6px 10px;
    transition: background-color 0.2s ease, color 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #D7EEE8 !important;
    color: #075E54 !important;
}

/* Cards & Metrics */
.section-card,
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.92) !important;
    border: 1px solid #C9E0D9 !important;
    border-radius: 16px !important;
    box-shadow: 0 5px 18px rgba(20, 83, 70, 0.06);
    transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
}

.section-card:hover,
[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    border-color: #55A99A !important;
    box-shadow: 0 12px 26px rgba(20, 83, 70, 0.13);
}

[data-testid="stMetric"] {
    padding: 18px 20px;
}

[data-testid="stMetricValue"] {
    color: #087F73 !important;
    font-weight: 750 !important;
}

/* Desktop feature card uniform height */
.section-card {
    min-height: 205px;
    padding: 22px;
    margin-bottom: 16px;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
}

.section-card h3 {
    line-height: 1.25 !important;
    margin-top: 0 !important;
    margin-bottom: 10px !important;
}

.section-card p {
    line-height: 1.6 !important;
    margin-bottom: 0 !important;
    color: #49645E !important;
}

/* Inputs & Select boxes */
.stApp input,
.stApp textarea,
.stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="input"] > div {
    color: #173F38 !important;
    background-color: #FFFFFF !important;
    border-color: #C9E0D9 !important;
}

.stApp input::placeholder,
.stApp textarea::placeholder {
    color: #647C75 !important;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(110deg, #087F73, #0D9488) !important;
    color: #FFFFFF !important;
    border: 1px solid #087F73 !important;
    border-radius: 10px !important;
    min-height: 44px;
    font-weight: 700 !important;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}

.stButton button p,
.stButton button span,
.stFormSubmitButton button p,
.stFormSubmitButton button span {
    color: #FFFFFF !important;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: linear-gradient(110deg, #06665D, #087F73) !important;
    transform: translateY(-2px);
    box-shadow: 0 7px 18px rgba(8, 127, 115, 0.22);
}

/* Theme-matched progress bar */
div[data-testid="stProgress"] > div {
    background-color: #D3E9E3 !important;
    border-radius: 20px !important;
    height: 12px !important;
    overflow: hidden;
}

div[data-testid="stProgress"] div[role="progressbar"] > div {
    background: linear-gradient(90deg, #087F73, #22A699) !important;
    border-radius: 20px !important;
}

/* Spinner */
.stSpinner > div {
    border-top-color: #087F73 !important;
}

/* Alerts, DataFrames, Containers */
[data-testid="stAlert"] {
    background: #E5F3EF !important;
    border: 1px solid #B9DCD2 !important;
    border-radius: 12px !important;
    color: #183B36 !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #183B36 !important;
}

[data-testid="stDataFrame"],
[data-testid="stTable"],
[data-testid="stDataFrame"] > div,
[data-testid="stTable"] > div,
.stApp [data-testid="stVerticalBlockBorderWrapper"],
.stApp [data-testid="stExpander"],
.stApp [data-testid="stPopover"] {
    background-color: #FFFFFF !important;
    color: #183B36 !important;
    border-color: #C9E0D9 !important;
}

[data-testid="stDataFrame"] *,
[data-testid="stTable"] * {
    color: #183B36 !important;
}

hr {
    border-color: #C9DED8 !important;
}

/* Hide heading anchor links */
[data-testid="stHeaderActionElements"],
.stHeading [data-testid="stHeaderActionElements"],
h1 a, h2 a, h3 a, h4 a {
    display: none !important;
}

/* Share link box */
.share-box {
    background: #E5F3EF;
    border: 1px solid #B9DCD2;
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 13px;
    word-break: break-all;
    margin-top: 6px;
}

.share-box a {
    color: #087F73 !important;
    font-weight: 600;
    text-decoration: none;
}

.share-box a:hover {
    text-decoration: underline;
}

/* Mobile responsiveness */
@media (max-width: 768px) {
    .block-container {
        padding-top: 1rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
        padding-bottom: 2.5rem !important;
    }

    .section-card {
        min-height: auto !important;
        height: auto !important;
        padding: 16px !important;
        margin-bottom: 12px !important;
    }

    [data-testid="stMetric"] {
        padding: 14px 16px !important;
        margin-bottom: 10px !important;
    }

    h1 {
        font-size: 1.75rem !important;
    }

    h2 {
        font-size: 1.35rem !important;
    }

    h3 {
        font-size: 1.15rem !important;
    }
}

/* Reduced motion preference */
@media (prefers-reduced-motion: reduce) {
    .stApp, .section-card, [data-testid="stMetric"],
    .stButton button, .stFormSubmitButton button {
        animation: none !important;
        transition: none !important;
    }
}

/* ===== Visual refresh ===== */
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button,
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
}

.stApp {
    background: radial-gradient(900px 420px at 85% -5%, #D5EFE8 0%, transparent 70%), #F5FAF9 !important;
    animation: none;
}

.stApp h1 { font-weight: 800 !important; letter-spacing: -0.025em; }
.stApp h1::after {
    content: ""; display: block; width: 56px; height: 5px; margin-top: 10px;
    border-radius: 5px; background: linear-gradient(90deg, #087F73, #5EC4B6);
}
.stApp h2, .stApp h3 { letter-spacing: -0.015em; }
[data-testid="stSidebar"] h2::after { display: none; }

[data-testid="stSidebar"], [data-testid="stSidebarContent"] { background: #FFFFFF !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap: 4px; width: 100%; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    width: 100%; padding: 10px 12px; border: 1px solid transparent;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: #E3F3EF !important; border-color: #A9D6CB;
}

.section-card {
    border-top: 4px solid #0D9488 !important;
    padding: 26px 24px;
}

[data-testid="stMetric"] { border-left: 5px solid #0D9488 !important; }
[data-testid="stMetricValue"] { letter-spacing: -0.02em; }

[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #D3E7E1 !important;
    border-radius: 20px !important;
    padding: 28px !important;
    box-shadow: 0 14px 40px rgba(20, 83, 70, 0.08);
}

.stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="input"] {
    border-radius: 10px !important;
}
.stApp [data-baseweb="select"] > div:focus-within,
.stApp [data-baseweb="input"]:focus-within {
    box-shadow: 0 0 0 3px rgba(13, 148, 136, 0.22);
}
.stApp [data-testid="stNumberInput"] button {
    background: #E9F5F2 !important; color: #173F38 !important;
}
[data-baseweb="popover"] ul, [data-baseweb="popover"] li {
    background: #FFFFFF !important; color: #173F38 !important;
}
[data-baseweb="popover"] li:hover { background: #E3F3EF !important; }

.stFormSubmitButton button { min-height: 52px; font-size: 1.05rem; border-radius: 12px !important; }
.stApp button:focus-visible { outline: 3px solid #5EC4B6 !important; outline-offset: 2px; }

[data-testid="stImage"] img, [data-testid="stVegaLiteChart"] {
    background: #FFFFFF; border: 1px solid #D3E7E1; border-radius: 16px; padding: 12px;
    box-sizing: border-box;
}

@media (max-width: 768px) {
    [data-testid="stForm"] { padding: 16px !important; border-radius: 16px !important; }
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# LOAD MODEL AND SHAP EXPLAINER
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("model/stroke_risk_model.pkl")


@st.cache_resource
def load_explainer():
    background = np.load("shap_background.npy")
    classifier = load_model().named_steps["classifier"]
    return shap.LinearExplainer(classifier, background)


with st.spinner("Loading StrokeRisk AI model and explanation engine..."):
    model = load_model()
    explainer = load_explainer()


# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:
    st.markdown("""
    <h2 style="color:#087F73; margin-top:0.2rem; font-size:25px;">🧠 StrokeRisk AI</h2>
    <p style="font-size:13px;">
    Explainable Stroke Risk Prediction System
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Patient Assessment",
            "Model Performance",
            "About Project"
        ],
        key="page",
        on_change=request_sidebar_close
    )

    st.divider()

    st.markdown("### Share App")
    if SHARE_URL:
        st.markdown(
            f'<div class="share-box">'
            f'<a href="{SHARE_URL}" target="_blank" rel="noopener noreferrer">🔗 Open Shareable Link</a><br>'
            f'<span>{SHARE_URL}</span>'
            f'</div>',
            unsafe_allow_html=True
        )
        st.code(SHARE_URL, language=None)
    else:
        st.caption(
            "Set `APP_SHARE_URL` in your environment or `.streamlit/secrets.toml` "
            "to display a direct share link here."
        )

    st.divider()

    st.markdown("### Project Information")
    st.caption("Machine Learning Model")
    st.write("Logistic Regression")

    st.caption("Explanation Method")
    st.write("SHAP")

    st.caption("Application")
    st.write("Streamlit")

    st.divider()
    st.caption("Academic AI Project | 2026")


# Close sidebar after the user chooses a navigation item.
if st.session_state.close_sidebar_requested:
    components.html(
        """
        <script>
        setTimeout(() => {
            const doc = window.parent.document;
            const closeButton = doc.querySelector(
                '[data-testid="stSidebarCollapseButton"]'
            );
            if (closeButton) {
                closeButton.click();
            }
        }, 150);
        </script>
        """,
        height=0,
    )
    st.session_state.close_sidebar_requested = False


# --------------------------------
# DASHBOARD PAGE
# --------------------------------

if page == "Dashboard":
    st.title("Welcome to StrokeRisk AI")

    st.write(
        "An explainable machine-learning platform "
        "for educational stroke risk prediction."
    )

    st.info(
        "Start a new patient assessment to generate "
        "a prediction and explore its SHAP explanation."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            '<div class="section-card">'
            '<h3>🩺 Patient Assessment</h3>'
            '<p>Enter patient information and '
            'generate a model prediction.</p>'
            '</div>',
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            '<div class="section-card">'
            '<h3>🧠 Explainable AI</h3>'
            '<p>Understand which factors influence '
            'the model output.</p>'
            '</div>',
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            '<div class="section-card">'
            '<h3>📊 Model Insights</h3>'
            '<p>Explore prediction contributions '
            'and model behaviour.</p>'
            '</div>',
            unsafe_allow_html=True
        )

    st.subheader("How It Works")

    st.markdown("""
1. Enter the patient's information.
2. The trained Logistic Regression model processes the input.
3. The system calculates the predicted probability.
4. SHAP explains the factors contributing to the model output.
    """)

    st.warning(
        "Educational prototype only. It is not a medical "
        "diagnostic tool and must not guide treatment decisions."
    )


# --------------------------------
# PATIENT ASSESSMENT PAGE
# --------------------------------

elif page == "Patient Assessment":

    st.title("Patient Assessment")

    st.write(
        "Enter the information below to generate "
        "a machine-learning prediction."
    )

    st.info(
        "Use fictional information for academic testing. "
        "Do not enter identifiable or sensitive patient data."
    )

    with st.form("patient_form"):

        st.subheader("Personal Information")

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male", "Other"])
            age = st.number_input(
                "Age (years)", min_value=0.0, max_value=120.0, value=45.0
            )
            ever_married = st.selectbox("Ever Married", ["No", "Yes"])

        with col2:
            residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])
            work_type = st.selectbox(
                "Work Type",
                ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
            )

        st.divider()
        st.subheader("Medical Information")

        col3, col4 = st.columns(2)

        with col3:
            hypertension = st.selectbox(
                "Hypertension",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )
            heart_disease = st.selectbox(
                "Heart Disease",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )
            bmi = st.number_input(
                "BMI", min_value=0.0, max_value=100.0, value=25.0
            )

        with col4:
            avg_glucose_level = st.number_input(
                "Average Glucose Level",
                min_value=0.0,
                max_value=300.0,
                value=100.0
            )
            smoking_status = st.selectbox(
                "Smoking Status",
                ["formerly smoked", "never smoked", "smokes", "Unknown"]
            )

        st.divider()

        submitted = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True
        )

    # Only calculate and store a new prediction after form submission.
    if submitted:
        submitted_patient_data = pd.DataFrame([{
            "gender": gender,
            "age": age,
            "hypertension": hypertension,
            "heart_disease": heart_disease,
            "ever_married": ever_married,
            "work_type": work_type,
            "Residence_type": residence_type,
            "avg_glucose_level": avg_glucose_level,
            "bmi": bmi,
            "smoking_status": smoking_status
        }])

        with st.spinner("Analysing the entered information..."):
            new_probability = float(
                model.predict_proba(submitted_patient_data)[0][1]
            )

        # Keep the exact submitted inputs and prediction together.
        st.session_state.patient_data = submitted_patient_data.copy()
        st.session_state.prediction_result = new_probability
        st.session_state.scroll_to_results = True

    # Display the last submitted result, not the unsaved form values.
    if (
        st.session_state.prediction_result is not None
        and st.session_state.patient_data is not None
    ):
        probability = st.session_state.prediction_result
        patient_data_for_explanation = st.session_state.patient_data

        # Scroll to results only immediately after a new submission.
        if st.session_state.scroll_to_results:
            components.html(
                """
                <script>
                setTimeout(() => {
                    const doc = window.parent.document;
                    const target = doc.getElementById("prediction-results");
                    if (target) {
                        target.scrollIntoView({
                            behavior: "smooth",
                            block: "start"
                        });
                    }
                }, 250);
                </script>
                """,
                height=0,
            )
            st.session_state.scroll_to_results = False

        st.markdown(
            '<div id="prediction-results"></div>',
            unsafe_allow_html=True
        )

        st.divider()
        st.header("Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Estimated Model Probability",
                f"{probability * 100:.2f}%"
            )

        with result_col2:
            st.metric("Classification Threshold", "50%")

        st.progress(float(probability))

        if probability >= 0.5:
            st.warning("The model classified this input as higher risk.")
        else:
            st.success("The model classified this input as lower risk.")

        st.caption(
            "This is a model-generated probability, "
            "not a clinically validated individual risk score."
        )

        # --------------------------------
        # SHAP EXPLANATION
        # --------------------------------

        st.divider()
        st.header("Explainable AI Analysis")

        st.write(
            "The following chart shows how the patient's "
            "input factors contribute to the model output."
        )

        preprocessor = model.named_steps["preprocessor"]
        processed_patient = preprocessor.transform(
            patient_data_for_explanation
        )
        shap_values = explainer.shap_values(processed_patient)[0]
        feature_names = preprocessor.get_feature_names_out()

        categorical_features = [
            "gender",
            "ever_married",
            "work_type",
            "Residence_type",
            "smoking_status"
        ]

        groups = {}

        for name, value in zip(feature_names, shap_values):
            if name.startswith("num__"):
                group = name.replace("num__", "")
            else:
                feature = name.replace("cat__", "")
                group = None

                for col in categorical_features:
                    if feature.startswith(col + "_"):
                        group = col
                        break

                if group is None:
                    group = feature

            groups[group] = groups.get(group, 0) + value

        grouped_shap = pd.DataFrame({
            "Factor": list(groups.keys()),
            "SHAP Contribution": list(groups.values())
        })

        grouped_shap["Absolute Impact"] = (
            grouped_shap["SHAP Contribution"].abs()
        )
        grouped_shap = grouped_shap.sort_values(
            "Absolute Impact", ascending=True
        )

        # Horizontal SHAP chart
        fig, ax = plt.subplots(figsize=(10, 5))

        values = grouped_shap["SHAP Contribution"]
        labels = grouped_shap["Factor"]
        bar_colors = [
            "#0D9488" if value > 0 else "#E49A78"
            for value in values
        ]

        ax.barh(labels, values, color=bar_colors, height=0.62)
        ax.axvline(0, color="#64748B", linewidth=1)

        ax.set_title(
            "Factors Influencing Model Prediction",
            fontsize=14,
            pad=15,
            color="#183B36"
        )
        ax.set_xlabel("SHAP Contribution", color="#183B36")
        ax.set_ylabel("")
        ax.tick_params(colors="#183B36")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", alpha=0.18)

        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # --------------------------------
        # POSITIVE AND NEGATIVE FACTORS
        # --------------------------------

        st.subheader("Contribution Breakdown")

        positive_col, negative_col = st.columns(2)

        with positive_col:
            st.markdown("#### 🟢 Pushing Prediction Higher")

            higher = grouped_shap[
                grouped_shap["SHAP Contribution"] > 0
            ].sort_values("Absolute Impact", ascending=False)

            if not higher.empty:
                for _, row in higher.iterrows():
                    st.write(
                        f"**{row['Factor']}**  "
                        f"+{row['SHAP Contribution']:.4f}"
                    )
            else:
                st.write("No positive contributions.")

        with negative_col:
            st.markdown("#### 🟠 Pushing Prediction Lower")

            lower = grouped_shap[
                grouped_shap["SHAP Contribution"] < 0
            ].sort_values("Absolute Impact", ascending=False)

            if not lower.empty:
                for _, row in lower.iterrows():
                    st.write(
                        f"**{row['Factor']}**  "
                        f"{row['SHAP Contribution']:.4f}"
                    )
            else:
                st.write("No negative contributions.")

        st.caption(
            "SHAP values explain model behaviour, not medical "
            "causation. Positive and negative contributions "
            "are not direct risk percentages."
        )


# --------------------------------
# MODEL PERFORMANCE PAGE
# --------------------------------

elif page == "Model Performance":

    st.title("Model Performance")
    st.write(
        "Evaluation results of the Logistic Regression model "
        "on the validation dataset."
    )

    st.info("Validation results | Classification threshold: 0.50")
    st.subheader("Performance Metrics")

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", "74.33%")
    col2.metric("Precision", "13.98%")
    col3.metric("Recall", "82.50%")

    col4, col5 = st.columns(2)
    col4.metric("F2 Score", "41.67%")
    col5.metric("PR-AUC", "0.1897")

    st.divider()
    st.subheader("Confusion Matrix")

    confusion_matrix = pd.DataFrame(
        [[575, 203], [7, 33]],
        index=["Actual No Stroke", "Actual Stroke"],
        columns=["Predicted No Stroke", "Predicted Stroke"]
    )

    st.dataframe(confusion_matrix, use_container_width=True)

    st.write("**Understanding the results:**")
    st.write("- True Negatives: 575")
    st.write("- False Positives: 203")
    st.write("- False Negatives: 7")
    st.write("- True Positives: 33")

    st.divider()
    st.subheader("Model Comparison")

    comparison = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest",
            "Majority Baseline"
        ],
        "PR-AUC": [0.1897, 0.1383, 0.0489]
    })

    chart = (
        alt.Chart(comparison)
        .mark_bar(
            cornerRadiusTopLeft=6,
            cornerRadiusTopRight=6,
            color="#087F73"
        )
        .encode(
            x=alt.X(
                "Model:N",
                sort=None,
                axis=alt.Axis(
                    labelColor="#183B36",
                    titleColor="#183B36"
                )
            ),
            y=alt.Y(
                "PR-AUC:Q",
                axis=alt.Axis(
                    labelColor="#49645E",
                    titleColor="#183B36",
                    gridColor="#DCEBE6"
                )
            ),
            tooltip=["Model", alt.Tooltip("PR-AUC:Q", format=".4f")]
        )
        .properties(height=320)
        .configure(background="transparent")
        .configure_view(strokeWidth=0, fill="transparent")
    )

    st.altair_chart(chart, use_container_width=True)

    st.divider()
    st.subheader("Performance Interpretation")

    st.write(
        "- The model identified 33 out of 40 actual stroke cases "
        "in the validation dataset."
    )
    st.write(
        "- Recall of 82.50% indicates that most actual positive cases "
        "were identified."
    )
    st.write(
        "- Precision of 13.98% indicates that many positive predictions "
        "were false alarms."
    )

    st.warning(
        "This is an educational research prototype, not a medical "
        "diagnostic tool. It must not be used for real clinical decisions."
    )


# --------------------------------
# ABOUT PROJECT PAGE
# --------------------------------

elif page == "About Project":

    st.title("About StrokeRisk AI")

    st.write(
        "StrokeRisk AI is an academic project that uses "
        "machine learning and explainable AI to explore "
        "stroke prediction."
    )

    st.subheader("Technology Stack")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "Pandas",
            "NumPy",
            "Scikit-learn",
            "SHAP",
            "Streamlit"
        ],
        "Purpose": [
            "Programming language",
            "Data processing",
            "Numerical operations",
            "Machine learning",
            "Model explanations",
            "Web application"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Machine Learning Model")
    st.write("Logistic Regression")

    st.subheader("Explainability Method")
    st.write("SHAP (SHapley Additive exPlanations)")

    st.warning(
        "This application is an educational prototype. "
        "It has not been clinically validated and must not "
        "be used to diagnose stroke or make medical decisions."
    )

    st.divider()
    st.subheader("Project Limitations")

    st.write(
        "- The dataset contains an imbalanced number of stroke and non-stroke cases."
    )
    st.write("- The model may produce false positive predictions.")
    st.write(
        "- The dataset may not represent every population or patient group."
    )
    st.write(
        "- Model predictions are based on patterns in historical data."
    )
    st.write(
        "- SHAP explains model behaviour, but does not establish medical causes."
    )

    st.warning(
        "This system is developed for educational and research purposes only. "
        "It is not a substitute for professional medical advice, diagnosis, "
        "or treatment."
    )

    if SHARE_URL:
        st.divider()
        st.subheader("Share StrokeRisk AI")
        st.write(f"Share this app with others: [{SHARE_URL}]({SHARE_URL})")
