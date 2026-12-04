import os
import streamlit as st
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

# Set APP_SHARE_URL in environment variables or Streamlit secrets once deployed
SHARE_URL = (
    os.getenv("APP_SHARE_URL")
    or (st.secrets["APP_SHARE_URL"] if "APP_SHARE_URL" in st.secrets else "")
    or ""
)

# Default to Dark Mode as requested
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

dark_mode = st.session_state.dark_mode


# --------------------------------
# THEME PALETTE & STYLES
# --------------------------------

if dark_mode:
    bg_gradient = "linear-gradient(135deg, #071312 0%, #0C1F1D 50%, #081514 100%)"
    sidebar_bg = "linear-gradient(180deg, #0B1B19 0%, #071211 100%)"
    surface_bg = "rgba(15, 36, 33, 0.86)"
    surface_solid = "#0F2421"
    input_bg = "#122B28"
    border_color = "#1E4640"
    hover_border = "#2DD4BF"
    text_primary = "#E6F4F1"
    text_secondary = "#9EC4BC"
    heading_color = "#5EEAD4"
    accent_main = "#0D9488"
    accent_bright = "#14B8A6"
    progress_track = "#163531"
    alert_bg = "rgba(13, 148, 136, 0.16)"
    alert_border = "#1F5E56"
    shadow_card = "0 8px 24px rgba(0, 0, 0, 0.35)"
    mpl_fig_bg = "#0F2421"
    mpl_ax_bg = "#0F2421"
    mpl_text = "#E6F4F1"
    mpl_grid = "#234E48"
    pos_bar_color = "#2DD4BF"
    neg_bar_color = "#F59E0B"
else:
    bg_gradient = "linear-gradient(125deg, #F3FAF8, #E7F4F1, #F7FAF9, #EAF5F2)"
    sidebar_bg = "linear-gradient(180deg, #FFFFFF 0%, #EAF5F2 100%)"
    surface_bg = "rgba(255, 255, 255, 0.92)"
    surface_solid = "#FFFFFF"
    input_bg = "#FFFFFF"
    border_color = "#C9E0D9"
    hover_border = "#55A99A"
    text_primary = "#183B36"
    text_secondary = "#49645E"
    heading_color = "#104B43"
    accent_main = "#087F73"
    accent_bright = "#0D9488"
    progress_track = "#D3E9E3"
    alert_bg = "#E5F3EF"
    alert_border = "#B9DCD2"
    shadow_card = "0 5px 18px rgba(20, 83, 70, 0.06)"
    mpl_fig_bg = "#FFFFFF"
    mpl_ax_bg = "#FFFFFF"
    mpl_text = "#183B36"
    mpl_grid = "#CBD5E1"
    pos_bar_color = "#0D9488"
    neg_bar_color = "#E49A78"

st.markdown(f"""
<style>

/* Hide top-right toolbar & menu while keeping sidebar toggle accessible */
[data-testid="stToolbarActions"],
[data-testid="stMainMenu"],
.stDeployButton {{
    display: none !important;
}}

header[data-testid="stHeader"] {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}}

/* Main page background */
.stApp {{
    background: {bg_gradient} !important;
    background-size: 250% 250% !important;
    animation: tealBackground 24s ease infinite;
    color: {text_primary} !important;
}}

@keyframes tealBackground {{
    0% {{ background-position: 0% 50%; }}
    50% {{ background-position: 100% 50%; }}
    100% {{ background-position: 0% 50%; }}
}}

.block-container {{
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}}

/* Typography */
.stApp, .stApp p, .stApp li, .stApp label,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricDelta"] {{
    color: {text_primary} !important;
}}

.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp h5, .stApp h6 {{
    color: {heading_color} !important;
    font-weight: 700 !important;
}}

.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] * {{
    color: {text_secondary} !important;
}}

/* Sidebar */
[data-testid="stSidebar"],
[data-testid="stSidebarContent"] {{
    background: {sidebar_bg} !important;
    border-right: 1px solid {border_color} !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label {{
    color: {text_primary} !important;
    font-weight: 600 !important;
    border-radius: 9px;
    padding: 6px 10px;
    transition: background-color 0.2s ease, color 0.2s ease;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
    background: {alert_bg} !important;
    color: {heading_color} !important;
}}

/* Cards & Metrics */
.section-card,
[data-testid="stMetric"] {{
    background: {surface_bg} !important;
    border: 1px solid {border_color} !important;
    border-radius: 16px !important;
    box-shadow: {shadow_card};
    transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
}}

.section-card:hover,
[data-testid="stMetric"]:hover {{
    transform: translateY(-3px);
    border-color: {hover_border} !important;
}}

[data-testid="stMetric"] {{
    padding: 18px 20px;
}}

[data-testid="stMetricValue"] {{
    color: {heading_color} !important;
    font-weight: 750 !important;
}}

/* Desktop feature card uniform height */
.section-card {{
    min-height: 205px;
    padding: 22px;
    margin-bottom: 16px;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
}}

.section-card h3 {{
    line-height: 1.25 !important;
    margin-top: 0 !important;
    margin-bottom: 10px !important;
}}

.section-card p {{
    line-height: 1.6 !important;
    margin-bottom: 0 !important;
    color: {text_secondary} !important;
}}

/* Inputs & Select boxes */
.stApp input,
.stApp textarea,
.stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="input"] > div {{
    color: {text_primary} !important;
    background-color: {input_bg} !important;
    border-color: {border_color} !important;
}}

.stApp input::placeholder,
.stApp textarea::placeholder {{
    color: {text_secondary} !important;
}}

/* Buttons */
.stButton button,
.stFormSubmitButton button {{
    background: linear-gradient(110deg, {accent_main}, {accent_bright}) !important;
    color: #FFFFFF !important;
    border: 1px solid {accent_main} !important;
    border-radius: 10px !important;
    min-height: 44px;
    font-weight: 700 !important;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}}

.stButton button p,
.stButton button span,
.stFormSubmitButton button p,
.stFormSubmitButton button span {{
    color: #FFFFFF !important;
}}

.stButton button:hover,
.stFormSubmitButton button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 7px 18px rgba(13, 148, 136, 0.28);
}}

/* Theme-matched progress bar */
div[data-testid="stProgress"] > div {{
    background-color: {progress_track} !important;
    border-radius: 20px !important;
    height: 12px !important;
    overflow: hidden;
}}

div[data-testid="stProgress"] div[role="progressbar"] > div {{
    background: linear-gradient(90deg, {accent_main}, {accent_bright}) !important;
    border-radius: 20px !important;
}}

/* Spinner */
.stSpinner > div {{
    border-top-color: {accent_bright} !important;
}}

/* Alerts, DataFrames, Containers */
[data-testid="stAlert"] {{
    background: {alert_bg} !important;
    border: 1px solid {alert_border} !important;
    border-radius: 12px !important;
    color: {text_primary} !important;
}}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {{
    color: {text_primary} !important;
}}

[data-testid="stDataFrame"],
[data-testid="stTable"],
[data-testid="stDataFrame"] > div,
[data-testid="stTable"] > div,
.stApp [data-testid="stVerticalBlockBorderWrapper"],
.stApp [data-testid="stExpander"],
.stApp [data-testid="stPopover"] {{
    background-color: {surface_solid} !important;
    color: {text_primary} !important;
    border-color: {border_color} !important;
}}

[data-testid="stDataFrame"] *,
[data-testid="stTable"] * {{
    color: {text_primary} !important;
}}

hr {{
    border-color: {border_color} !important;
}}

/* Hide heading anchor links */
[data-testid="stHeaderActionElements"],
.stHeading [data-testid="stHeaderActionElements"],
h1 a, h2 a, h3 a, h4 a {{
    display: none !important;
}}

/* Share link pill */
.share-box {{
    background: {alert_bg};
    border: 1px solid {alert_border};
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 13px;
    word-break: break-all;
    margin-top: 6px;
}}

.share-box a {{
    color: {heading_color} !important;
    font-weight: 600;
    text-decoration: none;
}}

.share-box a:hover {{
    text-decoration: underline;
}}

/* Mobile responsiveness */
@media (max-width: 768px) {{
    .block-container {{
        padding-top: 1rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
        padding-bottom: 2.5rem !important;
    }}

    .section-card {{
        min-height: auto !important;
        height: auto !important;
        padding: 16px !important;
        margin-bottom: 12px !important;
    }}

    [data-testid="stMetric"] {{
        padding: 14px 16px !important;
        margin-bottom: 10px !important;
    }}

    h1 {{
        font-size: 1.75rem !important;
    }}

    h2 {{
        font-size: 1.35rem !important;
    }}

    h3 {{
        font-size: 1.15rem !important;
    }}
}}

/* Reduced motion preference */
@media (prefers-reduced-motion: reduce) {{
    .stApp, .section-card, [data-testid="stMetric"],
    .stButton button, .stFormSubmitButton button {{
        animation: none !important;
        transition: none !important;
    }}
}}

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

    st.markdown(f"""
    <h2 style="color:{heading_color}; margin-top:0.2rem; font-size:25px;">🧠 StrokeRisk AI</h2>
    <p style="font-size:13px;">
    Explainable Stroke Risk Prediction System
    </p>
    """, unsafe_allow_html=True)

    # Theme toggle
    toggled_dark = st.toggle(
        "Dark Mode",
        value=st.session_state.dark_mode,
        help="Switch between Dark and Light teal themes"
    )
    if toggled_dark != st.session_state.dark_mode:
        st.session_state.dark_mode = toggled_dark
        st.rerun()

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Patient Assessment",
            "Model Performance",
            "About Project"
        ]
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
            age = st.number_input("Age (years)", min_value=0.0, max_value=120.0, value=45.0)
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
            bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0)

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

    # --------------------------------
    # GENERATE PREDICTION
    # --------------------------------

    if submitted:

        patient_data = pd.DataFrame([{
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
            probability = model.predict_proba(patient_data)[0][1]

        st.divider()

        st.header("Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric("Estimated Model Probability", f"{probability * 100:.2f}%")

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
        processed_patient = preprocessor.transform(patient_data)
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
                for col in categorical_features:
                    if feature.startswith(col + "_"):
                        group = col
                        break
            groups[group] = groups.get(group, 0) + value

        grouped_shap = pd.DataFrame({
            "Factor": list(groups.keys()),
            "SHAP Contribution": list(groups.values())
        })
        grouped_shap["Absolute Impact"] = grouped_shap["SHAP Contribution"].abs()
        grouped_shap = grouped_shap.sort_values("Absolute Impact", ascending=True)

        # Theme-aware Matplotlib SHAP chart
        fig, ax = plt.subplots(figsize=(10, 5))

        values = grouped_shap["SHAP Contribution"]
        labels = grouped_shap["Factor"]
        bar_colors = [pos_bar_color if value > 0 else neg_bar_color for value in values]

        ax.barh(labels, values, color=bar_colors, height=0.62)
        ax.axvline(0, color=mpl_text, linewidth=1, alpha=0.6)

        ax.set_title("Factors Influencing Model Prediction", fontsize=14, pad=15, color=mpl_text)
        ax.set_xlabel("SHAP Contribution", color=mpl_text)
        ax.set_ylabel("")
        ax.tick_params(colors=mpl_text)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(mpl_grid)

        ax.grid(axis="x", alpha=0.25, color=mpl_grid)

        fig.patch.set_facecolor(mpl_fig_bg)
        ax.set_facecolor(mpl_ax_bg)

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
                    st.write(f"**{row['Factor']}**  +{row['SHAP Contribution']:.4f}")
            else:
                st.write("No positive contributions.")

        with negative_col:
            st.markdown("#### 🟠 Pushing Prediction Lower")
            lower = grouped_shap[
                grouped_shap["SHAP Contribution"] < 0
            ].sort_values("Absolute Impact", ascending=False)

            if not lower.empty:
                for _, row in lower.iterrows():
                    st.write(f"**{row['Factor']}**  {row['SHAP Contribution']:.4f}")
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
        "Model": ["Logistic Regression", "Random Forest", "Majority Baseline"],
        "PR-AUC": [0.1897, 0.1383, 0.0489]
    })

    # Theme-matched Altair chart (avoids white background box in dark mode)
    chart = (
        alt.Chart(comparison)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color=accent_bright)
        .encode(
            x=alt.X("Model:N", sort=None, axis=alt.Axis(labelColor=text_primary, titleColor=text_primary)),
            y=alt.Y("PR-AUC:Q", axis=alt.Axis(labelColor=text_secondary, titleColor=text_primary, gridColor=mpl_grid)),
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

    st.write("- The dataset contains an imbalanced number of stroke and non-stroke cases.")
    st.write("- The model may produce false positive predictions.")
    st.write("- The dataset may not represent every population or patient group.")
    st.write("- Model predictions are based on patterns in historical data.")
    st.write("- SHAP explains model behaviour, but does not establish medical causes.")

    st.warning(
        "This system is developed for educational and research purposes only. "
        "It is not a substitute for professional medical advice, diagnosis, "
        "or treatment."
    )

    if SHARE_URL:
        st.divider()
        st.subheader("Share StrokeRisk AI")
        st.write(f"Share this app with others: [{SHARE_URL}]({SHARE_URL})")
