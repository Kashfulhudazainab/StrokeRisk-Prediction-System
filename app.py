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
