import streamlit as st
import pandas as pd
import numpy as np
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

def show():
    """Renders the Explainable AI (XAI) module content."""
    st.title("🧠 Module: Explainable AI (XAI)")

    st.markdown("""
    ### 🎯 Understanding *Why* AI Makes a Decision
    Welcome to the world of Explainable AI (XAI)! While standard AI models can make powerful predictions, XAI helps us understand the *reasoning* behind those predictions.
    """)

    tabs = st.tabs([
        "🌟 XAI Explained Simply",
        "📚 Key Concepts & Definitions",
        "🎮 Interactive Demo",
        "✅ Benefits & ⚠️ Limitations"
    ])

    # --- TAB 1: Simple Explanation ---
    with tabs[0]:
        st.header("🌟 What is XAI? (The Simple Version)")

        st.markdown("""
        ### Imagine a "Magic" Doctor...

        1. 👨‍⚕️ You go to a doctor who is famous for being right 99% of the time.
        2. 🩺 The doctor examines you and just says, "You need surgery."
        3. 🤔 You ask, "Why? What did you find?"
        4.  magic_doctor The doctor replies, "It's my magic process. I can't explain it, but I'm always right."

        **Would you trust this doctor? Probably not!** You'd want to know the *reasons* for their decision.

        **XAI is like a doctor who explains their thinking.** Instead of just giving an answer, an XAI system shows you *which factors* were most important in reaching a conclusion.
        """)

        st.success("""
        **In short: XAI makes 'black box' AI models more transparent.** It helps us move from just trusting a model's prediction to actually understanding it.
        """)

    # --- TAB 2: Key Concepts & Definitions ---
    with tabs[1]:
        st.header("📚 Key XAI Concepts")

        st.markdown("Here are two of the most popular techniques in XAI:")

        st.subheader("1. LIME (Local Interpretable Model-agnostic Explanations)")
        st.info("""
        - **What it is:** A technique that explains *individual predictions* of any classifier or regressor.
        - **Analogy:** Imagine trying to understand a very complex, curvy line. LIME doesn't try to understand the *entire* line at once. Instead, it looks at a tiny, specific point on that line and approximates it with a simple, straight line. This "local" approximation is easier to understand.
        - **Use Case:** "Why was this *specific* loan application denied?" LIME can show which features (like income, credit score) most influenced that single decision.
        """)

        st.subheader("2. SHAP (SHapley Additive exPlanations)")
        st.info("""
        - **What it is:** A game theory approach to explain the output of any machine learning model.
        - **Analogy:** Think of a sports team that won a game. SHAP helps you fairly distribute the "credit" for the win among all the players. Some players contributed more, some less. SHAP calculates each feature's contribution to a prediction.
        - **Use Case:** "Which features are *generally* the most important for predicting customer churn across all my customers?" SHAP provides a global view of feature importance.
        """)

    # --- TAB 3: Interactive Demo ---
    with tabs[2]:
        st.header("🎮 Interactive XAI Demo")

        st.markdown("""
        Let's train a simple model to predict whether a patient has a certain condition based on fictional medical data. Then, we'll use XAI to understand its predictions.
        """)

        # Generate synthetic data
        X, y = make_classification(n_samples=100, n_features=5, n_informative=3, n_redundant=0, random_state=42)
        feature_names = ['Age', 'Blood Pressure', 'Cholesterol', 'Heart Rate', 'BMI']
        X = pd.DataFrame(X, columns=feature_names)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train a simple model
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)

        st.sidebar.header("Patient Data")

        # Sliders for user input
        age = st.sidebar.slider("Age", 20, 80, 55)
        bp = st.sidebar.slider("Blood Pressure", 80, 180, 120)
        chol = st.sidebar.slider("Cholesterol", 150, 250, 200)
        hr = st.sidebar.slider("Heart Rate", 60, 120, 75)
        bmi = st.sidebar.slider("BMI", 18, 40, 25)

        # Create a sample from user input
        user_sample = pd.DataFrame([[age, bp, chol, hr, bmi]], columns=feature_names)

        prediction = model.predict(user_sample)[0]
        prediction_proba = model.predict_proba(user_sample)[0]

        st.write("### Model Prediction for this Patient:")
        if prediction == 1:
            st.error(f"Prediction: High Risk (Probability: {prediction_proba[1]:.2f})")
        else:
            st.success(f"Prediction: Low Risk (Probability: {prediction_proba[0]:.2f})")

        st.markdown("---")
        st.write("### XAI Explanation:")

        # LIME Explanation
        explainer_lime = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train.values,
            feature_names=feature_names,
            class_names=['Low Risk', 'High Risk'],
            mode='classification'
        )
        explanation_lime = explainer_lime.explain_instance(user_sample.iloc[0].values, model.predict_proba, num_features=5)

        st.subheader("LIME: Why this prediction?")
        st.write("LIME shows which features pushed the prediction towards 'High Risk' (orange) or 'Low Risk' (blue) for this specific patient.")

        fig_lime = explanation_lime.as_pyplot_figure()
        st.pyplot(fig_lime, use_container_width=True)

        # SHAP Explanation
        explainer_shap = shap.TreeExplainer(model)
        shap_values = explainer_shap.shap_values(user_sample)

        st.subheader("SHAP: Feature Contribution")
        st.write("SHAP values show the impact of each feature on the final prediction. Features pushing the prediction higher are in red, lower in blue.")

        fig_shap, ax_shap = plt.subplots()
        shap.force_plot(explainer_shap.expected_value[1], shap_values[1], user_sample, matplotlib=True, show=False)
        st.pyplot(fig_shap, bbox_inches='tight', use_container_width=True)
        plt.close(fig_shap) # Close the plot to avoid rendering issues


    # --- TAB 4: Benefits & Limitations ---
    with tabs[3]:
        st.header("✅ Benefits of XAI")
        st.markdown("""
        - **Trust & Transparency:** Builds confidence in AI systems, especially in high-stakes fields like medicine and finance.
        - **Debugging & Auditing:** Helps developers understand why a model is making mistakes and how to fix them.
        - **Fairness & Bias Detection:** Can reveal if a model is relying on sensitive attributes like race or gender.
        - **Regulatory Compliance:** Meets legal requirements (like GDPR's "right to explanation") for automated decision-making.
        """)

        st.header("⚠️ Limitations of XAI")
        st.markdown("""
        - **Fidelity vs. Interpretability:** Sometimes, the explanation is a simplified approximation of the complex model, not the whole truth.
        - **Complexity:** Explanations for very complex models can still be hard for non-experts to understand.
        - **"Just-so" Stories:** XAI can sometimes provide a plausible but incorrect explanation for a model's behavior. It's a tool, not a perfect ground truth.
        - **Performance Cost:** Calculating explanations can be computationally expensive.
        """)

if __name__ == "__main__":
    show()
