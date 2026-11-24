
import streamlit as st
import pandas as pd
import joblib

# Load saved files
model = joblib.load("road_accident_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")
feature_info = joblib.load("feature_info.pkl")
encoders = joblib.load("categorical_encoders.pkl")

st.set_page_config(
    page_title="Road Accident Severity Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Road Accident Severity Prediction")
st.write("Enter accident details to predict the severity.")

st.divider()

input_data = {}

with st.form("accident_form"):

    st.subheader("Enter Accident Details")

    col1, col2 = st.columns(2)

    for i, feature in enumerate(feature_columns):

        info = feature_info[feature]
        dtype = info["dtype"]

        with (col1 if i % 2 == 0 else col2):

            st.write("**" + feature.replace("_", " ").title() + "**")

            if feature in encoders:

                value = st.selectbox(
                    feature,
                    options=list(encoders[feature].classes_),
                    key=feature
                )

                input_data[feature] = encoders[feature].transform(
                    [str(value)]
                )[0]

            elif info["type"] == "select":

                options = info["options"]

                value = st.selectbox(
                    feature,
                    options=options,
                    key=feature
                )

                input_data[feature] = value

            else:

                if dtype.startswith("int"):
                    value = st.number_input(
                        feature,
                        min_value=int(info["min"]),
                        max_value=int(info["max"]),
                        value=int(info["default"]),
                        step=1,
                        key=feature
                    )
                    input_data[feature] = int(value)

                else:
                    value = st.number_input(
                        feature,
                        min_value=float(info["min"]),
                        max_value=float(info["max"]),
                        value=float(info["default"]),
                        key=feature
                    )
                    input_data[feature] = float(value)

    submit = st.form_submit_button(
        "🔍 Predict Accident Severity",
        use_container_width=True
    )

if submit:

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    prediction = int(model.predict(input_df)[0]) + 1

    probabilities = model.predict_proba(input_df)[0]

    severity_names = {
        1: "Fatal",
        2: "Serious",
        3: "Slight"
    }

    st.divider()
    st.subheader("Prediction Result")

    st.success(
        "Predicted Accident Severity: "
        + severity_names[prediction]
    )

    st.subheader("Prediction Probabilities")

    probability_data = pd.DataFrame({
        "Severity": ["Fatal", "Serious", "Slight"],
        "Probability": probabilities * 100
    })

    st.bar_chart(
        probability_data.set_index("Severity")
    )

    st.dataframe(
        probability_data,
        use_container_width=True,
        hide_index=True
    )
