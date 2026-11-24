
import streamlit as st
import pandas as pd
import joblib
import os
import json

from auth import (
    create_database,
    register_user,
    login_user,
    save_prediction,
    get_user_predictions
)

from analytics import show_analytics
from accident_map import show_historical_map


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Road Accident Severity Prediction",
    page_icon="🚗",
    layout="wide"
)


# =====================================================
# 2. DATABASE INITIALIZATION
# =====================================================

create_database()


# =====================================================
# 3. SESSION STATE
# =====================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "username" not in st.session_state:
    st.session_state.username = None


# =====================================================
# 4. LOGIN AND REGISTRATION
# =====================================================

if not st.session_state.logged_in:

    st.title("🚗 Road Accident Severity Prediction")
    st.write("Welcome! Login or create your account.")

    st.divider()

    login_tab, register_tab = st.tabs(
        ["🔐 Login", "📝 Register"]
    )

    # ---------------- LOGIN ----------------

    with login_tab:

        st.subheader("Login to Your Account")

        with st.form("login_form"):

            username = st.text_input("Username")

            password = st.text_input(
                "Password",
                type="password"
            )

            login_button = st.form_submit_button(
                "Login",
                use_container_width=True
            )

            if login_button:

                if not username.strip() or not password:
                    st.error("Please enter username and password.")

                else:

                    user = login_user(username, password)

                    if user:

                        st.session_state.logged_in = True
                        st.session_state.user_id = user[0]
                        st.session_state.username = user[1]

                        st.success("Login successful!")
                        st.rerun()

                    else:
                        st.error("Invalid username or password.")

    # ---------------- REGISTER ----------------

    with register_tab:

        st.subheader("Create Your Account")

        with st.form("register_form"):

            new_username = st.text_input("Choose Username")

            email = st.text_input("Email Address")

            new_password = st.text_input(
                "Create Password",
                type="password"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password"
            )

            register_button = st.form_submit_button(
                "Register",
                use_container_width=True
            )

            if register_button:

                if (
                    not new_username.strip()
                    or not email.strip()
                    or not new_password
                ):
                    st.error("Please fill in all fields.")

                elif len(new_username.strip()) > 50:
                    st.error("Username must be 50 characters or fewer.")

                elif (
                    "@" not in email
                    or "." not in email.split("@")[-1]
                ):
                    st.error("Please enter a valid email address.")

                elif new_password != confirm_password:
                    st.error("Passwords do not match.")

                elif len(new_password) < 8:
                    st.error("Password must contain at least 8 characters.")

                else:

                    success, message = register_user(
                        new_username,
                        email,
                        new_password
                    )

                    if success:
                        st.success(message + " Please login.")
                    else:
                        st.error(message)

    st.stop()


# =====================================================
# 5. LOAD TRAINED MODEL AND FILES
# =====================================================

PROJECT_PATH = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_model_files():

    model = joblib.load(
        os.path.join(
            PROJECT_PATH,
            "road_accident_model_balanced.pkl"
        )
    )

    feature_columns = joblib.load(
        os.path.join(
            PROJECT_PATH,
            "feature_columns.pkl"
        )
    )

    feature_info = joblib.load(
        os.path.join(
            PROJECT_PATH,
            "feature_info.pkl"
        )
    )

    encoders = joblib.load(
        os.path.join(
            PROJECT_PATH,
            "categorical_encoders.pkl"
        )
    )

    return model, feature_columns, feature_info, encoders


try:

    (
        model,
        feature_columns,
        feature_info,
        encoders
    ) = load_model_files()

except Exception as e:

    st.error("Unable to load model files.")
    st.exception(e)
    st.stop()


# =====================================================
# 6. HUMAN-READABLE CATEGORY MAPPINGS
# =====================================================

weather_mapping = {
    "Fine - No high winds": 1,
    "Rain - No high winds": 2,
    "Snow - No high winds": 3,
    "Fine - High winds": 4,
    "Rain - High winds": 5,
    "Snow - High winds": 6,
    "Fog or mist": 7,
    "Other weather": 8,
    "Unknown": 9
}

road_surface_mapping = {
    "Missing / Not recorded": -1,
    "Dry": 1,
    "Wet or damp": 2,
    "Snow": 3,
    "Frost or ice": 4,
    "Flooded": 5,
    "Unknown": 9
}

light_mapping = {
    "Missing / Not recorded": -1,
    "Daylight": 1,
    "Dark - Street lights on": 4,
    "Dark - Street lights off": 5,
    "Dark - No street lighting": 6,
    "Dark - Lighting unknown": 7
}

area_mapping = {
    "Urban": 1,
    "Rural": 2,
    "Unallocated": 3
}

day_mapping = {
    "Sunday": 1,
    "Monday": 2,
    "Tuesday": 3,
    "Wednesday": 4,
    "Thursday": 5,
    "Friday": 6,
    "Saturday": 7
}

police_mapping = {
    "Yes - Police attended": 1,
    "No - Police did not attend": 2,
    "No - Self-reported accident": 3
}

display_mappings = {
    "weather_conditions": weather_mapping,
    "road_surface_conditions": road_surface_mapping,
    "light_conditions": light_mapping,
    "urban_or_rural_area": area_mapping,
    "day_of_week": day_mapping,
    "did_police_officer_attend_scene_of_accident": police_mapping
}


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🚗 Navigation")

st.sidebar.success(
    "Logged in as: " + st.session_state.username
)

page = st.sidebar.radio(
    "Select Page",
    [
        "Predict Accident",
        "My Prediction History",
        "Analytics Dashboard",
        "Historical Accident Map"
    ]
)

if st.sidebar.button(
    "Logout",
    use_container_width=True
):

    st.session_state.logged_in = False
    st.session_state.user_id = None
    st.session_state.username = None

    st.rerun()


# =====================================================
# 8. ACCIDENT PREDICTION PAGE
# =====================================================

if page == "Predict Accident":

    st.title("🚗 Road Accident Severity Prediction")

    st.write(
        "Enter accident details to predict accident severity "
        "using the Balanced XGBoost model."
    )

    st.divider()

    input_data = {}

    with st.form("accident_form"):

        st.subheader("Enter Accident Details")

        col1, col2 = st.columns(2)

        for i, feature in enumerate(feature_columns):

            info = feature_info[feature]
            dtype = info["dtype"]

            with (col1 if i % 2 == 0 else col2):

                st.write(
                    "**" + feature.replace("_", " ").title() + "**"
                )

                # Label encoded features

                if feature in encoders:

                    encoder = encoders[feature]

                    value = st.selectbox(
                        feature,
                        options=list(encoder.classes_),
                        key=feature
                    )

                    input_data[feature] = encoder.transform(
                        [str(value)]
                    )[0]

                # Human-readable dropdown features

                elif feature in display_mappings:

                    mapping = display_mappings[feature]

                    available_options = [
                        label
                        for label, code in mapping.items()
                        if code in info["options"]
                    ]

                    if not available_options:
                        available_options = list(mapping.keys())

                    selected_label = st.selectbox(
                        feature,
                        options=available_options,
                        key=feature
                    )

                    input_data[feature] = mapping[selected_label]

                # Other categorical features

                elif info["type"] == "select":

                    value = st.selectbox(
                        feature,
                        options=info["options"],
                        key=feature
                    )

                    input_data[feature] = value

                # Integer features

                elif dtype.startswith("int"):

                    value = st.number_input(
                        feature,
                        min_value=int(info["min"]),
                        max_value=int(info["max"]),
                        value=int(info["default"]),
                        step=1,
                        key=feature
                    )

                    input_data[feature] = int(value)

                # Float features

                else:

                    value = st.number_input(
                        feature,
                        min_value=float(info["min"]),
                        max_value=float(info["max"]),
                        value=float(info["default"]),
                        key=feature
                    )

                    input_data[feature] = float(value)

        st.divider()

        submit = st.form_submit_button(
            "🔍 Predict Accident Severity",
            use_container_width=True
        )


    # =================================================
    # 9. PREDICT AND SAVE RESULT
    # =================================================

    if submit:

        try:

            input_df = pd.DataFrame(
                [input_data],
                columns=feature_columns
            )

            prediction = int(
                model.predict(input_df)[0]
            )

            severity_names = {
                0: "Fatal",
                1: "Serious",
                2: "Slight"
            }

            predicted_severity = severity_names[prediction]

            probabilities = model.predict_proba(input_df)[0]

            probability_dict = {
                severity_names[int(class_id)]: round(
                    float(probability) * 100,
                    2
                )
                for class_id, probability in zip(
                    model.classes_,
                    probabilities
                )
            }

            # Save prediction in database

            save_prediction(
                user_id=st.session_state.user_id,
                severity=predicted_severity,
                latitude=float(input_data["latitude"]),
                longitude=float(input_data["longitude"]),
                probabilities=probability_dict
            )

            st.divider()

            st.subheader("📊 Prediction Result")

            if predicted_severity == "Fatal":

                st.error("🔴 Predicted Severity: Fatal")

            elif predicted_severity == "Serious":

                st.warning("🔵 Predicted Severity: Serious")

            else:

                st.success("🟢 Predicted Severity: Slight")

            st.success("Prediction saved to your history!")

            # Probability chart

            st.subheader("Prediction Probability")

            probability_data = pd.DataFrame({
                "Severity": list(probability_dict.keys()),
                "Probability": list(probability_dict.values())
            })

            st.bar_chart(
                probability_data.set_index("Severity")
            )

            st.dataframe(
                probability_data,
                use_container_width=True,
                hide_index=True
            )

            st.info(
                "This is a machine learning prediction, "
                "not a guaranteed assessment of actual accident severity."
            )

        except Exception as e:

            st.error("Prediction failed.")
            st.exception(e)


# =====================================================
# 10. USER PREDICTION HISTORY
# =====================================================

elif page == "My Prediction History":

    st.title("📚 My Prediction History")

    st.write(
        "View your previous road accident severity predictions."
    )

    st.divider()

    records = get_user_predictions(
        st.session_state.user_id
    )

    if records:

        history_df = pd.DataFrame(
            records,
            columns=[
                "ID",
                "Severity",
                "Latitude",
                "Longitude",
                "Probabilities",
                "Prediction Date"
            ]
        )

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        counts = history_df["Severity"].value_counts()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Fatal",
            int(counts.get("Fatal", 0))
        )

        col2.metric(
            "Serious",
            int(counts.get("Serious", 0))
        )

        col3.metric(
            "Slight",
            int(counts.get("Slight", 0))
        )

        st.divider()

        st.subheader("Prediction Records")

        display_df = history_df[
            [
                "Severity",
                "Latitude",
                "Longitude",
                "Prediction Date"
            ]
        ]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Severity Distribution")

        st.bar_chart(counts)

        st.subheader("Prediction Probability Details")

        for _, record in history_df.iterrows():

            with st.expander(
                "Prediction #"
                + str(record["ID"])
                + " - "
                + record["Severity"]
            ):

                st.write("Date:", record["Prediction Date"])
                st.write("Latitude:", record["Latitude"])
                st.write("Longitude:", record["Longitude"])

                try:

                    probability_details = json.loads(
                        record["Probabilities"]
                    )

                    st.json(probability_details)

                except (TypeError, ValueError):

                    st.write("Probability details unavailable.")

    else:

        st.info(
            "No prediction history found. "
            "Make your first accident prediction!"
        )


# =====================================================
# 11. DATA ANALYTICS DASHBOARD
# =====================================================

elif page == "Analytics Dashboard":

    show_analytics()


# =====================================================
# 12. HISTORICAL ACCIDENT MAP
# =====================================================

elif page == "Historical Accident Map":

    show_historical_map()
