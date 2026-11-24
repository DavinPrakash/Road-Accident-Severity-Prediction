
import streamlit as st
import pandas as pd
import plotly.express as px
import os

# ==========================================
# 1. DATASET PATH
# ==========================================

PROJECT_PATH = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    PROJECT_PATH,
    "Dataset",
    "dft-road-casualty-statistics-collision-2025.csv"
)

# ==========================================
# 2. LOAD DATASET
# ==========================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        DATASET_PATH,
        low_memory=False
    )

    df = df.dropna(
        subset=["latitude", "longitude"]
    ).copy()

    df["Severity"] = df["collision_severity"].map({
        1: "Fatal",
        2: "Serious",
        3: "Slight"
    })

    df["date"] = pd.to_datetime(
        df["date"],
        format="%d/%m/%Y",
        errors="coerce"
    )

    df["Month"] = df["date"].dt.month_name()

    return df


# ==========================================
# 3. ANALYTICS DASHBOARD
# ==========================================

def show_analytics():

    st.title("📊 Road Accident Data Analytics")

    st.write(
        "Explore accident patterns and severity "
        "using the historical UK road accident dataset."
    )

    try:
        df = load_data()

    except Exception as e:
        st.error("Unable to load the accident dataset.")
        st.exception(e)
        return

    # ======================================
    # 4. KEY STATISTICS
    # ======================================

    st.subheader("Accident Statistics")

    total = len(df)

    fatal = (df["Severity"] == "Fatal").sum()
    serious = (df["Severity"] == "Serious").sum()
    slight = (df["Severity"] == "Slight").sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Accidents", f"{total:,}")
    c2.metric("Fatal", f"{fatal:,}")
    c3.metric("Serious", f"{serious:,}")
    c4.metric("Slight", f"{slight:,}")

    st.divider()

    # ======================================
    # 5. SEVERITY DISTRIBUTION
    # ======================================

    st.subheader("Accident Severity Distribution")

    severity_counts = (
        df["Severity"]
        .value_counts()
        .rename_axis("Severity")
        .reset_index(name="Accidents")
    )

    fig1 = px.pie(
        severity_counts,
        names="Severity",
        values="Accidents",
        title="Accidents by Severity",
        hole=0.4,
        color="Severity",
        color_discrete_map={
            "Fatal": "#DC2626",
            "Serious": "#2563EB",
            "Slight": "#16A34A"
        }
    )

    st.plotly_chart(fig1, use_container_width=True)

    # ======================================
    # 6. MONTHLY ACCIDENT ANALYSIS
    # ======================================

    st.subheader("Monthly Accident Analysis")

    monthly = (
        df.dropna(subset=["date"])
        .groupby(df.dropna(subset=["date"])["date"].dt.month)
        .size()
        .reset_index(name="Accidents")
    )

    monthly.columns = ["Month Number", "Accidents"]

    monthly["Month"] = pd.to_datetime(
        monthly["Month Number"],
        format="%m"
    ).dt.month_name()

    fig2 = px.bar(
        monthly,
        x="Month",
        y="Accidents",
        title="Monthly Accident Count",
        text="Accidents"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # ======================================
    # 7. WEATHER ANALYSIS
    # ======================================

    st.subheader("Accidents by Weather Conditions")

    weather_names = {
        1: "Fine - No high winds",
        2: "Rain - No high winds",
        3: "Snow - No high winds",
        4: "Fine - High winds",
        5: "Rain - High winds",
        6: "Snow - High winds",
        7: "Fog or mist",
        8: "Other weather",
        9: "Unknown"
    }

    weather_df = df.copy()

    weather_df["Weather"] = weather_df[
        "weather_conditions"
    ].map(weather_names).fillna("Not recorded")

    weather_counts = (
        weather_df.groupby("Weather")
        .size()
        .reset_index(name="Accidents")
        .sort_values("Accidents", ascending=False)
    )

    fig3 = px.bar(
        weather_counts,
        x="Weather",
        y="Accidents",
        title="Accidents by Weather",
        color="Accidents"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # ======================================
    # 8. ROAD SURFACE ANALYSIS
    # ======================================

    st.subheader("Accidents by Road Surface")

    road_names = {
        -1: "Not recorded",
        1: "Dry",
        2: "Wet or damp",
        3: "Snow",
        4: "Frost or ice",
        5: "Flooded",
        9: "Unknown"
    }

    road_df = df.copy()

    road_df["Road Surface"] = road_df[
        "road_surface_conditions"
    ].map(road_names).fillna("Other")

    road_counts = (
        road_df.groupby("Road Surface")
        .size()
        .reset_index(name="Accidents")
        .sort_values("Accidents", ascending=False)
    )

    fig4 = px.bar(
        road_counts,
        x="Road Surface",
        y="Accidents",
        title="Accidents by Road Surface"
    )

    st.plotly_chart(fig4, use_container_width=True)

    # ======================================
    # 9. SPEED LIMIT ANALYSIS
    # ======================================

    st.subheader("Accidents by Speed Limit")

    speed_counts = (
        df.groupby("speed_limit")
        .size()
        .reset_index(name="Accidents")
    )

    fig5 = px.bar(
        speed_counts,
        x="speed_limit",
        y="Accidents",
        title="Accidents by Speed Limit"
    )

    st.plotly_chart(fig5, use_container_width=True)

    # ======================================
    # 10. URBAN VS RURAL ANALYSIS
    # ======================================

    st.subheader("Urban and Rural Accident Analysis")

    area_names = {
        1: "Urban",
        2: "Rural",
        3: "Unallocated"
    }

    area_df = df.copy()

    area_df["Area"] = area_df[
        "urban_or_rural_area"
    ].map(area_names).fillna("Unknown")

    area_counts = (
        area_df.groupby("Area")
        .size()
        .reset_index(name="Accidents")
    )

    fig6 = px.pie(
        area_counts,
        names="Area",
        values="Accidents",
        title="Urban vs Rural Accidents"
    )

    st.plotly_chart(fig6, use_container_width=True)

    st.divider()

    st.caption(
        "Source: UK Department for Transport road "
        "casualty statistics, collision dataset 2025."
    )


# Allows this module to be tested independently.
if __name__ == "__main__":
    show_analytics()
