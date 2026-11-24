
import os
import streamlit as st
import pandas as pd
import folium
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium

# Project folder
PROJECT_PATH = os.path.dirname(os.path.abspath(__file__))

# Dataset location
DATASET_PATH = os.path.join(
    PROJECT_PATH,
    "Dataset",
    "dft-road-casualty-statistics-collision-2025.csv"
)


@st.cache_data
def load_accident_data():
    df = pd.read_csv(DATASET_PATH, low_memory=False)

    # Keep records with valid coordinates
    df = df.dropna(subset=["latitude", "longitude"]).copy()

    # Convert coordinates to numeric
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude"])

    # Convert severity codes into readable labels
    severity_map = {
        1: "Fatal",
        2: "Serious",
        3: "Slight"
    }

    df["Severity"] = pd.to_numeric(
        df["collision_severity"], errors="coerce"
    ).map(severity_map)

    df = df.dropna(subset=["Severity"])

    return df


def show_historical_map():

    st.title("Historical Road Accident Map")
    st.write(
        "Explore recorded road accidents across the UK using "
        "their geographical locations and accident severity."
    )

    try:
        df = load_accident_data()

        st.success(f"Total mapped accident records: {len(df):,}")

        # Severity filter
        severity_options = ["Fatal", "Serious", "Slight"]

        selected_severity = st.multiselect(
            "Select accident severity",
            severity_options,
            default=severity_options
        )

        filtered_df = df[
            df["Severity"].isin(selected_severity)
        ].copy()

        st.write(
            f"Records matching your selection: {len(filtered_df):,}"
        )

        # Display maximum 5,000 points for map performance
        max_points = 5000

        if len(filtered_df) > max_points:
            map_df = filtered_df.sample(
                n=max_points,
                random_state=42
            )
            st.info(
                "For faster map loading, 5,000 records are displayed "
                "as a sample of the selected accidents."
            )
        else:
            map_df = filtered_df

        # Map centered on the UK
        accident_map = folium.Map(
            location=[54.5, -2.5],
            zoom_start=6,
            tiles="OpenStreetMap"
        )

        marker_cluster = MarkerCluster().add_to(accident_map)

        # Severity marker colours
        severity_colors = {
            "Fatal": "red",
            "Serious": "blue",
            "Slight": "green"
        }

        # Add accident markers
        for _, row in map_df.iterrows():

            severity = row["Severity"]
            color = severity_colors[severity]

            popup_details = f"""
            <b>Severity:</b> {severity}<br>
            <b>Date:</b> {row.get('date', 'Not available')}<br>
            <b>Time:</b> {row.get('time', 'Not available')}<br>
            <b>Latitude:</b> {row['latitude']}<br>
            <b>Longitude:</b> {row['longitude']}
            """

            folium.CircleMarker(
                location=[
                    row["latitude"],
                    row["longitude"]
                ],
                radius=4,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.75,
                popup=folium.Popup(
                    popup_details,
                    max_width=300
                )
            ).add_to(marker_cluster)

        # Display map
        st_folium(
            accident_map,
            width=None,
            height=600,
            returned_objects=[]
        )

        # Legend
        st.subheader("Map Legend")

        st.markdown(
            """
            🔴 **Red** – Fatal accidents

            🔵 **Blue** – Serious accidents

            🟢 **Green** – Slight accidents
            """
        )

    except FileNotFoundError:
        st.error("Dataset file not found. Please check the Dataset folder.")

    except Exception as e:
        st.error(f"Unable to load accident map: {e}")
