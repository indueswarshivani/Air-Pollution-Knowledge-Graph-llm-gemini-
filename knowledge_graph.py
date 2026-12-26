
import pandas as pd
import networkx as nx
from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "updated_ETL_dataset.csv"

df = pd.read_csv(DATASET_PATH)

# Convert timestamp column
df["TimeStamp"] = pd.to_datetime(df["TimeStamp"])

# ==========================================
# 2. AQI CATEGORY FUNCTION
# ==========================================

def get_aqi_category(aqi):

    if aqi <= 50:
        return "Good"

    elif aqi <= 100:
        return "Moderate"

    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups"

    elif aqi <= 200:
        return "Unhealthy"

    else:
        return "Very Unhealthy"


# ==========================================
# 3. CREATE KNOWLEDGE GRAPH
# ==========================================

def build_knowledge_graph(dataframe):

    G = nx.DiGraph()

    locations = dataframe.columns[1:]

    # --------------------------------------
    # Add location nodes
    # --------------------------------------

    for location in locations:

        G.add_node(
            f"location::{location}",
            node_type="Location",
            name=location
        )

    # --------------------------------------
    # Add timestamp-level observations
    # --------------------------------------

    for _, row in dataframe.iterrows():

        timestamp = row["TimeStamp"]
        timestamp_text = timestamp.strftime("%Y-%m-%d %H:%M:%S")

        timestamp_id = f"timestamp::{timestamp_text}"

        G.add_node(
            timestamp_id,
            node_type="Timestamp",
            value=timestamp_text
        )

        for location in locations:

            aqi = float(row[location])

            category = get_aqi_category(aqi)

            location_id = f"location::{location}"

            observation_id = (
                f"observation::{location}::{timestamp_text}"
            )

            aqi_id = f"aqi::{aqi}"

            category_id = f"category::{category}"

            # Observation node
            G.add_node(
                observation_id,
                node_type="Observation",
                location=location,
                timestamp=timestamp_text,
                aqi=aqi,
                category=category
            )

            # AQI node
            G.add_node(
                aqi_id,
                node_type="AQI",
                value=aqi
            )

            # Category node
            G.add_node(
                category_id,
                node_type="Category",
                name=category
            )

            # Relationships
            G.add_edge(
                location_id,
                observation_id,
                relation="has_reading"
            )

            G.add_edge(
                observation_id,
                aqi_id,
                relation="has_AQI"
            )

            G.add_edge(
                observation_id,
                timestamp_id,
                relation="recorded_at"
            )

            G.add_edge(
                aqi_id,
                category_id,
                relation="belongs_to"
            )

    # ======================================
    # 4. ADD AVERAGE AQI INFORMATION
    # ======================================

    for location in locations:

        average_aqi = round(
            dataframe[location].mean(), 2
        )

        category = get_aqi_category(average_aqi)

        location_id = f"location::{location}"

        average_id = f"average_aqi::{location}"

        category_id = f"category::{category}"

        G.add_node(
            average_id,
            node_type="AverageAQI",
            location=location,
            value=average_aqi,
            category=category
        )

        G.add_edge(
            location_id,
            average_id,
            relation="has_average_AQI"
        )

        G.add_edge(
            average_id,
            category_id,
            relation="belongs_to"
        )

    return G


# ==========================================
# 5. BUILD GRAPH
# ==========================================

if __name__ == "__main__":

    G = build_knowledge_graph(df)

    print("\n===== KNOWLEDGE GRAPH CREATED =====")

    print("Total Nodes:", G.number_of_nodes())

    print("Total Edges:", G.number_of_edges())

    print("\n===== NODE TYPES =====")

    node_types = {}

    for _, attributes in G.nodes(data=True):

        node_type = attributes.get("node_type")

        node_types[node_type] = (
            node_types.get(node_type, 0) + 1
        )

    for node_type, count in node_types.items():

        print(f"{node_type}: {count}")

    print("\n===== GRAPH READY FOR QUERYING =====")
