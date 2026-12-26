import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("/Users/indueswar/Desktop/updated_ETL_dataset.csv")

# Create graph
G = nx.Graph()

# First timestamp only
first_row = df.iloc[0]
timestamp = str(first_row["TimeStamp"])

# First 5 locations
sample_locations = df.columns[1:4]

for location in sample_locations:

    aqi = float(first_row[location])

    if aqi <= 50:
        category = "Good"
    elif aqi <= 100:
        category = "Moderate"
    else:
        category = "Unhealthy"

    aqi_node = f"AQI:{aqi}"

    G.add_node(location, node_type="Location")
    G.add_node(aqi_node, node_type="AQI")
    G.add_node(category, node_type="Category")
    G.add_node(timestamp, node_type="Timestamp")

    G.add_edge(location, aqi_node)
    G.add_edge(aqi_node, category)
    G.add_edge(aqi_node, timestamp)

# Position nodes
pos = nx.spring_layout(G, seed=42, k=2)

plt.figure(figsize=(14, 10))

# Separate nodes by type
location_nodes = [n for n, d in G.nodes(data=True)
                  if d.get("node_type") == "Location"]

aqi_nodes = [n for n, d in G.nodes(data=True)
             if d.get("node_type") == "AQI"]

category_nodes = [n for n, d in G.nodes(data=True)
                  if d.get("node_type") == "Category"]

timestamp_nodes = [n for n, d in G.nodes(data=True)
                   if d.get("node_type") == "Timestamp"]
plt.figure(figsize=(12, 8))

pos = nx.spring_layout(
    G,
    seed=42,
    k=3
)

# Smaller nodes
nx.draw_networkx_nodes(
    G, pos,
    nodelist=location_nodes,
    node_color="skyblue",
    node_size=1500
)

nx.draw_networkx_nodes(
    G, pos,
    nodelist=aqi_nodes,
    node_color="orange",
    node_size=1000
)

nx.draw_networkx_nodes(
    G, pos,
    nodelist=category_nodes,
    node_color="lightgreen",
    node_size=1800
)

nx.draw_networkx_nodes(
    G, pos,
    nodelist=timestamp_nodes,
    node_color="violet",
    node_size=1800
)

nx.draw_networkx_edges(
    G, pos,
    width=1.5,
    alpha=0.5
)

nx.draw_networkx_labels(
    G, pos,
    font_size=7
)

plt.title("Air Pollution Knowledge Graph")
plt.axis("off")


plt.savefig(
    "/Users/indueswar/Desktop/sample_knowledge_graph_colored.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()