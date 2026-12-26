import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# ======================
# Load Dataset
# ======================

df = pd.read_csv("/Users/indueswar/Desktop/updated_ETL_dataset.csv")

# ======================
# Create Knowledge Graph
# ======================

G = nx.DiGraph()

triplets = []

for location in df.columns[1:]:

    avg_aqi = round(df[location].mean(), 2)

    # Category

    if avg_aqi <= 50:
        category = "Good"
    elif avg_aqi <= 100:
        category = "Moderate"
    elif avg_aqi <= 150:
        category = "Unhealthy for Sensitive Groups"
    elif avg_aqi <= 200:
        category = "Unhealthy"
    else:
        category = "Very Unhealthy"

    aqi_node = f"AQI:{avg_aqi}"

    # Nodes
    G.add_node(location, node_type="Location")
    G.add_node(aqi_node, node_type="AQI")
    G.add_node(category, node_type="Category")

    # Relationships
    G.add_edge(location, aqi_node,
               relation="has_average_AQI")

    G.add_edge(aqi_node, category,
               relation="belongs_to")

    # Triplets
    triplets.append(
        [location,
         "has_average_AQI",
         aqi_node]
    )

    triplets.append(
        [aqi_node,
         "belongs_to",
         category]
    )

# ======================
# Statistics
# ======================

print("\n===== GRAPH STATS =====")
print("Nodes :", G.number_of_nodes())
print("Edges :", G.number_of_edges())

# ======================
# Export Triplets
# ======================

triplets_df = pd.DataFrame(
    triplets,
    columns=["Subject",
             "Predicate",
             "Object"]
)

triplets_df.to_csv(
    "/Users/indueswar/Desktop/kg_triplets.csv",
    index=False
)

print("\nTriplets exported.")

# ======================
# Visualization
# ======================

plt.figure(figsize=(16, 10))

pos = nx.spring_layout(
    G,
    seed=42,
    k=2
)

location_nodes = [
    n for n, d in G.nodes(data=True)
    if d["node_type"] == "Location"
]

aqi_nodes = [
    n for n, d in G.nodes(data=True)
    if d["node_type"] == "AQI"
]

category_nodes = [
    n for n, d in G.nodes(data=True)
    if d["node_type"] == "Category"
]

# Locations
nx.draw_networkx_nodes(
    G,
    pos,
    nodelist=location_nodes,
    node_size=2500
)

# AQI
nx.draw_networkx_nodes(
    G,
    pos,
    nodelist=aqi_nodes,
    node_size=1800
)

# Category
nx.draw_networkx_nodes(
    G,
    pos,
    nodelist=category_nodes,
    node_size=3000
)

# Edges
nx.draw_networkx_edges(
    G,
    pos,
    arrows=True,
    arrowsize=20
)

# Labels
nx.draw_networkx_labels(
    G,
    pos,
    font_size=7
)

# Relationship Labels
edge_labels = nx.get_edge_attributes(
    G,
    "relation"
)

nx.draw_networkx_edge_labels(
    G,
    pos,
    edge_labels=edge_labels,
    font_size=6
)

plt.title(
    "Air Pollution Knowledge Graph",
    fontsize=16
)

plt.axis("off")

plt.tight_layout()

plt.savefig(
    "/Users/indueswar/Desktop/knowledge_graph.png",
    dpi=300
)

plt.show()