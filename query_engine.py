import networkx as nx
import pandas as pd

from knowledge_graph import df, build_knowledge_graph, get_aqi_category

# Build the knowledge graph
G = build_knowledge_graph(df)


# ==========================================
# 1. FIND LOCATION
# ==========================================




import re

def find_location(user_location):
    if not user_location:
        return None

    def normalize(text):
        text = str(text).lower().strip()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return " ".join(text.split())

    search_name = normalize(user_location)

    location_nodes = []

    for node, data in G.nodes(data=True):
        if data.get("node_type") == "Location":
            actual_name = data.get("name", "")
            location_nodes.append(
                (node, normalize(actual_name), actual_name)
            )

    # Exact match
    for node, name, original_name in location_nodes:
        if name == search_name:
            return node

    # Match a city or partial location name
    matches = []

    for node, name, original_name in location_nodes:
        if search_name in name.split():
            matches.append(node)
        elif search_name in name:
            matches.append(node)

    # Avoid choosing randomly when multiple locations match
    if len(matches) == 1:
        return matches[0]

    return None

# ==========================================
# 2. GET ALL READINGS FOR A LOCATION
# ==========================================

def get_location_readings(location):
    location_node = find_location(location)

    if location_node is None:
        return None

    readings = []

    for node, data in G.nodes(data=True):
        if (
            data.get("node_type") == "Observation"
            and data.get("location", "").strip().lower()
            == location.strip().lower()
        ):
            readings.append({
                "timestamp": str(data["timestamp"]),
                "aqi": float(data["aqi"]),
                "category": data["category"]
            })

    return sorted(readings, key=lambda x: x["timestamp"])


# ==========================================
# 3. LOCATION STATISTICS
# ==========================================

def get_location_stats(location):
    readings = get_location_readings(location)

    if not readings:
        return {"error": f"No readings found for {location}."}

    values = [item["aqi"] for item in readings]
    average = round(sum(values) / len(values), 2)

    return {
        "location": location,
        "average_aqi": average,
        "minimum_aqi": min(values),
        "maximum_aqi": max(values),
        "number_of_readings": len(values),
        "average_category": get_aqi_category(average)
    }


def get_average_aqi(location):
    return get_location_stats(location)


# ==========================================
# 4. COMPARE TWO LOCATIONS
# ==========================================

def compare_locations(location1, location2):
    stats1 = get_location_stats(location1)
    stats2 = get_location_stats(location2)

    if "error" in stats1:
        return stats1

    if "error" in stats2:
        return stats2

    difference = abs(
        stats1["average_aqi"] - stats2["average_aqi"]
    )

    if stats1["average_aqi"] < stats2["average_aqi"]:
        lower_location = stats1["location"]

    elif stats2["average_aqi"] < stats1["average_aqi"]:
        lower_location = stats2["location"]

    else:
        lower_location = "Both locations have the same average AQI"

    return {
        "location_1": stats1,
        "location_2": stats2,
        "average_aqi_difference": round(difference, 2),
        "lower_average_aqi_location": lower_location
    }


# ==========================================
# 5. RANK LOCATIONS BY AVERAGE AQI
# ==========================================

def rank_locations():
    results = []

    for node, data in G.nodes(data=True):

        if data.get("node_type") == "AverageAQI":

            results.append({
                "location": data["location"],
                "average_aqi": float(data["value"]),
                "category": data["category"]
            })

    return sorted(
        results,
        key=lambda x: x["average_aqi"]
    )


# ==========================================
# 6. FILTER LOCATIONS BY AQI THRESHOLD
# ==========================================

def filter_locations_by_aqi(value, comparison="above"):

    results = []

    for item in rank_locations():

        if comparison == "above" and item["average_aqi"] > value:
            results.append(item)

        elif comparison == "below" and item["average_aqi"] < value:
            results.append(item)

    return results


# ==========================================
# 7. HIGHEST / LOWEST INDIVIDUAL READING
# ==========================================

def get_extreme_reading(highest=True):

    readings = []

    for node, data in G.nodes(data=True):

        if data.get("node_type") == "Observation":

            readings.append({
                "location": data["location"],
                "timestamp": str(data["timestamp"]),
                "aqi": float(data["aqi"]),
                "category": data["category"]
            })

    if not readings:
        return {"error": "No readings available."}

    if highest:
        return max(readings, key=lambda x: x["aqi"])

    return min(readings, key=lambda x: x["aqi"])


# ==========================================
# 8. READINGS ON A PARTICULAR DATE
# ==========================================

def get_readings_on_date(location, date):

    readings = get_location_readings(location)

    if readings is None:
        return {"error": f"Location not found: {location}"}

    try:
        requested_date = pd.to_datetime(date).date()

    except (ValueError, TypeError):
        return {"error": "Invalid date. Use YYYY-MM-DD."}

    matching = []

    for reading in readings:

        reading_date = pd.to_datetime(
            reading["timestamp"]
        ).date()

        if reading_date == requested_date:
            matching.append(reading)

    if not matching:
        return {
            "message": f"No readings found for {location} on {date}."
        }

    values = [item["aqi"] for item in matching]

    return {
        "location": location,
        "date": str(requested_date),
        "readings": matching,
        "average_aqi": round(sum(values) / len(values), 2),
        "minimum_aqi": min(values),
        "maximum_aqi": max(values),
        "number_of_readings": len(values)
    }


# ==========================================
# 9. AQI AT A PARTICULAR TIMESTAMP
# ==========================================

def get_aqi_at_time(location, timestamp):

    readings = get_location_readings(location)

    if readings is None:
        return {"error": f"Location not found: {location}"}

    try:
        requested_time = pd.to_datetime(timestamp)

    except (ValueError, TypeError):
        return {"error": "Invalid timestamp."}

    for reading in readings:

        if pd.to_datetime(reading["timestamp"]) == requested_time:

            return {
                "location": location,
                "timestamp": reading["timestamp"],
                "aqi": reading["aqi"],
                "category": reading["category"]
            }

    return {"error": "No reading found for this timestamp."}


# ==========================================
# 10. LOCATIONS BY AVERAGE AQI CATEGORY
# ==========================================

def get_locations_by_category(category):

    results = []

    for item in rank_locations():

        if item["category"].lower() == category.strip().lower():
            results.append(item)

    return results


# ==========================================
# 11. HIGHEST / LOWEST AVERAGE AQI
# ==========================================

def get_extreme_location(highest=True):

    results = rank_locations()

    if not results:
        return {"error": "No location data available."}

    if highest:
        return results[-1]

    return results[0]


# ==========================================
# 12. DAILY AQI TREND
# ==========================================

def get_daily_trend(location):

    readings = get_location_readings(location)

    if readings is None:
        return {"error": f"Location not found: {location}"}

    if not readings:
        return {"error": "No readings available."}

    dataframe = pd.DataFrame(readings)

    dataframe["timestamp"] = pd.to_datetime(
        dataframe["timestamp"]
    )

    dataframe["date"] = dataframe["timestamp"].dt.date

    daily = dataframe.groupby("date")["aqi"].agg(
        ["mean", "min", "max", "count"]
    ).reset_index()

    return {
        "location": location,
        "daily_trend": [
            {
                "date": str(row["date"]),
                "average_aqi": round(float(row["mean"]), 2),
                "minimum_aqi": float(row["min"]),
                "maximum_aqi": float(row["max"]),
                "number_of_readings": int(row["count"])
            }
            for _, row in daily.iterrows()
        ]
    }


# ==========================================
# 13. MONTHLY AQI TREND
# ==========================================

def get_monthly_trend(location):

    readings = get_location_readings(location)

    if readings is None:
        return {"error": f"Location not found: {location}"}

    if not readings:
        return {"error": "No readings available."}

    dataframe = pd.DataFrame(readings)

    dataframe["timestamp"] = pd.to_datetime(
        dataframe["timestamp"]
    )

    dataframe["month"] = (
        dataframe["timestamp"].dt.to_period("M").astype(str)
    )

    monthly = dataframe.groupby("month")["aqi"].agg(
        ["mean", "min", "max", "count"]
    ).reset_index()

    return {
        "location": location,
        "monthly_trend": [
            {
                "month": row["month"],
                "average_aqi": round(float(row["mean"]), 2),
                "minimum_aqi": float(row["min"]),
                "maximum_aqi": float(row["max"]),
                "number_of_readings": int(row["count"])
            }
            for _, row in monthly.iterrows()
        ]
    }


# ==========================================
# 14. TEST QUERY ENGINE
# ==========================================

if __name__ == "__main__":

    print("\n===== QUERY ENGINE TESTING =====")

    locations = [
        data["name"]
        for node, data in G.nodes(data=True)
        if data.get("node_type") == "Location"
    ]

    print("\nAvailable locations:", locations)

    print("\nTotal graph nodes:", G.number_of_nodes())
    print("Total graph edges:", G.number_of_edges())

    if locations:

        location1 = locations[0]

        print("\n1. Location statistics:")
        print(get_location_stats(location1))

        print("\n2. Locations with Good average AQI:")
        print(get_locations_by_category("Good"))

        print("\n3. Highest average AQI:")
        print(get_extreme_location(highest=True))

        print("\n4. Lowest average AQI:")
        print(get_extreme_location(highest=False))

        print("\n5. Highest individual AQI reading:")
        print(get_extreme_reading(highest=True))

        print("\n6. AQI at a particular timestamp:")
        print(get_aqi_at_time(
            location1,
            "2018-01-01 01:00:00"
        ))

        print("\n7. Compare two locations:")

        if len(locations) >= 2:
            print(compare_locations(
                locations[0],
                locations[1]
            ))

        print("\n8. Daily AQI trend:")
        print(get_daily_trend(location1))

        print("\n9. Monthly AQI trend:")
        print(get_monthly_trend(location1))

        print("\n10. AQI readings on a date:")
        print(get_readings_on_date(
            location1,
            "2018-01-01"
        ))

    else:
        print("ERROR: No location nodes found.")
test_locations = [
    "Hanyu City",
    "Kawagoe City",
    "Kasukabe City",
    "Iruma City",
    "Kawaguchi City",
    "Sapporo"
]

for city in test_locations:
    result = find_location(city)

    if result:
        print(city, "->", G.nodes[result]["name"])
    else:
        print(city, "-> No unique match")
