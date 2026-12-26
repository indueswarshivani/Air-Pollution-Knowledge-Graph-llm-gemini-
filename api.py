import os
import json

from dotenv import load_dotenv
from google import genai
from google.genai import types

from query_engine import (
    get_average_aqi,
    get_locations_by_category,
    get_extreme_location,
    get_extreme_reading,
    get_aqi_at_time,
    compare_locations,
    get_readings_on_date,
    filter_locations_by_aqi,
    get_daily_trend,
    get_monthly_trend
)

# ==========================================
# 1. GEMINI CONFIGURATION
# ==========================================

load_dotenv()

API_KEY = os.getenv("AQ")

if not API_KEY:
    raise ValueError("Gemini API key not found in .env")

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3.5-flash-lite"

print("Gemini connected successfully!")


# ==========================================
# 2. UNDERSTAND USER QUESTION
# ==========================================

def understand_query(user_question):

    prompt = f"""
You are an intent detection system for an Air Pollution
Knowledge Graph application.

Identify the user's question and extract the required details.

Choose exactly ONE intent from:

1. average_aqi
   Average AQI and statistics for one location.

2. compare_locations
   Compare two locations using their average AQI.

3. highest_average
   Find the location with the highest average AQI.

4. lowest_average
   Find the location with the lowest average AQI.

5. highest_reading
   Find the highest individual AQI observation.

6. lowest_reading
   Find the lowest individual AQI observation.

7. category
   Find locations belonging to a specified average AQI category.

8. timestamp_aqi
   Find AQI at a specific location and timestamp.

9. date_readings
   Find readings for a location on a particular date.

10. daily_trend
    Find daily AQI trends for a location.

11. monthly_trend
    Find monthly AQI trends for a location.

12. threshold
    Find locations with average AQI above or below a given number.

13. unsupported
    Questions that cannot be answered using these operations.

Return ONLY valid JSON in this format:

{{
    "intent": "",
    "location": "",
    "location1": "",
    "location2": "",
    "date": "",
    "timestamp": "",
    "category": "",
    "threshold": null,
    "comparison": ""
}}

RULES:

- Extract location names exactly as mentioned.
- Do not invent location names.
- For comparisons, extract both locations.
- For date queries, use YYYY-MM-DD.
- For timestamp queries, use YYYY-MM-DD HH:MM:SS.
- For threshold queries, comparison must be "above" or "below".
- For category queries, extract the requested category.
- Distinguish highest average AQI from highest individual reading.
- If a required location or parameter is missing, do not invent it.
- If the question is unrelated or unsupported, use unsupported.

USER QUESTION:
{user_question}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )

    return json.loads(response.text)


# ==========================================
# 3. RETRIEVE DATA FROM KNOWLEDGE GRAPH
# ==========================================

def retrieve_graph_data(query):

    intent = query.get("intent")

    if intent == "average_aqi":

        location = query.get("location", "").strip()

        if not location:
            return {"error": "Please specify a location."}

        return get_average_aqi(location)

    elif intent == "compare_locations":

        location1 = query.get("location1", "").strip()
        location2 = query.get("location2", "").strip()

        if not location1 or not location2:
            return {"error": "Please specify both locations."}

        return compare_locations(location1, location2)

    elif intent == "highest_average":

        return get_extreme_location(highest=True)

    elif intent == "lowest_average":

        return get_extreme_location(highest=False)

    elif intent == "highest_reading":

        return get_extreme_reading(highest=True)

    elif intent == "lowest_reading":

        return get_extreme_reading(highest=False)

    elif intent == "category":

        category = query.get("category", "").strip()

        if not category:
            return {"error": "Please specify an AQI category."}

        return get_locations_by_category(category)

    elif intent == "timestamp_aqi":

        location = query.get("location", "").strip()
        timestamp = query.get("timestamp", "").strip()

        if not location or not timestamp:
            return {"error": "Please specify a location and timestamp."}

        return get_aqi_at_time(location, timestamp)

    elif intent == "date_readings":

        location = query.get("location", "").strip()
        date = query.get("date", "").strip()

        if not location or not date:
            return {"error": "Please specify a location and date."}

        return get_readings_on_date(location, date)

    elif intent == "daily_trend":

        location = query.get("location", "").strip()

        if not location:
            return {"error": "Please specify a location."}

        return get_daily_trend(location)

    elif intent == "monthly_trend":

        location = query.get("location", "").strip()

        if not location:
            return {"error": "Please specify a location."}

        return get_monthly_trend(location)

    elif intent == "threshold":

        threshold = query.get("threshold")
        comparison = query.get("comparison", "").strip().lower()

        if threshold is None:
            return {"error": "Please specify an AQI threshold."}

        if comparison not in ["above", "below"]:
            return {"error": "Please specify above or below."}

        return filter_locations_by_aqi(
            float(threshold),
            comparison
        )

    return None


# ==========================================
# 4. GENERATE NATURAL LANGUAGE ANSWER
# ==========================================

def generate_answer(user_question, graph_data):

    prompt = f"""
You are an Air Pollution Knowledge Graph assistant.

Answer the user's question using ONLY the retrieved
knowledge graph data below.

USER QUESTION:
{user_question}

RETRIEVED KNOWLEDGE GRAPH DATA:
{json.dumps(graph_data, indent=2, default=str)}

INSTRUCTIONS:

1. Give a clear and understandable answer.
2. Use actual values from the retrieved data.
3. Do not invent missing information.
4. Do not create additional statistics.
5. Explain comparisons clearly.
6. For daily and monthly trends, summarize the available results.
7. If the data contains an error or no results, explain that.
8. Mention the location names accurately.
9. Do not claim that a trend is improving or worsening
   unless the retrieved values support that conclusion.
10. Do not make health claims beyond the supplied categories.

Provide a concise, professional answer.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text


# ==========================================
# 5. MAIN APPLICATION
# ==========================================

def main():

    print("\n========================================")
    print(" AIR POLLUTION KNOWLEDGE GRAPH ASSISTANT")
    print("========================================")

    print("\nAsk questions about air pollution.")
    print("Type 'exit' to stop.")

    while True:

        user_question = input("\nYour question: ").strip()

        if user_question.lower() == "exit":

            print("Thank you for using the application!")
            break

        if not user_question:

            print("Please enter a valid question.")
            continue

        try:

            # Understand the question
            query = understand_query(user_question)

            print("\nIdentified Intent:")
            print(query)

            # Retrieve graph information
            graph_data = retrieve_graph_data(query)

            print("\nRetrieved Graph Data:")
            print(graph_data)

            if graph_data is None:

                print("\nSorry, this question is not currently supported.")
                continue

            # Handle errors without sending them to Gemini
            if isinstance(graph_data, dict) and "error" in graph_data:

                print("\nResult:", graph_data["error"])
                continue

            # Generate natural language answer
            answer = generate_answer(
                user_question,
                graph_data
            )

            print("\n========== FINAL ANSWER ==========")
            print(answer)

        except Exception as error:

            print("\nApplication Error:", error)


if __name__ == "__main__":

    main()
