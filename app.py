
import os
import pandas as pd
import streamlit as st

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Air Pollution of fukushima ",
    page_icon="🇯🇵",
    layout="wide",
)

# ============================================================
# 2. API CONFIGURATION
# ============================================================

try:
    cloud_api_key = st.secrets.get("AQ")
    if cloud_api_key:
        os.environ["AQ"] = cloud_api_key
except Exception:
    pass

from api import understand_query, retrieve_graph_data, generate_answer
from knowledge_graph import df
from query_engine import G


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def get_location_averages(dataframe):
    return (
        dataframe
        .drop(columns=["TimeStamp"])
        .mean(numeric_only=True)
        .sort_values(ascending=False)
    )


def get_dataset_summary(dataframe):
    locations = list(dataframe.columns[1:])
    total_locations = len(locations)
    total_records = len(dataframe)

    timestamps = pd.to_datetime(dataframe["TimeStamp"])

    return (
        locations,
        total_locations,
        total_records,
        total_locations * total_records,
        timestamps.min().date(),
        timestamps.max().date(),
    )


def correct_common_intents(question, query):
    """Correct common Gemini intent classification mistakes."""

    if not isinstance(query, dict):
        query = {}

    text = question.lower()

    if "highest average" in text or "highest mean" in text:
        query["intent"] = "highest_average"

    elif "lowest average" in text or "lowest mean" in text:
        query["intent"] = "lowest_average"

    elif (
        "highest individual" in text
        or "highest single reading" in text
        or "highest individual reading" in text
    ):
        query["intent"] = "highest_reading"

    elif (
        "lowest individual" in text
        or "lowest single reading" in text
        or "lowest individual reading" in text
    ):
        query["intent"] = "lowest_reading"

    return query


def answer_question(question):
    """Complete natural-language question-answering workflow."""

    query = understand_query(question)
    query = correct_common_intents(question, query)

    graph_data = retrieve_graph_data(query)

    if graph_data is None:
        return None, query, None

    if isinstance(graph_data, dict) and graph_data.get("error"):
        return None, query, graph_data

    answer = generate_answer(question, graph_data)

    return answer, query, graph_data


def load_example_question():
    selected = st.session_state.get("question_example")

    st.session_state["question_input"] = (
        "" if selected == "Choose an example..." else selected
    )


# ============================================================
# 4. HEADER
# ============================================================

st.title("🇯🇵 Air Pollution data of Fukushima, japan")

st.markdown(
    """
    **Explore air-pollution measurements using natural language.**

    Ask a question and let Gemini interpret it, retrieve information
    from the Knowledge Graph, and explain the result.

    `Python` · `Pandas` · `NetworkX` · `Google Gemini` · `Streamlit`
    """
)

st.divider()


# ============================================================
# 5. ASK THE KNOWLEDGE GRAPH — MAIN FEATURE
# ============================================================

st.header("🤖 Ask the Knowledge Graph")

st.write(
    "Ask questions about locations, recorded values, comparisons, "
    "AQI categories, and trends."
)

example_questions = [
    "Which location has the highest average AQI?",
    "Which location has the lowest average AQI?",
    "Which location recorded the highest individual AQI?",
    "Which location recorded the lowest individual AQI?",
    "Which locations have an average AQI above 5?",
    "Show the daily trend for 114 Fujii Shimogumi, Hanyu City.",
    "Show the monthly trend for 114 Fujii Shimogumi, Hanyu City.",
    "Compare the average AQI of 1-16 Higashimachi, Iruma City and Tsukisamu Chuodori 7-chome,Toyohira Ward, Sapporo.",
    "What was the AQI at 1-16 Higashimachi, Iruma City on 2018-01-01?",
    "Show me the daily AQI trend for 1-16 Higashimachi, Iruma City.",
    "Show me the monthly AQI trend for 114 Fujii Shimogumi, Hanyu City.",
    "Find locations with average AQI above 5."
]

if "question_input" not in st.session_state:
    st.session_state["question_input"] = ""

with st.container(border=True):

    st.markdown("**Try an example question**")

    st.selectbox(
        "Question examples",
        ["Choose an example..."] + example_questions,
        label_visibility="collapsed",
        key="question_example",
        on_change=load_example_question,
    )

    with st.form("ask_knowledge_graph_form"):

        question = st.text_area(
            "Your question",
            key="question_input",
            height=100,
            placeholder="Example: Which location has the highest average AQI?",
        )

        ask_button = st.form_submit_button(
            "🔍 Ask Gemini",
            type="primary",
            width="stretch",
        )

    if ask_button:

        if not question.strip():

            st.warning("Please enter a question first.")

        else:

            try:

                with st.spinner("🧠 Understanding your question..."):

                    query = understand_query(question)
                    query = correct_common_intents(question, query)

                with st.spinner("🔎 Searching the Knowledge Graph..."):

                    graph_data = retrieve_graph_data(query)

                # Show debugging information
                with st.expander(
                    "View query interpretation and retrieved graph data",
                    expanded=(graph_data is None),
                ):

                    st.markdown("**Detected intent**")
                    st.json(query)

                    st.markdown("**Retrieved graph data**")
                    st.json(graph_data)

                if graph_data is None:

                    st.warning(
                        "No matching graph information was returned. "
                        "Check the detected intent above."
                    )

                elif (
                    isinstance(graph_data, dict)
                    and graph_data.get("error")
                ):

                    st.warning(graph_data["error"])

                else:

                    with st.spinner("🤖 Gemini is generating your answer..."):

                        answer = generate_answer(question, graph_data)

                    if answer and answer.strip():

                        st.success("Answer generated successfully")

                        st.subheader("💡 AI Answer")

                        st.markdown(answer)

                    else:

                        st.warning("Gemini returned an empty answer.")

            except Exception as error:

                st.error("Something went wrong while processing your question.")
                st.exception(error)


st.divider()


# ============================================================
# 6. DATASET OVERVIEW
# ============================================================

st.header("📊 Dataset Overview")

(
    locations,
    total_locations,
    total_records,
    total_observations,
    start_date,
    end_date,
) = get_dataset_summary(df)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Locations", total_locations)

with col2:
    st.metric("Time records", total_records)

with col3:
    st.metric("Observations", total_observations)

with col4:
    st.metric("Knowledge graph nodes", G.number_of_nodes())

st.info(f"Dataset coverage: {start_date} to {end_date}")

st.caption(
    f"Knowledge graph relationships: {G.number_of_edges():,}"
)

st.divider()


# ============================================================
# 7. LOCATION-WISE ANALYSIS
# ============================================================

st.header("📍 Location-wise Average Analysis")

location_averages = get_location_averages(df)

chart_col, table_col = st.columns([1.2, 1])

with chart_col:

    st.subheader("Average recorded value")

    st.bar_chart(
        location_averages,
        horizontal=True,
        width="stretch",
    )

with table_col:

    st.subheader("Location statistics")

    display_data = (
        location_averages
        .rename("Average recorded value")
        .reset_index()
    )

    display_data.columns = [
        "Location",
        "Average recorded value",
    ]

    st.dataframe(
        display_data,
        width="stretch",
        hide_index=True,
    )


st.divider()


# ============================================================
# 8. LOCATION TREND ANALYSIS
# ============================================================

st.header("📈 Explore Location Trends")

selected_location = st.selectbox(
    "Select a location",
    locations,
)

trend_data = df[
    ["TimeStamp", selected_location]
].copy()

trend_data["TimeStamp"] = pd.to_datetime(
    trend_data["TimeStamp"]
)

trend_data = trend_data.set_index("TimeStamp")

st.line_chart(
    trend_data,
    width="stretch",
)

st.subheader("Selected location statistics")

stat1, stat2, stat3 = st.columns(3)

with stat1:
    st.metric(
        "Average recorded value",
        f"{df[selected_location].mean():.2f}",
    )

with stat2:
    st.metric(
        "Minimum recorded value",
        f"{df[selected_location].min():.2f}",
    )

with stat3:
    st.metric(
        "Maximum recorded value",
        f"{df[selected_location].max():.2f}",
    )


st.divider()


# ============================================================
# 9. DATASET PREVIEW
# ============================================================

with st.expander("📁 View original dataset"):

    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
    )


# ============================================================
# 10. ABOUT THE PROJECT
# ============================================================

st.divider()

st.header("About the Project")

st.markdown(
    """
    **LLM for Air Pollution Knowledge Graphs**

    This project combines Knowledge Graphs and Large Language Models
    to support natural-language exploration of structured data.

    ### How it works

    1. User submits a natural-language question.
    2. Gemini identifies the intent and relevant parameters.
    3. Python retrieves matching information from the Knowledge Graph.
    4. Gemini generates an explanation using retrieved information.

    ### Key features

    - Knowledge graph construction using NetworkX
    - Natural-language query interpretation
    - Graph-based information retrieval
    - AI-generated explanations
    - Location-wise statistical analysis
    - Time-series trend exploration
    - Interactive Streamlit dashboard

    ### Technology stack

    Python · Pandas · NetworkX · Google Gemini API · Streamlit
    """
)

st.caption(
    "Note: Displayed measurements and classifications reflect the supplied "
    "dataset and implemented category rules. They are not verified live "
    "air-quality measurements."
)

st.caption("Developed as an AI and Knowledge Graph project.")
