import streamlit as st
import pandas as pd
import sqlite3
import requests
import io
from sqlalchemy import create_engine, text
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain.agents import create_sql_agent
from langchain_google_generativeai import ChatGoogleGenerativeAI
import os
import re # Import regex for advanced cleaning

# --- Configuration ---
# 1. SET YOUR GOOGLE API KEY HERE
# Get one from Google AI Studio: https://aistudio.google.com/app/apikey
# IMPORTANT: Replace "YOUR_API_KEY_HERE" with your actual key
os.environ["GOOGLE_API_KEY"] = "YOUR_API_KEY_HERE"

# 2. CONFIGURE YOUR DATASETS
# These are the "Resource API" CSV links from data.gov.in
CLIMATE_DATA_URL = "https://data.gov.in/files/ogdpv2dms/s3fs-public/Annual_Rainfall_Summary_State-wise_1901_to_2020_0.csv"
CLIMATE_DATA_SOURCE_NAME = "Annual Rainfall Summary State-wise (1901-2020)"

AGRI_DATA_URL = "https://data.gov.in/files/ogdpv2dms/s3fs-public/District-wise%2CSeason-wise%2CCrop-wise_Production_Data_for_5_years_0.csv"
AGRI_DATA_SOURCE_NAME = "District-wise, Season-wise, Crop-wise Production Data"

DB_NAME = "samarth.db"
DB_URI = f"sqlite:///{DB_NAME}"

def clean_column_name(col_name):
    """Utility function to clean column names for SQL compatibility."""
    # Remove special characters, spaces, and replace with underscores
    col_name = col_name.strip()
    col_name = re.sub(r'\s+', '_', col_name) # Replace spaces with underscores
    col_name = re.sub(r'[^0-9a-zA-Z_]', '', col_name) # Remove non-alphanumeric (except underscore)
    if not col_name:
        col_name = "unnamed_col"
    return col_name

# --- Phase 1: Data Loader (ETL) ---
@st.cache_resource
def load_data():
    """
    Fetches live data from data.gov.in and loads it into a local SQLite DB.
    This function is cached by Streamlit to only run once per session.
    """
    st.toast(f"Initializing Project Samarth... fetching live data...")
    
    # Create SQLite connection
    conn = sqlite3.connect(DB_NAME)
    
    # 1. Load Climate Data
    try:
        r_climate = requests.get(CLIMATE_DATA_URL).content
        # Read CSV and clean column names (remove spaces, special chars for SQL)
        df_climate = pd.read_csv(io.StringIO(r_climate.decode('utf-8')))
        df_climate.columns = [clean_column_name(col) for col in df_climate.columns]
        df_climate.to_sql("climate_rainfall", conn, if_exists="replace", index=False)
        st.toast("Loaded Climate Data")
    except Exception as e:
        st.error(f"Failed to load climate data from {CLIMATE_DATA_URL}. Error: {e}")

    # 2. Load Agriculture Data
    try:
        r_agri = requests.get(AGRI_DATA_URL).content
        df_agri = pd.read_csv(io.StringIO(r_agri.decode('utf-8')))
        # Clean column names for SQL
        df_agri.columns = [clean_column_name(col) for col in df_agri.columns]
        df_agri.to_sql("agriculture_production", conn, if_exists="replace", index=False)
        st.toast("Loaded Agriculture Data")
    except Exception as e:
        st.error(f"Failed to load agriculture data from {AGRI_DATA_URL}. Error: {e}")

    # 3. Create a metadata table for Traceability
    meta_df = pd.DataFrame({
        "table_name": ["climate_rainfall", "agriculture_production"],
        "source_name": [CLIMATE_DATA_SOURCE_NAME, AGRI_DATA_SOURCE_NAME],
        "source_url": [CLIMATE_DATA_URL, AGRI_DATA_URL]
    })
    meta_df.to_sql("data_sources", conn, if_exists="replace", index=False)
    
    conn.close()
    st.toast("Database ready. Welcome to Samarth!")
    
    # Initialize SQLDatabase utility
    return SQLDatabase.from_uri(DB_URI)

# --- Phase 2: The Intelligent Q&A System ---

def setup_agent(_db):
    """Initializes the LangChain SQL Agent."""
    
    # Check if API key is set
    if not os.environ.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY") == "YOUR_API_KEY_HERE":
        st.error("GOOGLE_API_KEY not set. Please get an API key from Google AI Studio and add it to the 'app.py' script on line 13.")
        st.stop()
        
    llm = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0, convert_system_message_to_human=True)
    
    # This prompt template is the "secret sauce".
    # It forces the AI to follow your rules for Accuracy & Traceability.
    SYSTEM_PROMPT = """
    You are an expert data analyst assistant named 'Samarth'. You answer questions about India's agriculture and climate.
    You have access to a SQLite database with the following tables:
    
    1. `climate_rainfall`: Contains state-wise annual rainfall data. Columns: {climate_cols}
    2. `agriculture_production`: Contains district-wise, crop-wise production data. Columns: {agri_cols}
    3. `data_sources`: Contains the metadata (source name, URL) for the data tables. Columns: {meta_cols}

    **YOUR RULES (Follow these strictly):**
    1.  You MUST query the database to answer the user's question. Do not make up data.
    2.  For any complex question (e.g., comparing crops and rainfall), you must break it down, query *both* tables, and then synthesize the results.
    3.  **ACCURACY & TRACEABILITY (CRITICAL):** For EVERY data point, fact, or number in your final answer, you MUST cite its source.
        - To find the source, query the `data_sources` table.
        - **Example Format:** "The average rainfall in State_X was 1200mm (Source: {CLIMATE_DATA_SOURCE_NAME})."
    4.  If a user asks for data you don't have (e.g., "population"), clearly state that the available datasets (climate and agriculture) do not contain that information.
    5.  When querying, be mindful of column names with underscores (e.g., `State_Name`, `Production`). Pay close attention to the column lists provided above.
    6.  Think step-by-step. First, understand the question. Second, plan which tables to query. Third, write the SQL query. Fourth, execute the query and get the results. Fifth, formulate the final answer, including the source citations.
    """

    # Helper function to get column names dynamically for the prompt
    def get_table_cols(table_name):
        try:
            with create_engine(DB_URI).connect() as conn:
                result = conn.execute(text(f"PRAGMA table_info({table_name});"))
                return ", ".join([row[1] for row in result])
        except Exception:
            # Fallback in case table isn't created yet
            if table_name == "climate_rainfall": return "STATE_UT, YR, ANNUAL_RAINFALL, etc."
            if table_name == "agriculture_production": return "State_Name, District_Name, Crop_Year, Season, Crop, Production, etc."
            if table_name == "data_sources": return "table_name, source_name, source_url"
            return "Error fetching columns"

    climate_cols = get_table_cols("climate_rainfall")
    agri_cols = get_table_cols("agriculture_production")
    meta_cols = get_table_cols("data_sources")

    # Format the final system prompt
    formatted_system_prompt = SYSTEM_PROMPT.format(
        climate_cols=climate_cols,
        agri_cols=agri_cols,
        meta_cols=meta_cols,
        CLIMATE_DATA_SOURCE_NAME=CLIMATE_DATA_SOURCE_NAME
    )

    toolkit = SQLDatabaseToolkit(db=_db, llm=llm)
    
    agent_executor = create_sql_agent(
        llm=llm,
        toolkit=toolkit,
        verbose=True,  # Set to True to see the agent's thought process in your terminal (great for the video!)
        system_prefix=formatted_system_prompt,
        handle_parsing_errors=True # Makes the agent more robust
    )
    return agent_executor

# --- Chat History Download Function ---
def format_chat_history(messages):
    """Converts chat history to a downloadable string format."""
    text_output = "Project Samarth: Chat History\n"
    text_output += "="*30 + "\n\n"
    for message in messages:
        role = "User" if message["role"] == "user" else "Assistant"
        text_output += f"{role}:\n{message['content']}\n\n"
        text_output += "-"*20 + "\n"
    return text_output

# --- Main Application UI (Streamlit) ---
st.set_page_config(page_title="Project Samarth", page_icon="🇮🇳")
st.title("🇮🇳 Project Samarth Q&A")
st.caption(f"An intelligent assistant for India's climate and agriculture data. Powered by data.gov.in.")

# Initialize the agent and database
db = load_data()
agent = setup_agent(db)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar for Download ---
st.sidebar.title("Export Chat")
st.sidebar.download_button(
    label="Download Chat History",
    data=format_chat_history(st.session_state.messages),
    file_name="samarth_chat_history.txt",
    mime="text/plain"
)

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept user input
if prompt := st.chat_input("Compare rainfall in Gujarat and Maharashtra for 2020..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get assistant response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing data and generating response..."):
            try:
                # The agent.invoke() call is where the magic happens
                # We pass the prompt in a dictionary as expected by the agent
                response = agent.invoke({"input": prompt})
                response_content = response["output"]
            except Exception as e:
                response_content = f"An error occurred: {e}. Please check your API key and data URLs."

        st.markdown(response_content)
    
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response_content})