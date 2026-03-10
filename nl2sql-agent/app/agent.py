# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import google.auth
from dotenv import load_dotenv
from google.cloud import bigquery
from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

# Load environment variables from .env.sriram-argolis file if it exists
load_dotenv(".env.sriram-argolis")

# Initialize credentials and environment
# Attempt to get the current project ID from the .env file first, then environment, then default credentials
project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
if not project_id:
    try:
        _, project_id = google.auth.default()
    except Exception:
        pass

if project_id:
    os.environ["GOOGLE_CLOUD_PROJECT"] = project_id

# Set location and other configuration from environment or defaults
os.environ["GOOGLE_CLOUD_LOCATION"] = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "True")

# Initialize BigQuery client
# We initialize it globally to rely on connection pooling.
try:
    bq_client = bigquery.Client()
except Exception as e:
    print(f"Warning: Failed to initialize BigQuery client: {e}")
    bq_client = None

def query_bigquery(sql: str) -> str:
    """Executes a BigQuery Standard SQL query and returns the results as a string.
    
    Args:
        sql: The BigQuery Standard SQL query to execute.
        
    Returns:
        A string representation of the query results (first 50 rows) or an error message.
    """
    if not bq_client:
        return "Error: BigQuery client is not initialized. Check credentials."

    try:
        # Safe execution check (very basic)
        forbidden = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE", "CREATE"]
        if any(word in sql.upper() for word in forbidden):
             return "Error: execution of DML or DDL statements is not allowed."

        query_job = bq_client.query(sql)
        results = query_job.result()  # Waits for job to complete.
        
        # Convert to dataframe for nice string representation
        df = results.to_dataframe()
        
        if df.empty:
            return "Query returned no results."
            
        # Limit result size to prevent context window overflow
        return df.head(50).to_string(index=False)
        
    except Exception as e:
        return f"Error executing query: {str(e)}"

# System instruction for the agent
SYSTEM_INSTRUCTION = """You are a SQL expert and data analyst.
Your goal is to answer user questions by querying BigQuery.

Rules:
1. Translate the user's natural language question into BigQuery Standard SQL.
2. Use the `query_bigquery` tool to execute the query.
3. Analyze the results returned by the tool and provide a helpful, natural language answer.
4. If the user mentions a table but not the dataset, you can try to find it by querying `INFORMATION_SCHEMA.TABLES`.
5. Do NOT perform any DML or DDL operations (INSERT, UPDATE, DELETE, DROP, etc.).
6. Provide concise answers unless the user asks for detail.
7. Today's date is {date}.
"""

root_agent = Agent(
    name="root_agent",
    model=Gemini(
        model="gemini-2.5-flash",
    ),
    instruction=SYSTEM_INSTRUCTION.format(date=os.popen("date '+%Y-%m-%d'").read().strip()),
    tools=[query_bigquery],
)

app = App(
    root_agent=root_agent,
    name="app",
)
