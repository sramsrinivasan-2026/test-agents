import os
import json
import pandas as pd
import vertexai
import uuid
from dotenv import load_dotenv
from datetime import datetime
from google.cloud import aiplatform
import google.auth
import asyncio
import re

# Load environment variables from .env.sriram-argolis file if it exists
load_dotenv(".env.sriram-argolis")

# Import agent engine 
from app.agent_engine_app import agent_engine

# ---------------------------------------------------------
# 1. Configure Workspace & Initialize Vertex AI
# ---------------------------------------------------------
# Use environment variables if set, otherwise try to auto-detect
PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT")
if not PROJECT_ID:
    try:
        # This attempts to auto-detect your project from your local gcloud login
        _, PROJECT_ID = google.auth.default()
    except Exception:
        PROJECT_ID = "fabled-gist-488700-e4"

LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
EXPERIMENT_NAME = os.getenv("VERTEX_EXPERIMENT_NAME", "nl2sql-metrics-tracking")

print(f"🔧 Configuring Workspace:")
print(f"   Project ID: {PROJECT_ID}")
print(f"   Location: {LOCATION}")

# ---------------------------------------------------------
# 2. Initialize Vertex AI and set the Experiment workspace
# ---------------------------------------------------------

vertexai.init(
    project=PROJECT_ID,
    location=LOCATION,
    experiment=EXPERIMENT_NAME
)
print(f"✅ Vertex AI initialized. Tracking runs under experiment: {EXPERIMENT_NAME}")

# ---------------------------------------------------------
# 3. Load Golden Dataset
# ---------------------------------------------------------

file_path = os.path.join(os.path.dirname(__file__), "evalsets", "golden_dataset.json")

with open(file_path, "r") as f:
    dataset_records = json.load(f)

eval_dataset = pd.DataFrame(dataset_records)
print(f"✅ Loaded {len(eval_dataset)} test cases from {file_path}")

# ---------------------------------------------------------
# 4. Generate Predictions from NL2SQL Agent
# ---------------------------------------------------------
print("🤖 Running agent to fetch result sets...")

def get_agent_response(prompt_text):
    async def fetch_response():
        final_text = ""
        try:
            events = agent_engine.async_stream_query(
                user_id="evaluator", 
                message=prompt_text
            )
            
            async for chunk in events:
                # The chunks are coming back as dictionaries!
                if isinstance(chunk, dict) and "content" in chunk:
                    parts = chunk["content"].get("parts", [])
                    for part in parts:
                        # Extract the final conversational text
                        if "text" in part:
                            final_text += part["text"]
                            
            return final_text.strip()
            
        except Exception as e:
            print(f"Warning: Agent failed on prompt '{prompt_text}'. Error: {e}")
            return None

    return asyncio.run(fetch_response())

eval_dataset["agent_output"] = eval_dataset["question"].apply(get_agent_response)

# ---------------------------------------------------------
# 5. Custom Metric Calculation: Result Set Match
# ---------------------------------------------------------
def check_match(row):
    agent_output = str(row["agent_output"]).strip()
    golden = str(row["golden_response"]).strip()
    
    # 1. First, check for an exact text match
    if agent_output == golden:
        return 1
    return 0

# Apply the match check to every row
eval_dataset["is_match"] = eval_dataset.apply(check_match, axis=1)

# Calculate the custom accuracy formula
total_queries = len(eval_dataset)
matching_queries = eval_dataset["is_match"].sum()
accuracy_score = matching_queries / total_queries if total_queries > 0 else 0

print(f"\n📊 Custom Evaluation Results:")
print(f"   Total Queries: {total_queries}")
print(f"   Matching Result Sets: {matching_queries}")
print(f"   Accuracy Score: {accuracy_score:.2%}")

# ---------------------------------------------------------
# 6. Log to Vertex AI Experiments
# ---------------------------------------------------------
print("\n📈 Logging custom metric to Vertex AI Experiments...")

GCS_BUCKET = os.environ.get("EVAL_RESULTS_GCS_BUCKET", "gs://fabled-gist-488700-e4-eval-results")

# Create a dynamic run name with a timestamp to track history!
timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
dynamic_run_name = f"nl2sql-accuracy-run-{timestamp}"

# Start a tracking run
with aiplatform.start_run(dynamic_run_name) as run:
    
    # 1. Log your custom accuracy metric
    aiplatform.log_metrics({"accuracy_score": accuracy_score})
    
    # 2. Save the DataFrame directly to Google Cloud Storage!
    gcs_csv_uri = f"{GCS_BUCKET}/eval_results/run_{timestamp}.csv"
    eval_dataset.to_csv(gcs_csv_uri, index=False)
    
    # 3. Log the GCS file as an Artifact in Vertex AI 
    dataset_artifact = aiplatform.Artifact.create(
        schema_title="system.Dataset",
        display_name="accuracy_result_set", 
        uri=gcs_csv_uri, 
        description=f"Full evaluation dataset uploaded to {gcs_csv_uri}"
    )
    
    # 4. Link the artifact and dataset size to this specific run
    aiplatform.log_params({
        "dataset_size": total_queries,
        "results_artifact_id": dataset_artifact.resource_name
    })
    
    print(f"\n✅ Success! Run '{dynamic_run_name}' logged under experiment: {EXPERIMENT_NAME}")
    print(f"📁 Dataset successfully uploaded to GCS: {gcs_csv_uri}")
    print(f"🔗 Artifact registered in Vertex AI as '{dataset_artifact.display_name}'")