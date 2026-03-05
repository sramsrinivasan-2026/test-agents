import asyncio
import os
from app.agent import app

async def main():
    print("Verifying NL2SQL Agent...")
    
    # query = "What are the top 3 names in 2000 from bigquery-public-data.usa_names.usa_1910_2013?"
    # Simplified query to ensure it's easy to process
    query = "List the top 3 most popular names in the year 2000 from the table `bigquery-public-data.usa_names.usa_1910_2013`."
    
    print(f"Query: {query}")
    try:
        # The agent.process method signature might vary based on ADK version, 
        # but typically it takes the user input.
        # Check if we need to pass strict mocking for tests, but here we want real execution.
        
        # We need to ensure the event loop is handled correctly if app.process is async
        response = await app.process(query)
        
        print("\nResponse:")
        print(response)
        
        if "Jacob" in str(response) or "Emily" in str(response) or "Michael" in str(response) or "Christopher" in str(response):
             print("\nSUCCESS: Found expected names in response.")
        else:
             print("\nWARNING: Did not find expected names (Jacob, Emily, Michael, Matthew, etc) in response. Please check output.")

    except Exception as e:
        print(f"\nERROR: {e}")

if __name__ == "__main__":
    asyncio.run(main())
