import asyncio
import os

from openai import AsyncOpenAI

from agents import (
    Agent,
    Runner,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from agents.mcp import MCPServerStdio

from dotenv import load_dotenv
load_dotenv()

# from smagent import facebook_mcp_server

BASE_URL = os.getenv("GEMINI_BASE_URL") 
API_KEY = os.getenv("GEMINI_API_KEY") 
MODEL_NAME = os.getenv("GEMINI_MODEL_NAME")

if not BASE_URL or not API_KEY or not MODEL_NAME:
    raise ValueError(
        "Please set GEMINI_BASE_URL, GEMINI_API_KEY, GEMINI_MODEL_NAME via env var or code."
    )


"""This example uses a custom provider for all requests by default. We do three things:
1. Create a custom client.
2. Set it as the default OpenAI client, and don't use it for tracing.
3. Set the default API as Chat Completions, as most LLM providers don't yet support Responses API.

Note that in this example, we disable tracing under the assumption that you don't have an API key
from platform.openai.com. If you do have one, you can either set the `OPENAI_API_KEY` env var
or call set_tracing_export_api_key() to set a tracing specific key.
"""

client = AsyncOpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
)
set_default_openai_client(client=client, use_for_tracing=False)
set_default_openai_api("chat_completions")
set_tracing_disabled(disabled=True)


import json
import os
from pathlib import Path


async def main():
    try:
        # Create MCP server instance using context manager
        async with MCPServerStdio(
            params={
                "command": "python",
                "args": [
                    str(Path(__file__).parent / "facebook-mcp-server" / "src" / "facebook_mcp_server" / "server.py")
                ]
            }
        ) as facebook_server:
            
            agent = Agent(
                name="Social Media Assistant",
                instructions="You are a helpful social media assistant that can help manage Facebook pages. You have access to Facebook tools for posting, commenting, and managing content.",
                model=MODEL_NAME,
                mcp_servers=[facebook_server]
            )

            print("Social Media Assistant is ready! Type 'exit' or 'quit' to stop.")
            print("-" * 50)
            
            while True:
                try:
                    user_input = input("\nCommand: ").strip()
                    
                    if user_input.lower() in ['exit', 'quit', 'bye']:
                        print("Goodbye!")
                        break
                    
                    if not user_input:
                        continue
                        
                    result = await Runner.run(agent, user_input)
                    print(f"\nResponse: {result.final_output}")
                    print("-" * 50)
                    
                except KeyboardInterrupt:
                    print("\nGoodbye!")
                    break
                except Exception as e:
                    print(f"Error processing command: {e}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())