import asyncio
import os
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from dotenv import load_dotenv
load_dotenv()

# GIT-HUB Tools
# Task	Tools
# Your profile	get_me
# Repositories	search_repositories, create_repository, fork_repository
# Files	get_file_contents, create_or_update_file, push_files
# Branches and commits	list_branches, create_branch, list_commits
# Issues	list_issues, search_issues
# Pull requests	list_pull_requests, create_pull_request, merge_pull_request
# Code search	search_code

# There's no fixed MCP port. The protocol doesn't define one, and 
# the server you write decides it. With Python's FastMCP, 8000 is 
# the default for HTTP

async def run_agent():
    print("1. Starting", flush=True)
    client = MultiServerMCPClient({
        "BlessysTerminalExecutor": {
            "transport": "http",
            "url":"http://127.0.0.1:8000/mcp"
            
        }
    })
    
    tools = await client.get_tools()
    #print (tools)
    agent = create_agent("groq:openai/gpt-oss-120b", tools)
    response = await agent.ainvoke( {"messages": [{"role": "user", "content":
            "List all the files in the current dir"}]}
    )

    print(response["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(run_agent())