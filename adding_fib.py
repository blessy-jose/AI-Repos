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


async def run_agent():
    print("1. Starting", flush=True)
    client = MultiServerMCPClient({
        "github": {
            "transport": "streamable_http",
            "url": "https://api.githubcopilot.com/mcp/",
            "headers": {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"},
        }
    })
    all_tools = await client.get_tools()
    wanted = {"get_me", "create_or_update_file"}
    tools = [t for t in all_tools if t.name in wanted]
    # OR 
    # tools = []
    # for t in all_tools:
    #   if t.name in wanted:
    #      tools.append(t)
    print(f"2. Using {len(tools)} of {len(all_tools)} tools", flush=True)

    agent = create_agent("groq:openai/gpt-oss-120b", tools)
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content":
            "Create a file with name Fibonacci.c ,to Repository blessy-jose/AI-Repos to implement the Fibonacci series"}]}
    )

    print("3. Messages:", flush=True)
    for message in result["messages"]:
        message.pretty_print()


if __name__ == "__main__":
    asyncio.run(run_agent())
