# USER_AGENT is a label the web loader sends when it downloads a page, and it has to be set before langchain_community 
# is imported. load_dotenv reads your .env file, and the script stops with a clear message if GROQ_API_KEY is missing. 
# LLM_MODEL holds the Groq model name.

# LANGSMITH_API_KEY=lsv2_pt_XXXXXXXXXXXXXXXXXXXXXX
# LANGSMITH_TRACING=true
# LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com
# LANGSMITH_AGENT_ID=mar-thoma
# LANGSMITH_AGENT_ENVIRONMENT=local
#Install LangSmith skills from https://github.com/langchain-ai/langsmith-skills and use the langsmith-trace skill 
# to add tracing to this agent. Set LANGSMITH_ENDPOINT to https://aws.api.smith.langchain.com. Set LANGSMITH_AGENT_ID 
# to mar-thoma and LANGSMITH_AGENT_ENVIRONMENT to local.

import os
os.environ["USER_AGENT"] = "my-rag-app"   # must be set before langchain_community loads
import re
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.document_loaders import WebBaseLoader
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(Path(__file__).parent / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise SystemExit("GROQ_API_KEY not found in .env")

LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# ---------- 1. Knowledge base (Chroma, local embeddings) ----------
# A collection is the database table that holds your text chunks. DefaultEmbeddingFunction is a 
# small model that runs on your computer and turns text into numbers (vectors), so Groq doesn't 
# need to provide embeddings.

embed_fn = embedding_functions.DefaultEmbeddingFunction()
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="Mar_lab_documents", embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"})

# This loads the web page only the first time. On later runs the collection already has data, so loading is skipped.
# When it does load, it follows these steps:
# WebBaseLoader downloads the history page.
# re.sub(...) collapses the many blank lines left by the site's menus.
# The splitter cuts the text into chunks of about 1,000 characters, overlapping by 200 so sentences aren't cut off between chunks.
# The filter drops chunks under 150 characters, which are mostly menu scraps.
# upsert stores each chunk with an ID, its text and its metadata. Chroma embeds the text automatically.

if collection.count() == 0:   # only load the web page the first time
    docs = WebBaseLoader(web_paths=["https://marthoma.in/history/"]).load()
    for d in docs:
        d.page_content = re.sub(r"\s*\n\s*", "\n", d.page_content)
    splits = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200).split_documents(docs)
    splits = [d for d in splits if len(d.page_content.strip()) > 150]
    if not splits:
        raise SystemExit("No chunks to store. Check the loader and filter.")
    
    # This gives every chunk a unique ID. If splits has 19 chunks, you get ["0", "1", "2", ..., "18"]. 
    # Chroma needs each ID to be a string, which is why str(i) is used. upsert means "insert, or replace "
    # "if the ID already exists", so re-running won't create duplicates.

    # splits holds LangChain Document objects, and each one has the text in .page_content. This pulls out just 
    # the text of each chunk, because Chroma only accepts plain strings. 
    # Chroma then turns each text into a vector automatically.

    # Metadata is extra information attached to each chunk, such as:
    # {'source': 'https://marthoma.in/history/', 'title': 'History -----

    collection.upsert(
        ids=[str(i) for i in range(len(splits))],
        documents=[d.page_content for d in splits],
        metadatas=[{k: v for k, v in d.metadata.items()
                    if isinstance(v, (str, int, float, bool))} for d in splits],
    )
    print(f"Stored {len(splits)} chunks.")


# ---------- 2. Shared model ----------
def make_llm(max_tokens):
    return ChatGroq(model=LLM_MODEL, max_tokens=max_tokens,
                    reasoning_effort="low")


# ---------- 3. Specialist agent #1: Researcher ----------
# A small helper that creates a Groq chat model. Each agent gets its own token limit, and low reasoning 
# effort keeps the use of Groq's free allowance down.
@tool
def retrieve_context(query: str) -> str:
    """Search the Mar Thoma Church knowledge base."""
    res = collection.query(query_texts=[query], n_results=2)
    return "\n\n".join(res["documents"][0]) or "No information found."

# @tool turns a Python function into something an agent can call. 
# This one searches Chroma and returns the 2 chunks closest in meaning to the question.
researcher = create_agent(
    make_llm(400),
    [retrieve_context],
    system_prompt=("You are a research agent. Use retrieve_context to find "
                   "facts. Reply with a short bullet list of facts only. "
                   "If nothing relevant is found, say so."),
)

# ---------- 4. Specialist agent #2: Writer (no tools) ----------
# The writer has no tools (the empty list). Its only job is to turn a list of facts into a short, friendly answer.
writer = create_agent(
    make_llm(300),
    [],
    system_prompt=("You are a writing agent. Turn the given facts into a clear, "
                   "friendly answer in 3-4 sentences. Use only the facts given."),
)


# ---------- 5. Wrap each specialist as a tool for the supervisor ----------
def run_agent(agent, text):
    result = agent.invoke({"messages": [{"role": "user", "content": text}]})
    return result["messages"][-1].content or "No answer produced."


# This is the key idea. An agent can only call tools, so each specialist is wrapped in a tool. r
# un_agent sends a message to the specialist and returns the text of its final reply. 
# The print shows which agent was called.
@tool
def ask_researcher(question: str) -> str:
    """Find facts about the Mar Thoma Church. Pass the user's question."""
    print("  [supervisor -> researcher]")
    return run_agent(researcher, question)


@tool
def ask_writer(facts: str) -> str:
    """Write a polished answer from a list of facts."""
    print("  [supervisor -> writer]")
    return run_agent(writer, facts)


# ---------- 6. Supervisor ----------
supervisor = create_agent(
    make_llm(500),
    [ask_researcher, ask_writer],
    system_prompt=("You coordinate two helpers. For every question: first call "
                   "ask_researcher to get facts, then call ask_writer with those "
                   "facts, then return the writer's answer to the user. "
                   "If the researcher finds nothing, say you don't know."),
)

# ---------- 7. Chat loop ----------
# You ask: "Who founded the Mar Thoma Church?"
# The supervisor decides to call ask_researcher.
# The researcher calls retrieve_context, which searches Chroma and returns 2 chunks. It then writes bullet-point facts.
# The supervisor calls ask_writer with those facts.
# The writer produces a short answer, and the supervisor passes it to you.

print("Multi-agent assistant ready.")
while True:
    text = input("\nAsk a question (type 'bye' to exit): ")
    if text.strip().lower() == "bye":
        print("Goodbye!")
        break
    if not text.strip():
        continue
    try:
        result = supervisor.invoke(
            {"messages": [{"role": "user", "content": text}]})
        print("\n" + result["messages"][-1].content)
    except Exception as e:
        print(f"Error: {e}")

from datetime import datetime, timedelta, timezone
import json
import pandas as pd
from langsmith import Client

runs = Client().list_runs(
    project_name="mar-thoma-local",
    start_time=datetime.now(timezone.utc) - timedelta(days=1),
)

rows = []
for run in runs:
    row = run.model_dump(mode="json")
    rows.append({
        k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
        for k, v in row.items()
    })

pd.DataFrame(rows).to_excel("runs.xlsx", index=False)