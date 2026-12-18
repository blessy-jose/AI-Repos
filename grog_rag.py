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

# https://marthoma.in/history/
loader = WebBaseLoader(web_paths=["https://marthoma.in/history/"])
docs = loader.load()
#byeprint("Loaded characters:", sum(len(d.page_content) for d in docs))

# Collapse the many blank lines left by the page's menus
for d in docs:
    d.page_content = re.sub(r"\s*\n\s*", "\n", d.page_content)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# Drop very short chunks (mostly menu scraps)
splits = [d for d in splits if len(d.page_content.strip()) > 150]
#print("Chunks after filter:", len(splits))
if not splits:
    raise SystemExit("No chunks to store. Check the loader and filter.")

# Embeddings are computed locally by Chroma, so no embedding API key is needed
embed_fn = embedding_functions.DefaultEmbeddingFunction()

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="lab_documents",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"},
)

# upsert is safe to re-run
collection.upsert(
    ids=[str(i) for i in range(len(splits))],
    documents=[d.page_content for d in splits],
    metadatas=[{k: v for k, v in d.metadata.items()
                if isinstance(v, (str, int, float, bool))} for d in splits],
)
print("Data added successfully!")


@tool
def retrieve_context(query: str) -> str:
    """Search for info related to the Mar Thoma Church."""
    try:
        results = collection.query(query_texts=[query], n_results=3)
        content = "\n\n".join(results["documents"][0])
        return content or f"No information found for '{query}'."
    except Exception as e:
        print(f"Error in retrieve_context: {e}")
        return f"Error retrieving information for '{query}'. Please try again."


# Groq chat model through LangChain (uses GROQ_API_KEY from the environment)
llm = ChatGroq(model=LLM_MODEL, max_tokens=500, reasoning_effort="low")
agent_executor = create_agent(
    llm,
    [retrieve_context],
    system_prompt="Answer using the retrieve_context tool. "
                  "If the answer isn't in the results, say so.",
)

# One question first
input_message = "Who founded the Mar Thoma Church?"
for event in agent_executor.stream(
    {"messages": [{"role": "user", "content": input_message}]},
    stream_mode="values",
):
    event["messages"][-1].pretty_print()

# Then keep chatting until the user types "bye"
while True:
    text = input("\nAsk a question (type 'bye' to exit): ")
    if text.strip().lower() == "bye":
        print("Goodbye!")
        break
    if not text.strip():
        continue
    try:
        result = agent_executor.invoke(
            {"messages": [{"role": "user", "content": text}]})
        print(result["messages"][-1].content)
    except Exception as e:
        print(f"Error: {e}")