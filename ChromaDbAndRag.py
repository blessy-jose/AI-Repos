import os
os.environ["USER_AGENT"] = "my-rag-app"   # must be set before langchain_community loads
import re
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(Path(__file__).parent / ".env")

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise SystemExit("GROQ_API_KEY not found in .env")

# Groq is used for answering. Embeddings are computed locally by Chroma.
llm = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# https://marthoma.in/history/
loader = WebBaseLoader(web_paths=["https://marthoma.in/history/"])
docs = loader.load()
print("Loaded characters:", sum(len(d.page_content) for d in docs))

# Collapse the many blank lines left by the page's menus
for d in docs:
    d.page_content = re.sub(r"\s*\n\s*", "\n", d.page_content)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)
print("Chunks before filter:", len(splits))

# Drop very short chunks (mostly menu scraps)
splits = [d for d in splits if len(d.page_content.strip()) > 150]
print("Chunks after filter:", len(splits))
if not splits:
    raise SystemExit("No chunks to store. Check the loader and filter.")

embed_fn = embedding_functions.DefaultEmbeddingFunction()

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="lab_documents",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"},
)

# Chroma embeds the documents for you; upsert is safe to re-run
collection.upsert(
    ids=[str(i) for i in range(len(splits))],
    documents=[d.page_content for d in splits],
    metadatas=[{k: v for k, v in d.metadata.items()
                if isinstance(v, (str, int, float, bool))} for d in splits],
)
print("Data added successfully!")

#r = collection.query(query_texts=["When did St.Thomas arrive India?"], n_results=2)
#print(r["documents"][0])


def answer(question, n=3):
    res = collection.query(query_texts=[question], n_results=n)
    context = "\n\n".join(res["documents"][0])
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=400,
        messages=[
            {"role": "system",
             "content": "Answer using only the context. If it isn't there, say so."},
            {"role": "user",
             "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content


while True:
    text = input("Enter a string (type 'bye' to exit): ")
    if text.strip().lower() == "bye":
        print("Goodbye!")
        break
    
    print(f"You entered: {text}")
    print(answer(text))

