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

import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

# 1. Collect every unique word from the chunks stored in Chroma
texts = collection.get(include=["documents"])["documents"]
counts = Counter(w for t in texts for w in re.findall(r"[a-z]{3,}", t.lower()))
print(f"Unique words: {len(counts)}")

# 2. Store a vector for each word in a second collection (embedded automatically)
word_col = chroma_client.get_or_create_collection(
    name="Mar_lab_words", embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"})

if word_col.count() == 0:
    all_words = list(counts)
    for i in range(0, len(all_words), 256):          # batches keep memory low
        batch = all_words[i:i + 256]
        word_col.upsert(
            ids=batch,
            documents=batch,
            metadatas=[{"count": counts[w]} for w in batch],
        )
    print(f"Stored {word_col.count()} word embeddings.")

# 3. Read all the word vectors back from Chroma
data = word_col.get(include=["embeddings", "metadatas"])
words = data["ids"]
vectors = np.array(data["embeddings"])
freq = np.array([m["count"] for m in data["metadatas"]])
print(f"Plotting {len(words)} words, {vectors.shape[1]} dimensions each")

# 4. Shrink 384 dimensions to 2 and draw every word
points = PCA(n_components=2).fit_transform(vectors)

fig, ax = plt.subplots(figsize=(22, 15))
sizes = 20 + 250 * freq / freq.max()
ax.scatter(points[:, 0], points[:, 1], s=sizes, c=np.log1p(freq),
           cmap="viridis", alpha=0.6)
for (x, y), w in zip(points, words):
    ax.annotate(w, (x, y), xytext=(2, 2), textcoords="offset points", fontsize=6)

ax.set_title(f"All {len(words)} word embeddings from ChromaDB (PCA to 2D)")
ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")
plt.tight_layout()
plt.savefig("all_word_embeddings.png", dpi=200)
plt.show()


