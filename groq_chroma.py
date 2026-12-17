import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).parent / ".env")

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise SystemExit("GROQ_API_KEY not found in .env")

# Groq is used for answering. Embeddings are computed locally by Chroma.
llm = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

embed_fn = embedding_functions.DefaultEmbeddingFunction()

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="lab_documents",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"},
)

documents = [
    "The Eiffel Tower is located in Paris.",
    "The Colosseum is in Rome, Italy.",
    "The Taj Mahal is a famous monument in India.",
    "Mount Everest is the highest mountain in the world.",
    "Python is a popular programming language.",
    "LTE is better than 3G , and as good as 5G in many aspects."
]

# Chroma requires every item to have a string ID, so these are used to find, update or delete a document 
# later (as the script does with ids=["0"]).
# documents=documents is your list of 5 sentences.
# Embedding happens automatically. You never pass vectors in. Because the collection was created with an 
# embedding function, 
# Chroma turns each sentence into a vector (a list of numbers, 384 of them for the default model) and saves 
# it next to the original text. Those vectors are what make similarity search work.
# After this runs, the collection holds:
# ID	Document	Vector
# "0"	The Eiffel Tower is located in Paris.	[0.03, -0.12, ...]
# "1"	The Colosseum is in Rome, Italy.	[0.08, 0.01, ...]



# Chroma embeds the documents for you; upsert is safe to re-run
collection.upsert(ids=[str(i) for i in range(len(documents))],
                  documents=documents)
print("Data added successfully!")


def search(query_text, n=2):
    results = collection.query(query_texts=[query_text], n_results=n,
                               include=["documents", "distances"])
    print("Query:", query_text)
    print("Most Similar Result:", results["documents"][0])
    print("Distance:", results["distances"][0])
    return results["documents"][0]


#search("Where is the Eiffel Tower?")
search("What is 4G?")
# Update a document (it is re-embedded automatically)
collection.update(
    ids=["0"],
    documents=["The Eiffel Tower is one of the most visited landmarks in the world."],
)
print("Data updated successfully!")
search("Where is the Eiffel Tower?")


def answer(question):
    """RAG: retrieve with Chroma, answer with a Groq model."""
    context = "\n".join(search(question, n=2))
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=300,
        messages=[
            {"role": "system",
             "content": "Answer using only the context. If it isn't there, say so."},
            {"role": "user",
             "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content


print("\nAnswer:", answer("Which city is the Eiffel Tower in?"))