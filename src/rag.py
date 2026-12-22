import os

import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
_collection = chromadb.PersistentClient(path="data/chroma").get_collection("enterprise_slice")
_llm = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = os.environ["GROQ_MODEL"]


def retrieve(question, k=6):
    vec = _embedder.encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()
    res = _collection.query(query_embeddings=[vec], n_results=k)
    return [
        {"text": text, "doc_id": meta["doc_id"], "title": meta["title"]}
        for text, meta in zip(res["documents"][0], res["metadatas"][0])
    ]


def answer(question, k=6):
    chunks = retrieve(question, k)
    sources = "\n\n".join(f"[{i + 1}]\n{c['text']}" for i, c in enumerate(chunks))
    messages = [
        {"role": "system",
         "content": "Answer the question using ONLY the numbered sources provided. "
                    "Be complete: if the sources list several items, steps, or conditions, "
                    "include every one, with the action attached to each. "
                    "Cite sources only in the plain format [1] or [2], never any other format. "
                    "If the sources do not contain the answer, reply exactly: "
                    "NOT FOUND IN SOURCES."},
        {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"},
    ]
    resp = _llm.chat.completions.create(model=MODEL, messages=messages, temperature=0)
    return {"question": question, "answer": resp.choices[0].message.content, "sources": chunks}