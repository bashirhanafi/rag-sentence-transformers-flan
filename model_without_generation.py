from fastapi import FastAPI, Query
from PyPDF2 import PdfReader
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI()

model = SentenceTransformer("all-MiniLM-L6-v2")
chunks = []
chunk_embeddings = None

def load_pdf(file_path, chunk_size=200):
    reader = PdfReader(file_path)
    full_text = ""

    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"

    full_text = " ".join(full_text.split())

    return [full_text[i:i+chunk_size] for i in range(0, len(full_text), chunk_size)]

@app.on_event("startup")
def startup_event():
    global chunks, chunk_embeddings
    chunks = load_pdf("documents/Clark - ELECTRA PRE-TRAINING TEXT ENCODERS.pdf")
    chunk_embeddings = model.encode(chunks)
    print(f"PDF Loaded: {len(chunks)} chunks, embeddings ready.")

@app.get("/ask")
def ask_question(q: str = Query(..., description="Your question")):
    query_embedding = model.encode(q).reshape(1, -1)
    sim = cosine_similarity(query_embedding, chunk_embeddings)[0]

    top_indices = np.argsort(sim)[::-1][:3]
    combined_text = " ".join(chunks[i] for i in top_indices)

    return {
        "query": q,
        "combined_best_chunks": combined_text,
        "top_chunks": [
            {
                "chunk": chunks[i],
                "similarity_score": float(sim[i])
            }
            for i in top_indices
        ]
    }
