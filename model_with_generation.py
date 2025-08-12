from fastapi import FastAPI, Query
from PyPDF2 import PdfReader
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline

app = FastAPI()

retriever_model = SentenceTransformer("all-MiniLM-L6-v2")
generator = pipeline("text2text-generation", model="google/flan-t5-small")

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
    chunk_embeddings = retriever_model.encode(chunks)
    print(f"PDF Loaded: {len(chunks)} chunks, embeddings ready.")


@app.get("/ask")
def ask_question(q: str = Query(..., description="Your question")):
    query_embedding = retriever_model.encode(q).reshape(1, -1)
    sim = cosine_similarity(query_embedding, chunk_embeddings)[0]

    top_indices = np.argsort(sim)[-3:][::-1]
    combined_chunks = "\n".join([chunks[i] for i in top_indices])

    prompt = f"""
    You are an AI assistant that answers questions based only on the provided context.
    Answer concisely, clearly, and accurately.
    
    Context:
    {combined_chunks}

    Question:
    {q}

    Answer:
    """

    generated = generator(prompt, max_length=300, num_return_sequences=1)

    return {
        "query": q,
        "best_chunks": [chunks[i] for i in top_indices],
        "similarity_scores": [float(sim[i]) for i in top_indices],
        "generated_answer": generated[0]["generated_text"].strip()
    }
