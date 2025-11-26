
from fastapi import FastAPI, Query
from pathlib import Path
from sentence_transformers import SentenceTransformer, util
import json

app = FastAPI(title="AT Digital Chatbot API")

# Load dataset
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "atdigital.json"
with open(DATA_PATH, "r", encoding="utf-8") as f:
    DATA = json.load(f)

# Load model once
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# Precompute embeddings for dataset
texts = [item['text'] for item in DATA]
embeddings = model.encode(texts, convert_to_tensor=True)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/pages")
def list_pages():
    return [{"page": x["page"], "url": x["url"]} for x in DATA]

@app.get("/ask")
def ask(question: str = Query(..., description="User's question")):
    # Encode the question
    q_embedding = model.encode(question, convert_to_tensor=True)
    # Compute similarity
    scores = util.pytorch_cos_sim(q_embedding, embeddings)[0]
    best_idx = scores.argmax().item()
    return {
        "answer": DATA[best_idx]['text'],
        "page": DATA[best_idx]['page'],
        "url": DATA[best_idx]['url']
    }