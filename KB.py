# Install libraries
#!pip install faiss-cpu sentence-transformers

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Documents
docs = [
    "How to reset your Zomato password",
    "Track your Zomato delivery live",
    "Cancel a Zomato order before pickup",
    "Zomato Gold membership benefits",
    "Contact Zomato customer support",
]

# Create embeddings
doc_embeddings = model.encode(docs).astype('float32')

# Create FAISS index
index = faiss.IndexFlatL2(doc_embeddings.shape[1])

# Add embeddings
index.add(doc_embeddings)

# Query
query = "I want to cancel my food order"

# Query embedding
q_emb = model.encode([query]).astype('float32')

# Search
distances, indices = index.search(q_emb, k=2)

# Results
for i, idx in enumerate(indices[0]):
    print(f"Result {i+1}: {docs[idx]} (score: {distances[0][i]:.2f})")