from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Sample documents
documents = [
    "Python is a programming language",
    "Machine learning is part of AI",
    "Pandas is used for data analysis",
    "Deep learning uses neural networks",
    "Artificial intelligence makes machines smart"
]

# Load embedding model
model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# Generate embeddings
embeddings = model.encode(documents)

# Convert embeddings to numpy array
embeddings = np.array(
    embeddings, dtype="float32"
)

# Normalize embeddings for cosine similarity
faiss.normalize_L2(embeddings)

# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

# Add embeddings
index.add(embeddings)

# Search query
query = "What is artificial intelligence?"

query_embedding = model.encode([query])

query_embedding = np.array(
    query_embedding, dtype="float32"
)

faiss.normalize_L2(query_embedding)

# Find similar documents
scores, results = index.search(query_embedding, 3)

print("\nSearch Results:")

for i, result in enumerate(results[0]):
    print(documents[result])
    print("Similarity:", scores[0][i])
    print("----------------")