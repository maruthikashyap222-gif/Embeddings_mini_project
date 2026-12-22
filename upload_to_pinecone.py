import os
import numpy as np
import pandas as pd
from pinecone import Pinecone

# 1. Load FAQ data
df = pd.read_csv("faq.csv")

# 2. Load generated embeddings
embeddings = np.load("faq_embeddings.npy")

# 3. Check data
print("FAQ records:", len(df))
print("Embedding shape:", embeddings.shape)

# 4. Connect to Pinecone
api_key = os.getenv("PINECONE_API_KEY")

if not api_key:
    raise ValueError("PINECONE_API_KEY is not set")

pc = Pinecone(api_key=api_key)

# 5. Connect to existing index
index = pc.Index("faq-embeddings")

# 6. Prepare vectors
vectors = []

for i, row in df.iterrows():
    vectors.append({
        "id": str(i),
        "values": embeddings[i].tolist(),
        "metadata": {
            "question": str(row["question"]),
            "answer": str(row["answer"])
        }
    })

# 7. Prepare FAQ documents

documents = []

for i, row in df.iterrows():

    documents.append({
        "_id": str(i),
        "chunk_text": (
            f"Question: {row['question']} "
            f"Answer: {row['answer']}"
        ),
        "title": str(row["question"])
    })

# 8. Upload documents to Pinecone

response = index.documents.upsert(
    namespace="faq",
    documents=documents
)

print("Successfully uploaded FAQ data!")
print("Uploaded records:", response.upserted_count)