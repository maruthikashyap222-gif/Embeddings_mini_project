import pandas as pd
from sentence_transformers import SentenceTransformer
from pathlib import Path
import numpy as np

# Find the FAQ CSV file
base_path = Path(__file__).resolve().parent

if (base_path / "faq.csv").exists():
    csv_path = base_path / "faq.csv"
else:
    csv_path = base_path / "data" / "faq.csv"

# Read CSV data
df = pd.read_csv(csv_path)

print("FAQ data loaded successfully!")
print(df.head())

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
questions = df["question"].tolist()

embeddings = model.encode(questions)

# Save embeddings
output_path = csv_path.parent / "faq_embeddings.npy"
np.save(output_path, embeddings)

print("\nEmbeddings generated successfully!")
print("Number of questions:", len(questions))
print("Embedding shape:", embeddings.shape)
print("Saved to:", output_path)