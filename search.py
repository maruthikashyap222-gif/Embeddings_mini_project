import pandas as pd
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

# Project folder
base_path = Path(__file__).resolve().parent

# Read FAQ data
csv_path = base_path / "faq.csv"

if not csv_path.exists():
    csv_path = base_path / "data" / "faq.csv"

df = pd.read_csv(csv_path)

# Load saved embeddings
embeddings_path = csv_path.parent / "faq_embeddings.npy"
embeddings = np.load(embeddings_path)

# Calculate similarity
similarity_matrix = cosine_similarity(embeddings)

# Display similarity results
print("\nFAQ Similarity Results\n")

for i in range(len(df)):
    for j in range(i + 1, len(df)):
        score = similarity_matrix[i][j]

        print(
            df.iloc[i]["question"],
            "<-->",
            df.iloc[j]["question"],
            "Similarity:",
            round(score, 3)
        )

# Save results
results = []

for i in range(len(df)):
    for j in range(i + 1, len(df)):
        results.append({
            "Question 1": df.iloc[i]["question"],
            "Question 2": df.iloc[j]["question"],
            "Similarity": similarity_matrix[i][j]
        })

output = pd.DataFrame(results)
output.to_csv(base_path / "similarity_output.csv", index=False)

print("\nSimilarity results saved successfully!")