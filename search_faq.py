# 1. Import required libraries
import os
from pinecone import Pinecone, EmbedQuery
from dotenv import load_dotenv

# 2. Load API key from .env file
load_dotenv()

api_key = os.getenv("PINECONE_API_KEY")

if not api_key:
    raise ValueError("PINECONE_API_KEY not found in .env file")

# 3. Connect to Pinecone
pc = Pinecone(api_key=api_key)

# 4. Connect to existing index
index = pc.Index("faq-embeddings")

# 5. Enter your question
question = input("Enter your FAQ question: ")

# 6. Search using integrated embeddings
results = index.documents.search(
    namespace="faq",
    top_k=3,
    score_by=[
        EmbedQuery(
            field="chunk_text",
            query=question
        )
    ],
    include_fields=["title", "chunk_text"]
)

# 7. Display search results
print("\n========== SEARCH RESULTS ==========")

if results.matches:
    for i, doc in enumerate(results.matches, start=1):
        print(f"\nResult {i}")
        print("ID:", doc.id)
        print("Score:", round(doc.score, 4))
        print("Question:", doc.get("title", ""))
        print("Answer:", doc.get("chunk_text", ""))
else:
    print("No matching FAQ records found.")

print("\n========== SEARCH COMPLETED ==========")