import os
import streamlit as st
from pinecone import Pinecone, EmbedQuery
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Streamlit page configuration
st.set_page_config(
    page_title="FAQ Semantic Search",
    page_icon="🔍",
    layout="centered"
)

# Application title
st.title("🔍 FAQ Semantic Search")
st.write("Ask a question and find the most relevant FAQ answers.")

# Get Pinecone API key
api_key = os.getenv("PINECONE_API_KEY")

if not api_key:
    st.error("PINECONE_API_KEY not found in .env file")
    st.stop()

# Connect to Pinecone
@st.cache_resource
def connect_pinecone():
    pc = Pinecone(api_key=api_key)
    return pc.Index("faq-embeddings")

index = connect_pinecone()

# Question input
question = st.text_input("Enter your FAQ question:")

# Search button
if st.button("Search FAQ"):

    if question.strip():

        with st.spinner("Searching for answers..."):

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

        st.subheader("Search Results")

        if results.matches:

            for i, doc in enumerate(results.matches, start=1):

                st.markdown(f"### Result {i}")

                st.write("*Question:*", doc.get("title", ""))
                st.write("*Answer:*", doc.get("chunk_text", ""))
                st.write("*Similarity Score:*", round(doc.score, 4))

                st.divider()

        else:
            st.warning("No matching FAQ records found.")

    else:
        st.warning("Please enter a question.")