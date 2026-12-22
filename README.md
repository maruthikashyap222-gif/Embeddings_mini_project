# FAQ Similarity Search with Pinecone

This guide walks through setting up this project on Windows, loading FAQ data into Pinecone, and searching for FAQs by meaning. Follow the sections in order.

## What you are building

The project will:

1. Read FAQ rows from `faq.csv`.
2. Use a sentence-transformers model to turn the FAQ text into vectors (embeddings).
3. Store the vectors and FAQ details in a Pinecone index.
4. Turn a search question into a vector and ask Pinecone for the most similar FAQs.

The Python files in this project are currently empty, and `faq.csv` currently has no data. This guide includes example code for the main Pinecone operations; the upload and search workflows still need to be added to `embeddings.py` and `search.py`.

## Terminology

- **Embedding / vector:** A list of numbers representing text in a way that captures some of its meaning. Text with similar meanings often has vectors that are close together.
- **Embedding model:** The model that creates vectors from text. This guide uses `all-MiniLM-L6-v2` from `sentence-transformers`.
- **Index:** Pinecone's searchable collection of records. It is not a SQL table.
- **Dimension:** The number of values in each vector. The index dimension must match the embedding model's output dimension. `all-MiniLM-L6-v2` produces 384-dimensional vectors.
- **Record / document:** One stored FAQ: a unique ID, vector, and fields such as question, answer, and category.
- **Metadata:** Additional fields stored with a record so you can display or filter results.
- **Namespace:** An optional partition inside an index. This guide uses the namespace `faqs`.
- **Upsert:** Add a record or replace the record with the same ID.
- **Similarity score:** A value Pinecone uses to rank matches. A higher score means a closer match for this index's cosine metric; it is not a probability or a guarantee that the answer is correct.

This guide uses **bring your own vectors**: Python creates the embeddings locally, and Pinecone stores and searches them. Use the same model for both the uploaded FAQ text and each search question.

## 1. Open the project and select its virtual environment

Open a PowerShell terminal in the project folder:

```powershell
cd D:\project\Embeddings_mini_project
```

The project already has a `.venv` folder. Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Check that Python and pip are available:

```powershell
python --version
python -m pip --version
```

In VS Code, you can also open the Command Palette (`Ctrl+Shift+P`), choose **Python: Select Interpreter**, and select the interpreter under this project's `.venv` folder.

If PowerShell activation is unavailable, you can run commands through the environment's Python directly, for example:

```powershell
.\.venv\Scripts\python.exe --version
```

## 2. Install the project dependencies

Add this line to `requirements.txt`:

```text
pinecone>=10.1.0
```

Then install the dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The existing requirements include `pandas`, `sentence-transformers`, and `numpy`. `sentence-transformers` may take a little while to install because it also installs machine-learning dependencies.

## 3. Set your Pinecone API key

In the same PowerShell window where you will run Python, set the key for that terminal session:

```powershell
$env:PINECONE_API_KEY = "paste-your-Pinecone-api-key-here"
```

The key is available to programs started from this terminal. If you open a new terminal, set it again.

**Keep the key private.** Do not put it in `embeddings.py`, `search.py`, or `faq.csv`, and do not commit it to source control.

## 4. Add sample FAQs to `faq.csv`

Use the following column names and add a few rows. Keep `id` unique for every FAQ:

```csv
id,question,answer,category
faq-001,How do I reset my password?,Open Settings and choose Security.,account
faq-002,When will my refund arrive?,Refunds are usually processed within five business days.,billing
faq-003,How can I contact support?,Email support@example.com for help.,support
```

Save the file in the project root, next to `embeddings.py` and `search.py`. A CSV is the source file for your data; Pinecone does not treat it as a SQL table.

## 5. Create a Pinecone index

Create the index once before uploading data. You can create it with the Python SDK using the code below. Put this setup near the beginning of `embeddings.py` and reuse the same index settings in `search.py`.

```python
import os
import time

from pinecone import Pinecone, SchemaBuilder

INDEX_NAME = "faq-search"
NAMESPACE = "faqs"

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

schema = (
    SchemaBuilder()
    .add_dense_vector_field("embedding", dimension=384, metric="cosine")
    .add_string_field("chunk_text")
    .build()
)

if not pc.indexes.exists(name=INDEX_NAME):
    pc.indexes.create(name=INDEX_NAME, schema=schema)

while not pc.indexes.describe(name=INDEX_NAME).status.ready:
    time.sleep(2)

index = pc.index(name=INDEX_NAME)
```

The `embedding` field stores vectors. The `chunk_text` field stores the text used to create each vector. Other fields, such as `question`, `answer`, and `category`, are stored as metadata with each record.

If you prefer the Pinecone console, create an index with the same vector dimension (`384`) and metric (`cosine`). Make sure your Python code targets that index.

## 6. Read the CSV, create embeddings, and upload the FAQs

Add the upload workflow to `embeddings.py`. The important steps are:

1. Load `faq.csv` with pandas.
2. Combine the question and answer into searchable text.
3. Encode that text with the same model you will use for searches.
4. Upsert each vector with a stable ID and its metadata.

The core operations look like this:

```python
import pandas as pd
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
faqs = pd.read_csv("faq.csv")

documents = []
for row in faqs.itertuples(index=False):
    chunk_text = f"Question: {row.question}\nAnswer: {row.answer}"
    vector = model.encode(chunk_text, normalize_embeddings=True).tolist()

    documents.append(
        {
            "_id": str(row.id),
            "chunk_text": chunk_text,
            "embedding": vector,
            "question": row.question,
            "answer": row.answer,
            "category": row.category,
        }
    )

index.documents.upsert(namespace=NAMESPACE, documents=documents)
print(f"Uploaded {len(documents)} FAQ records.")
```

Use the full setup from step 5 in this file so that `index` and `NAMESPACE` are defined before the upload code runs. Run the uploader from the project root:

```powershell
python embeddings.py
```

The stable `_id` means running the uploader again updates those FAQ records instead of creating duplicates. Pinecone may take a short time to make newly uploaded records searchable.

## 7. Search with a question

Add the search workflow to `search.py`. Connect to the same Pinecone index and load the same embedding model. Embed the user's question and search the `embedding` field:

```python
query = input("Ask a question: ").strip()
query_vector = model.encode(query, normalize_embeddings=True).tolist()

results = index.documents.search(
    namespace=NAMESPACE,
    top_k=3,
    score_by=[
        {
            "type": "dense_vector",
            "fields": ["embedding"],
            "values": query_vector,
        }
    ],
    include_fields=["question", "answer", "category"],
)

print(results)
```

Use the same index name, namespace, and embedding model as the uploader. `top_k=3` asks Pinecone for up to three matches. Start by printing the full response; then format the returned questions, answers, and scores for a friendlier display.

Run the search program from the project root:

```powershell
python search.py
```

## 8. Check and improve your results

Try questions that use different wording from the FAQ, such as “I forgot my login password” when the FAQ asks “How do I reset my password?” Check whether the best FAQ appears near the top.

If results are poor:

- Add more complete and clearly worded FAQ data.
- Ensure the query and uploaded FAQs use exactly the same embedding model.
- Check that the Pinecone index dimension matches the model output (384 for the model used here).
- Wait briefly and search again if you just uploaded the records.

## Common problems

| Problem | What to check |
| --- | --- |
| `PINECONE_API_KEY` is missing | Set it in the PowerShell terminal that starts Python. |
| Pinecone rejects the vector | Confirm the index dimension matches the embedding model output. |
| No results appear after upload | Confirm the index and namespace match, then wait briefly and retry. |
| CSV columns are missing | Check the header is `id,question,answer,category` and there are no blank required values. |
| A result is not the right answer | Similarity search ranks related text; it does not verify that an answer is correct. Improve the FAQs and inspect the returned matches. |

## Pinecone references

- [Pinecone: Bring your own vectors](https://docs.pinecone.io/guides/search/bring-your-own-vectors)
- [Pinecone: Semantic search](https://docs.pinecone.io/guides/search/semantic-search)
