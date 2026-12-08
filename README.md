DocuSearch AI
=============

A PDF Q&A app that turns your documents into an interactive knowledge base.
Upload a PDF, the app chunks and embeds the text, stores vectors in FAISS, and
uses Groq-hosted LLMs to answer questions based only on your document content.

Why DocuSearch AI
-----------------
- Clear separation: documents stay local, answers are generated via Groq API.
- Fast semantic search: FAISS indexes for quick retrieval.
- Clear answers: responses are grounded in the document context.
- Clean UI: focused chat experience built with Streamlit.

How It Works
------------
1) Extract text from your PDF.
2) Split into overlapping chunks.
3) Create embeddings with SentenceTransformers.
4) Store vectors in FAISS for similarity search.
5) Send the most relevant chunks to Groq for an answer.

Features
--------
- PDF upload and auto-indexing
- Semantic search over document chunks
- Groq LLM answers
- Cloud LLM workflow

Getting Started
---------------
1) Install dependencies
	pip install -r requirements.txt

2) Set your Groq API key
	- Export locally or set Streamlit Secrets (see below)

3) Run the app
	streamlit run app.py

Streamlit Cloud
---------------
1) Deploy this repo and set the main file to app.py.
2) Add secrets in the app settings:

	GROQ_API_KEY = "your_key_here"
	GROQ_MODEL = "openai/gpt-oss-20b"

Notes:
- runtime.txt pins Python 3.11 for wheel compatibility.

Usage
-----
- Upload a PDF.
- Click "Process Document" to index it.
- Ask questions in the chat box.

Project Structure
-----------------
- app.py: Streamlit UI and workflow
- src/pdf_loader.py: PDF text extraction and chunking
- src/embeddings.py: Embedding generation
- src/vector_store.py: FAISS index storage and search
- src/llm_handler.py: Groq request handling

Planned Updates
---------------
- Multi-document collections and source-aware answers
- Inline citations (chunk references and page numbers)
- Better PDF parsing for tables and images
- Configurable chunk sizes and top-k retrieval
- Chat history export and session management
- Model selection from the UI

Notes
-----
- The FAISS index and uploaded files are generated at runtime.
- For best results, use clean, text-based PDFs.

License
-------
Choose a license (MIT recommended) before publishing.
