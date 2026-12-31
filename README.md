# Hybrid Search Engine

A document-based hybrid search application.

## Technologies
- Python
- Streamlit
- Sentence Transformers (BGE-small)
- Qdrant
- BM25
- Reciprocal Rank Fusion (RRF)

## Supported Documents
- PDF
- DOCX
- TXT

## Features
- Document upload and processing
- Dense vector search
- Sparse keyword search
- Hybrid search using RRF
- Metadata-based filtering
- Search result ranking

## Run Locally
Install dependencies:
pip install -r requirements.txt

Start the application:
streamlit run app.py
