# Hybrid Search Engine

A document retrieval application that combines **Dense Vector Search** and **Sparse Keyword Search** to retrieve relevant information from PDF, DOCX, and TXT documents.

The system uses **BGE embeddings, Qdrant, BM25, and Reciprocal Rank Fusion (RRF)** to combine semantic understanding with exact keyword matching.

**Live Demo:** https://hybrid-search-ai.streamlit.app/

**GitHub Repository:** https://github.com/Purnank-Gupta/hybrid-search-engine

## Overview

Traditional keyword-based search can miss relevant information when users phrase a query differently from the document. Semantic search can understand meaning but may overlook exact keywords, technical terms, or identifiers.

This project addresses both limitations through **Hybrid Retrieval**.

- **Dense Retrieval:** Finds semantically similar content using vector embeddings.
- **Sparse Retrieval:** Finds keyword-based matches using BM25.
- **Hybrid Retrieval:** Combines both rankings using Reciprocal Rank Fusion (RRF).

## Architecture

The retrieval pipeline follows this workflow:

1. User submits a search query.
2. Dense retrieval generates query embeddings using BGE.
3. Qdrant retrieves semantically relevant document chunks.
4. Sparse retrieval uses BM25 to find keyword-based matches.
5. Reciprocal Rank Fusion combines both retrieval rankings.
6. RRF combines the two ranked lists into a candidate pool.
7. A Cross-Encoder scores each query-candidate pair and reranks the pool.
8. The application returns the requested top-k results in reranked order.

## Technology Stack

- **Programming Language:** Python
- **User Interface:** Streamlit
- **Embedding Model:** BAAI/bge-small-en-v1.5
- **Vector Database:** Qdrant
- **Sparse Retrieval:** BM25 (rank_bm25)
- **Hybrid Ranking:** Reciprocal Rank Fusion (RRF)
- **Reranking:** Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Document Processing:** PyMuPDF and python-docx
- **Data Processing:** NumPy
- **Development Environment:** Google Colab
- **Deployment:** Streamlit Community Cloud
- **Version Control:** GitHub

## Key Features

### 1. Document Ingestion

- Upload PDF, DOCX, and TXT documents.
- Extract text from uploaded documents.
- Clean extracted text.
- Split documents into smaller chunks.
- Attach metadata to chunks, including document identifiers and chunk information.

### 2. Dense Retrieval

- Generates vector embeddings using BGE-small-en-v1.5.
- Stores document vectors in Qdrant.
- Retrieves semantically relevant chunks based on query similarity.

### 3. Sparse Retrieval

- Uses BM25 for keyword-based retrieval.
- Identifies exact keyword matches.
- Complements semantic retrieval.

### 4. Hybrid Retrieval

- Combines dense and sparse search results.
- Uses Reciprocal Rank Fusion (RRF).
- Produces a unified ranking based on retrieval positions.

### 5. Cross-Encoder Reranking

- RRF first creates a candidate pool from dense and sparse retrieval.
- The Cross-Encoder evaluates the query and each candidate chunk together.
- Candidates are sorted by the model's relevance score before final top-k selection.
- Original RRF, dense, sparse, and chunk metadata are retained for inspection.
- The relevance score is a ranking signal, not a calibrated probability.

### 6. Metadata Filtering

- Supports filtering retrieved results using document metadata.
- Helps narrow the search to relevant documents.

### 7. Retrieval Result Analysis

Displays:

- Retrieved document name.
- Document ID and chunk ID.
- Dense retrieval rank and similarity score.
- Sparse retrieval rank and BM25 score.
- Matched keywords.
- Original RRF score.
- Cross-Encoder relevance score and final reranked position.
- Retrieved chunk text.

## Retrieval Methodology

The project uses **Reciprocal Rank Fusion (RRF)** to combine results from Dense Retrieval and Sparse Retrieval.

Instead of directly combining their raw scores, RRF combines the ranking positions of results from both retrieval systems. A Cross-Encoder then performs a second-stage relevance assessment on the fused candidates.

- **Dense Retrieval:** Ranks document chunks based on semantic similarity.
- **Sparse Retrieval:** Ranks document chunks based on keyword relevance using BM25.
- **Rank Fusion:** Combines both rankings using RRF.
- **Final Ranking:** Produces a unified list of results, ordered by their combined RRF scores.

This approach helps retrieve relevant information by leveraging both semantic understanding and exact keyword matching.

## Evaluation

The retrieval pipeline was evaluated using the **SciFact dataset**.

The evaluation produced the following results:

- **Precision@5:** 0.168
- **Recall@5:** 0.7717
- **Mean Reciprocal Rank (MRR):** 0.6639

**Evaluation Metrics:**

- **Precision@5:** Measures the proportion of relevant results among the top five retrieved results.
- **Recall@5:** Measures how many relevant results were retrieved within the top five.
- **MRR:** Measures how highly the first relevant result is ranked.

These results represent the experimental retrieval evaluation, not a guarantee of performance on every uploaded document collection.

## Project Structure

```text
hybrid-search-engine/
│
├── app.py
├── reranker.py
├── test_reranker.py
├── test_rag.py
├── requirements.txt
├── README.md
├── .gitignore
└── __init__.py
```

The Streamlit application and hybrid retrieval orchestration are in `app.py`. Cross-Encoder scoring is isolated in `reranker.py`; its unit tests are in `test_reranker.py`.

## Installation and Local Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Purnank-Gupta/hybrid-search-engine.git
```

### 2. Navigate to the Project Directory

```bash
cd hybrid-search-engine
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

## How to Use

1. Open the [Live Application](https://hybrid-search-ai.streamlit.app/).
2. Upload your PDF, DOCX, or TXT documents.
3. Allow the application to process and index the documents.
4. Enter a natural-language search query.
5. Select the number of results to retrieve.
6. Review the dense, sparse, RRF candidate, and Cross-Encoder reranked results.
7. Inspect the retrieved text and metadata.
8. Use the Baseline RAG section to generate an evidence-grounded answer.

## Current Limitations

- The baseline RAG answer-generation flow depends on the configured Groq model and API availability.
- Qdrant currently uses in-memory storage.
- Uploaded documents and their indexes are not backed by persistent cloud storage.
- Data may need to be uploaded and indexed again after an application restart.
- The Cross-Encoder adds inference latency because each RRF candidate is scored against the query.
- The reranker model is downloaded on first startup and requires additional memory.
- Retrieval quality depends on document quality, chunking, metadata, and query formulation.

## Future Improvements

- Integrate persistent Qdrant Cloud storage.
- Add durable document storage.
- Implement document-level update and deletion.
- Add retrieval confidence and relevance evaluation.
- Integrate an LLM for answer generation with source citations.
- Add user authentication and document-level access control.
- Improve scalability for larger document collections.

## Author

**Purnank Gupta**

IIT Jodhpur | School of Artificial Intelligence

GitHub: https://github.com/Purnank-Gupta

---

**Project:** Hybrid Search Engine

**Status:** Deployed | Retrieval Pipeline Operational

**Live Application:** https://hybrid-search-ai.streamlit.app/

## Baseline RAG Extension

The `baseline-rag` branch adds an initial RAG workflow on top of the existing
hybrid retrieval pipeline. BGE-small, Qdrant, BM25, and RRF remain responsible
for retrieving evidence. A Groq-hosted Qwen model uses the retrieved evidence
to generate a grounded answer and cite source identifiers.

### Additional requirement

The Groq Python SDK is included in `requirements.txt`:

```bash
pip install groq
```

### Configure Groq on Streamlit Community Cloud

In the app's Settings → Secrets, configure:

```toml
GROQ_API_KEY = "your-key-here"
```

Never store the API key in source code or commit it to GitHub.

### RAG behaviour

- Retrieved chunks are assembled into a source-labelled context.
- Exact duplicate chunk text is supplied once; duplicate file metadata is kept.
- The model assesses whether the supplied evidence is sufficient before
  answering. Missing or irrelevant evidence should lead to an abstention.
- Returned source identifiers are checked against the sources supplied to the
  model before they are displayed.

The initial generation model is `qwen/qwen3.8-27b` on Groq. It is currently a
preview model, so availability and limits can change. Check Groq's model page
and your account limits before deployment.

### RAG unit tests

Run the unit tests with:

```bash
python -m unittest -v test_rag.py test_reranker.py
```

Reranker tests use a mocked Cross-Encoder, so they do not download model weights.

