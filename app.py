
import re
import html
import hashlib
from io import BytesIO
from pathlib import Path
import uuid

import streamlit as st
import fitz

from docx import Document
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi
from rag import DEFAULT_LLM_MODEL, generate_rag_answer
from reranker import load_reranker, rerank_results
from styles import apply_styles


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_NAME = "BAAI/bge-small-en-v1.5"
VECTOR_SIZE = 384
COLLECTION_NAME = "hybrid_documents"


# ============================================================
# 2. DOCUMENT PROCESSING
# ============================================================

def extract_text(filename, file_bytes):

    extension = Path(filename).suffix.lower()

    if extension == ".pdf":

        pages = []

        with fitz.open(
            stream=file_bytes,
            filetype="pdf"
        ) as pdf:

            for page_number, page in enumerate(pdf, start=1):

                pages.append({
                    "page": page_number,
                    "text": page.get_text("text")
                })

        return pages

    elif extension == ".docx":

        document = Document(BytesIO(file_bytes))

        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

        return [{"page": None, "text": text}]

    elif extension == ".txt":

        text = file_bytes.decode(
            "utf-8",
            errors="replace"
        )

        return [{"page": None, "text": text}]

    raise ValueError("Unsupported file format.")


def clean_text(text):

    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize(text):

    return re.findall(
        r"\b[a-z0-9]+\b",
        text.lower()
    )


def chunk_text(text, chunk_size=200, overlap=30):

    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        chunk = words[start:start + chunk_size]

        if not chunk:
            break

        chunks.append(" ".join(chunk))

        if start + chunk_size >= len(words):
            break

    return chunks


def process_document(filename, file_bytes):

    document_id = hashlib.sha256(
        file_bytes
    ).hexdigest()[:16]

    pages = extract_text(filename, file_bytes)

    all_chunks = []

    for page_data in pages:

        text = clean_text(page_data["text"])

        if not text:
            continue

        for index, chunk in enumerate(chunk_text(text)):

            all_chunks.append({

                "chunk_id": (
                    f"{document_id}_{page_data['page']}_{index}"
                ),

                "document_id": document_id,
                "filename": filename,
                "page": page_data["page"],
                "chunk_index": index,
                "text": chunk

            })

    if not all_chunks:
        raise ValueError("No extractable text found.")

    return all_chunks


def process_documents(uploaded_files):

    all_chunks = []
    successful = []
    failed = []

    for file in uploaded_files:

        try:

            chunks = process_document(
                file.name,
                file.getvalue()
            )

            all_chunks.extend(chunks)
            successful.append(file.name)

        except Exception as error:

            failed.append({
                "filename": file.name,
                "error": str(error)
            })

    return all_chunks, successful, failed


# ============================================================
# 3. EMBEDDING MODEL
# ============================================================

@st.cache_resource
def load_model():

    return SentenceTransformer(MODEL_NAME)


def generate_embeddings(model, texts):

    return model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )


def generate_query_embedding(model, query):

    return model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )


# ============================================================
# 4. VECTOR DATABASE
# ============================================================

@st.cache_resource
def create_vector_store():

    client = QdrantClient(":memory:")

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        )
    )

    return client


def store_embeddings(client, chunks, embeddings):

    points = []

    for chunk, embedding in zip(chunks, embeddings):

        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                chunk["chunk_id"]
            )
        )

        points.append(
            models.PointStruct(
                id=point_id,
                vector=embedding.tolist(),
                payload=chunk
            )
        )

    if points:

        client.upload_points(
            collection_name=COLLECTION_NAME,
            points=points,
            batch_size=64
        )

    return len(points)


def dense_search(client, query_embedding, top_k=20, filename=None):

    query_filter = None

    if filename:

        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="filename",
                    match=models.MatchValue(value=filename)
                )
            ]
        )

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding.tolist(),
        query_filter=query_filter,
        limit=top_k,
        with_payload=True
    )

    return response.points


# ============================================================
# 5. SPARSE SEARCH
# ============================================================

def build_bm25_index(chunks):

    corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    return BM25Okapi(corpus)


def sparse_search(bm25, chunks, query, top_k=20, filename=None):

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    results = []

    for index, score in enumerate(scores):

        chunk = chunks[index]

        if filename and chunk["filename"] != filename:
            continue

        matched_terms = sorted(
            set(query_tokens).intersection(
                tokenize(chunk["text"])
            )
        )

        if matched_terms:

            results.append({
                "chunk": chunk,
                "score": float(score),
                "matched_terms": matched_terms
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


# ============================================================
# 6. RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(rankings, k=60):

    scores = {}

    for ranking in rankings:

        unique_ids = list(dict.fromkeys(ranking))

        for rank, chunk_id in enumerate(unique_ids, start=1):

            scores[chunk_id] = (
                scores.get(chunk_id, 0)
                + 1 / (k + rank)
            )

    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )


# ============================================================
# 7. ADVANCED HYBRID SEARCH
# ============================================================

def hybrid_search(
    client,
    model,
    bm25,
    chunks,
    query,
    reranker,
    top_k=5,
    candidate_k=20,
    filename=None
):

    query_embedding = generate_query_embedding(
        model,
        query
    )

    # Dense retrieval
    dense_results = dense_search(
        client,
        query_embedding,
        top_k=candidate_k,
        filename=filename
    )

    dense_ids = [
        result.payload["chunk_id"]
        for result in dense_results
    ]

    # Sparse retrieval
    sparse_results = sparse_search(
        bm25,
        chunks,
        query,
        top_k=candidate_k,
        filename=filename
    )

    sparse_ids = [
        item["chunk"]["chunk_id"]
        for item in sparse_results
    ]

    # RRF fusion
    fused_results = reciprocal_rank_fusion(
        [dense_ids, sparse_ids]
    )

    chunk_lookup = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    dense_lookup = {
        result.payload["chunk_id"]: {
            "rank": rank,
            "score": float(result.score)
        }
        for rank, result in enumerate(dense_results, start=1)
    }

    sparse_lookup = {
        item["chunk"]["chunk_id"]: {
            "rank": rank,
            "score": item["score"],
            "matched_terms": item["matched_terms"]
        }
        for rank, item in enumerate(sparse_results, start=1)
    }

    final_results = []

    for chunk_id, rrf_score in fused_results:

        if chunk_id not in chunk_lookup:
            continue

        final_results.append({

            "chunk": chunk_lookup[chunk_id],

            "rrf_score": float(rrf_score),

            "dense": dense_lookup.get(chunk_id),

            "sparse": sparse_lookup.get(chunk_id)

        })

    # Rerank the complete RRF candidate pool before selecting final top-k.
    rrf_candidate_count = len(final_results)
    reranked_results = rerank_results(
        query=query,
        candidates=final_results,
        reranker=reranker,
        top_k=top_k
    )

    return {

        "query": query,

        "dense_results": dense_results,

        "sparse_results": sparse_results,

        "hybrid_results": reranked_results,
        "rrf_candidate_count": rrf_candidate_count,
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2"

    }


# ============================================================
# 8. STREAMLIT PAGE
# ============================================================

st.set_page_config(
    page_title="Hybrid Search Engine",
    page_icon="🔎",
    layout="wide"
)

apply_styles()

st.markdown("""
<div class="hse-hero">
  <div class="hse-hero-icon">⌕</div>
  <div>
    <div class="hse-eyebrow">WORKSPACE</div>
    <h1>Hybrid <span>Search Engine</span></h1>
    <p>Advanced document retrieval using BGE-small, Qdrant, BM25 and Reciprocal Rank Fusion.</p>
  </div>
  <div class="hse-status"><span></span> System Ready</div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 9. INITIALIZE RESOURCES
# ============================================================

@st.cache_resource
def initialize_resources():

    return load_model(), create_vector_store(), load_reranker()


try:

    with st.spinner("Loading embedding and reranker models..."):
        model, client, reranker = initialize_resources()

except Exception as error:

    st.error(f"Initialization failed: {error}")
    st.stop()


# ============================================================
# 10. SESSION STATE
# ============================================================

defaults = {

    "chunks": [],

    "bm25": None,

    "indexed_documents": {},

    "last_results": None,

    "rag_history": [],

    "last_rag_result": None

}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 11. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("### 📁 Document Management")

    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX or TXT",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    if st.button(
        "Process and Index Documents",
        type="primary",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning("Upload documents first.")

        else:

            with st.spinner("Processing documents..."):

                new_chunks, successful, failed = process_documents(
                    uploaded_files
                )

                existing_ids = {
                    chunk["chunk_id"]
                    for chunk in st.session_state.chunks
                }

                unique_chunks = [
                    chunk for chunk in new_chunks
                    if chunk["chunk_id"] not in existing_ids
                ]

                if unique_chunks:

                    texts = [
                        chunk["text"]
                        for chunk in unique_chunks
                    ]

                    embeddings = generate_embeddings(
                        model,
                        texts
                    )

                    stored = store_embeddings(
                        client,
                        unique_chunks,
                        embeddings
                    )

                    st.session_state.chunks.extend(
                        unique_chunks
                    )

                    st.session_state.bm25 = build_bm25_index(
                        st.session_state.chunks
                    )

                    for chunk in unique_chunks:

                        st.session_state.indexed_documents[
                            chunk["document_id"]
                        ] = chunk["filename"]

                    st.success(
                        f"Indexed {stored} new chunks."
                    )

                else:

                    st.info("No new chunks to index.")

                for filename in successful:
                    st.write(f"✓ {filename}")

                for item in failed:
                    st.error(
                        f"{item['filename']}: {item['error']}"
                    )

                st.session_state.last_results = None
                st.session_state.last_rag_result = None
                st.session_state.rag_history = []

    st.divider()

    st.markdown("---")
    st.subheader("📊 Knowledge Base")

    st.metric(
        "Indexed Documents",
        len(st.session_state.indexed_documents)
    )

    st.metric(
        "Total Chunks",
        len(st.session_state.chunks)
    )


# ============================================================
# 12. SEARCH CONTROLS
# ============================================================

with st.container(border=True):
    st.markdown("""<div class="hse-section-heading"><span class="hse-section-icon">⌕</span><div><h2>Search Documents</h2><p>Enter your question to find the most relevant information</p></div></div>""", unsafe_allow_html=True)
    
    query = st.text_input(
        "Enter your question",
        placeholder="What is the annual leave policy?"
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
    
        top_k = st.slider(
            "Number of results",
            min_value=1,
            max_value=10,
            value=5
        )
    
    with col2:
    
        filenames = sorted(
            set(st.session_state.indexed_documents.values())
        )
    
        selected_file = st.selectbox(
            "Filter by document",
            ["All Documents"] + filenames
        )
    
    
    if st.button("🔍 Search", type="primary", use_container_width=True):
    
        if not query.strip():
    
            st.warning("Enter a search query.")
    
        elif not st.session_state.chunks:
    
            st.warning("Upload documents first.")
    
        else:
    
            filename_filter = (
                None
                if selected_file == "All Documents"
                else selected_file
            )
    
            try:
    
                with st.spinner("Searching documents..."):
    
                    results = hybrid_search(
                        client=client,
                        model=model,
                        bm25=st.session_state.bm25,
                        chunks=st.session_state.chunks,
                        query=query,
                        reranker=reranker,
                        top_k=top_k,
                        candidate_k=20,
                        filename=filename_filter
                    )
    
                    st.session_state.last_results = results
    
            except Exception as error:
    
                st.error(f"Search error: {error}")

# ============================================================
# 13. ADVANCED RESULTS DISPLAY
# ============================================================

results = st.session_state.last_results

if results is not None:

    st.divider()

    st.header("📚 Search Results")

    st.write(f"**Query:** {results['query']}")

    # Retrieval statistics
    stat1, stat2, stat3, stat4 = st.columns(4)

    stat1.metric(
        "Dense candidates",
        len(results["dense_results"])
    )

    stat2.metric(
        "Sparse candidates",
        len(results["sparse_results"])
    )

    stat3.metric(
        "RRF candidates",
        results.get("rrf_candidate_count", len(results["hybrid_results"]))
    )

    stat4.metric(
        "Final reranked results",
        len(results["hybrid_results"])
    )

    if not results["hybrid_results"]:

        st.warning("No relevant results found.")

    else:

        for rank, item in enumerate(
            results["hybrid_results"],
            start=1
        ):

            chunk = item["chunk"]

            with st.container(border=True):

                st.subheader(
                    f"#{rank} — {chunk['filename']}"
                )

                # Cross-Encoder score determines the displayed final order.
                score_col1, score_col2 = st.columns(2)
                score_col1.metric(
                    "Cross-Encoder Score",
                    f"{item['reranker_score']:.6f}"
                )
                score_col2.metric(
                    "RRF Score",
                    f"{item['rrf_score']:.6f}"
                )

                # Retrieval comparison
                dense = item["dense"]
                sparse = item["sparse"]

                dense_col, sparse_col = st.columns(2)

                with dense_col:

                    st.markdown("**Dense Retrieval**")

                    if dense:

                        st.write(
                            f"Rank: {dense['rank']}"
                        )

                        st.write(
                            f"Similarity: {dense['score']:.6f}"
                        )

                    else:

                        st.info(
                            "Not retrieved by dense search."
                        )

                with sparse_col:

                    st.markdown("**Sparse Retrieval (BM25)**")

                    if sparse:

                        st.write(
                            f"Rank: {sparse['rank']}"
                        )

                        st.write(
                            f"BM25 Score: {sparse['score']:.6f}"
                        )

                        st.write(
                            "Matched keywords: "
                            + ", ".join(sparse["matched_terms"])
                        )

                    else:

                        st.info(
                            "Not retrieved by sparse search."
                        )

                # Metadata
                st.divider()

                metadata_col1, metadata_col2 = st.columns(2)

                with metadata_col1:

                    st.caption(
                        f"Document ID: {chunk['document_id']}"
                    )

                with metadata_col2:

                    st.caption(
                        f"Chunk ID: {chunk['chunk_id']}"
                    )

                st.caption(
                    f"Page: {chunk['page'] if chunk['page'] is not None else 'N/A'}"
                    f" | Chunk index: {chunk['chunk_index']}"
                )

                # Expandable text
                with st.expander(
                    "View retrieved document text",
                    expanded=True
                ):

                    st.write(chunk["text"])


# ============================================================
# 14. BASELINE RAG QUESTION ANSWERING
# ============================================================

with st.container(border=True):
    st.divider()
    st.markdown("""<div class="hse-section-heading hse-rag-heading"><span class="hse-section-icon">✦</span><div><h2>Ask your documents (Baseline RAG)</h2><p>Generate an answer from retrieved document evidence. The existing hybrid retrieval pipeline is reused.</p></div></div>""", unsafe_allow_html=True)
    st.caption(
        "Generate an answer from retrieved document evidence. "
        "The existing hybrid retrieval pipeline is reused."
    )
    
    rag_question = st.text_input(
        "Ask a question about your uploaded documents",
        placeholder="What is the annual leave policy?",
        key="rag_question"
    )
    
    if st.button("✨ Generate RAG Answer", type="primary", use_container_width=True):
    
        if not rag_question.strip():
            st.warning("Enter a question first.")
    
        elif not st.session_state.chunks or st.session_state.bm25 is None:
            st.warning("Upload and index documents before asking a question.")
    
        else:
            groq_api_key = st.secrets.get("GROQ_API_KEY", "")
    
            if not groq_api_key:
                st.error("GROQ_API_KEY is missing from Streamlit Secrets.")
    
            else:
                try:
                    with st.spinner("Retrieving evidence and generating an answer..."):
                        rag_retrieval = hybrid_search(
                            client=client,
                            model=model,
                            bm25=st.session_state.bm25,
                            chunks=st.session_state.chunks,
                            query=rag_question,
                            reranker=reranker,
                            top_k=top_k,
                            candidate_k=20,
                            filename=(None if selected_file == "All Documents" else selected_file)
                        )
    
                        rag_result = generate_rag_answer(
                            question=rag_question,
                            retrieval_result=rag_retrieval,
                            api_key=groq_api_key,
                            model=DEFAULT_LLM_MODEL
                        )
    
                        st.session_state.last_rag_result = rag_result
                        st.session_state.rag_history.append({
                            "question": rag_question,
                            "result": rag_result
                        })
                        st.session_state.rag_history = st.session_state.rag_history[-10:]
    
                except Exception as error:
                    st.error(f"RAG pipeline error: {error}")
    
    if st.session_state.last_rag_result is not None:
        rag_result = st.session_state.last_rag_result
    
        st.subheader("Answer")
        if rag_result["status"] == "success":
            st.success(rag_result["answer"])
        elif rag_result["status"] == "insufficient_context":
            st.warning(rag_result["answer"])
        else:
            st.error(rag_result["answer"])
    
        st.caption(f"Model: {rag_result.get('model', DEFAULT_LLM_MODEL)}")
    
        if rag_result.get("sources"):
            st.subheader("Sources used")
            for source in rag_result["sources"]:
                page_label = source["page"] if source["page"] is not None else "N/A"
                st.markdown(
                    f"**[{source['source_id']}] {source['filename']}** — "
                    f"Page: {page_label} | Chunk: {source['chunk_id'] or 'N/A'}"
                )
                if source.get("duplicate_sources"):
                    duplicate_names = sorted({item["filename"] for item in source["duplicate_sources"]})
                    st.caption("Duplicate copies also retrieved: " + ", ".join(duplicate_names))
    
        with st.expander("Inspect context supplied to the LLM"):
            for source in rag_result.get("context_sources", []):
                st.markdown(f"**[{source['source_id']}] {source['filename']}**")
                st.write(source["text"])
    
        if st.session_state.rag_history:
            with st.expander("Session chat history"):
                for turn in reversed(st.session_state.rag_history):
                    st.markdown(f"**Question:** {turn['question']}")
                    st.markdown(f"**Answer:** {turn['result']['answer']}")
                    st.divider()
    
    
    # ============================================================

# ============================================================
# RETRIEVAL PIPELINE VISUAL
# ============================================================

st.markdown("""
<div class="hse-pipeline">
  <div class="hse-pipeline-label">⌁ &nbsp; Retrieval Pipeline</div>
  <div class="hse-stage hse-dense"><b>✣</b><span>Dense Retrieval<small>BGE-small</small></span></div>
  <div class="hse-arrow">→</div>
  <div class="hse-stage hse-sparse"><b>▤</b><span>Sparse Retrieval<small>BM25</small></span></div>
  <div class="hse-arrow">→</div>
  <div class="hse-stage hse-rrf"><b>⌘</b><span>RRF Fusion<small>Rank fusion</small></span></div>
  <div class="hse-arrow">→</div>
  <div class="hse-stage hse-rerank"><b>🏆</b><span>Cross-Encoder<small>Reranking</small></span></div>
</div>
""", unsafe_allow_html=True)

# 15. FOOTER
# ============================================================

st.divider()

st.caption(
    "Hybrid Search Engine | BGE-small + Qdrant + BM25 + RRF + Cross-Encoder Reranking"
)
