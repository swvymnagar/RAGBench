import streamlit as st
import json
import os
import sys

# Add parent directory to path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.download import download_and_load_dataset
from ingestion.chunker import Chunker
from retrieval.bm25 import BM25Retriever
from retrieval.dense_faiss import DenseFAISSRetriever
from retrieval.hybrid import HybridRetriever
from retrieval.reranker import CrossEncoderReranker
from generation.llm import GeminiLLM

st.set_page_config(page_title="RAGBench Dashboard", layout="wide")

st.title("RAGBench: Retrieval Evaluation Framework")
st.markdown("This dashboard demonstrates the RAG pipeline. Select a retriever and a query to see the evidence and generated answer.")

@st.cache_resource
def load_data_and_models():
    corpus, queries, qrels = download_and_load_dataset(dataset_name="scifact")
    subset_corpus = dict(list(corpus.items())[:1000])
    
    chunker = Chunker(chunk_size=256, overlap=50)
    chunked_corpus = chunker.chunk_corpus(subset_corpus)
    
    bm25 = BM25Retriever()
    bm25.index(chunked_corpus)
    
    dense = DenseFAISSRetriever()
    dense.index_corpus(chunked_corpus)
    
    hybrid = HybridRetriever(bm25, dense)
    reranker = CrossEncoderReranker()
    
    return chunked_corpus, queries, bm25, dense, hybrid, reranker

with st.spinner("Loading models and indexing data..."):
    corpus, queries, bm25, dense, hybrid, reranker = load_data_and_models()

st.sidebar.header("Configuration")
gemini_api_key = st.sidebar.text_input("Gemini API Key", type="password", help="Enter your Google Gemini API key to enable real LLM generation.")
retriever_type = st.sidebar.selectbox("Retriever", ["BM25", "Dense FAISS", "Hybrid", "Hybrid + Reranker"])
top_k = st.sidebar.slider("Top K", min_value=1, max_value=20, value=5)

# Initialize LLM with API key if provided
llm = GeminiLLM(api_key=gemini_api_key if gemini_api_key else None)

query_list = list(queries.values())[:20]
selected_query = st.selectbox("Select a Query", query_list)

if st.button("Run Pipeline"):
    # Select retriever
    if retriever_type == "BM25":
        results = bm25.retrieve(selected_query, top_k=top_k)
    elif retriever_type == "Dense FAISS":
        results = dense.retrieve(selected_query, top_k=top_k)
    elif retriever_type == "Hybrid":
        results = hybrid.retrieve(selected_query, top_k=top_k)
    elif retriever_type == "Hybrid + Reranker":
        candidates = hybrid.retrieve(selected_query, top_k=20)
        results = reranker.rerank(selected_query, candidates, corpus, top_k=top_k)

    # Generate answer
    with st.spinner("Generating answer with Gemini..."):
        answer = llm.generate_answer(selected_query, results, corpus)

    # Display Answer
    st.subheader("Generated Answer")
    if not gemini_api_key:
        st.warning("⚠️ You are currently using the pipeline without an API key, so the generation is mocked. Enter a Gemini API Key in the sidebar to generate real answers.")
    st.write(answer)
    
    # Display Evidence
    st.subheader("Retrieved Evidence")
    for i, (chunk_id, score) in enumerate(results):
        doc = corpus.get(chunk_id, {})
        with st.expander(f"[{i+1}] {doc.get('title', 'Unknown Title')} (Score: {score:.4f})"):
            st.write(f"**Chunk ID:** {chunk_id}")
            st.write(doc.get("text", ""))
