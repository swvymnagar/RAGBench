# RAGBench: Retrieval-Augmented Generation Evaluation Framework

A research-oriented project for building, benchmarking, and explaining modern RAG retrieval pipelines. This project separates retrieval quality from generation quality to objectively measure how different indexing, chunking, embedding, and reranking strategies affect end-to-end performance.

## Problem Statement
Standard RAG demonstrations often use subjective, cherry-picked queries. RAGBench is designed to answer a rigorous engineering question: **Which retrieval pipeline works best, under what conditions, and why?** It evaluates lexical retrieval, dense vector retrieval, hybrid retrieval, and cross-encoder reranking against ground-truth relevance judgments.

## Architecture

```mermaid
graph TD
    A[Dataset Docs & Queries] --> B[Chunking Engine]
    B --> C(BM25 Lexical Index)
    B --> D(FAISS Dense Index)
    
    C -->|Top-K| E{Hybrid Fusion RRF}
    D -->|Top-K| E
    
    E --> F[Cross-Encoder Reranker]
    F -->|Ranked Context| G[LLM Generator]
    G --> H[Generated Answer]
    
    H --> I[Evaluation Layer]
    F --> I
```

## Features & Retrieval Methods
- **BM25 Baseline**: Fast, interpretable lexical retrieval robust to vocabulary constraints.
- **Dense FAISS Retrieval**: Semantic search using `sentence-transformers` and FAISS `IndexFlatIP`.
- **Hybrid Retrieval**: Combines BM25 and Dense scores using Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking**: Re-scores top hybrid candidates to maximize precision.
- **Controlled Evaluation**: Measures `Recall@K`, `NDCG@K`, and `MRR` against the SciFact dataset.

## How to Reproduce

1. **Install dependencies:**
```bash
python -m venv venv
# Windows
.\venv\Scripts\Activate.ps1 
# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

2. **Run an automated experiment:**
Experiments are driven by JSON configs to ensure reproducibility.
```bash
python experiments/runner.py experiments/config.json
```

3. **Launch the interactive dashboard:**
```bash
streamlit run frontend/app.py
```

## Experimental Setup & Ablations (Example Design)
RAGBench supports controlled ablations. You can configure experiments to test:
- **Retrieval Architecture**: How much does each additional retrieval component contribute?
- **Chunk Size**: Where is the quality/noise balance for 128 vs 256 vs 512 tokens?
- **Reranking Depth**: How much candidate recall is worth the additional reranking latency?

## Limitations & Future Work
- **Limitations**: The current implementation utilizes a Mock LLM for generation. To run end-to-end RAG metrics (Faithfulness), an LLM API (OpenAI/Anthropic) must be integrated into `generation/llm.py`.
- **Future Work**: Add approximate nearest neighbors (HNSW) in FAISS to measure the latency vs. quality trade-off on larger datasets.

---
*Built for SDE internship and research demonstrations.*
