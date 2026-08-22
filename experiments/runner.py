import json
import os
import time
from typing import Dict, Any
import logging

from ingestion.download import download_and_load_dataset
from ingestion.chunker import Chunker
from retrieval.bm25 import BM25Retriever
from retrieval.dense_faiss import DenseFAISSRetriever
from retrieval.hybrid import HybridRetriever
from retrieval.reranker import CrossEncoderReranker
from generation.llm import MockLLM
from evaluation.retrieval_metrics import get_recall_at_k, get_ndcg_at_k, get_mrr
from evaluation.rag_metrics import get_context_recall, get_faithfulness, get_factual_correctness

logging.basicConfig(level=logging.INFO)

def run_experiment(config_path: str):
    """
    Runs a full pipeline experiment based on a configuration file.
    """
    with open(config_path, "r") as f:
        config = json.load(f)
        
    logging.info(f"Running experiment with config: {config}")
    
    # 1. Dataset & Chunking
    corpus, queries, qrels = download_and_load_dataset(dataset_name=config.get("dataset", "scifact"))
    
    # Use subset for faster testing if specified
    if "subset_size" in config:
        corpus = dict(list(corpus.items())[:config["subset_size"]])
        
    chunker = Chunker(chunk_size=config.get("chunk_size", 512), overlap=50)
    chunked_corpus = chunker.chunk_corpus(corpus)
    
    # 2. Setup Retrievers
    bm25 = None
    dense = None
    retriever_type = config.get("retriever", "hybrid")
    
    if retriever_type in ["bm25", "hybrid"]:
        bm25 = BM25Retriever()
        bm25.index(chunked_corpus)
        
    if retriever_type in ["dense", "hybrid"]:
        dense = DenseFAISSRetriever(model_name=config.get("embedding_model", "all-MiniLM-L6-v2"))
        dense.index_corpus(chunked_corpus)
        
    if retriever_type == "bm25":
        retriever = bm25
    elif retriever_type == "dense":
        retriever = dense
    elif retriever_type == "hybrid":
        retriever = HybridRetriever(bm25, dense)
    else:
        raise ValueError(f"Unknown retriever type: {retriever_type}")
        
    reranker = None
    if config.get("rerank", False):
        reranker = CrossEncoderReranker()
        
    llm = MockLLM()
    
    # 3. Run Pipeline
    top_k = config.get("top_k", 10)
    rerank_candidates = config.get("rerank_candidates", 50)
    
    retrieval_results = {}
    generation_results = {}
    
    start_time = time.time()
    
    query_count = min(len(queries), config.get("num_queries", 100))
    test_queries = dict(list(queries.items())[:query_count])
    
    for query_id, query_text in test_queries.items():
        # Retrieve
        if reranker:
            candidates = retriever.retrieve(query_text, top_k=rerank_candidates)
            context = reranker.rerank(query_text, candidates, chunked_corpus, top_k=top_k)
        else:
            context = retriever.retrieve(query_text, top_k=top_k)
            
        retrieval_results[query_id] = {chunk_id: score for chunk_id, score in context}
        
        # Generate
        answer = llm.generate_answer(query_text, context, chunked_corpus)
        generation_results[query_id] = answer
        
    latency = (time.time() - start_time) / query_count * 1000 # ms per query
    
    # 4. Evaluation
    metrics = {
        "Retrieval": {
            f"Recall@{top_k}": get_recall_at_k(qrels, retrieval_results, top_k),
            f"NDCG@{top_k}": get_ndcg_at_k(qrels, retrieval_results, top_k),
            "MRR": get_mrr(qrels, retrieval_results)
        },
        "Generation": {
            "Context Recall": get_context_recall(qrels, retrieval_results, top_k),
            "Faithfulness": get_faithfulness(generation_results, retrieval_results),
            "Factual Correctness": get_factual_correctness(generation_results, {})
        },
        "System": {
            "Latency (ms/query)": latency
        }
    }
    
    # 5. Save Results
    run_name = config.get("run_name", "run_001")
    out_dir = os.path.join("experiments", run_name)
    os.makedirs(out_dir, exist_ok=True)
    
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
        
    logging.info(f"Experiment finished. Results saved to {out_dir}/metrics.json")
    print("\nFinal Metrics:")
    print(json.dumps(metrics, indent=4))

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        run_experiment(sys.argv[1])
    else:
        print("Usage: python runner.py <config.json>")
