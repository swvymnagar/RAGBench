import sys
import os

# Add parent directory to path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.download import download_and_load_dataset
from ingestion.chunker import Chunker
from retrieval.bm25 import BM25Retriever
from retrieval.dense_faiss import DenseFAISSRetriever
from retrieval.hybrid import HybridRetriever
from retrieval.reranker import CrossEncoderReranker

def main():
    print("Downloading and loading dataset...")
    corpus, queries, qrels = download_and_load_dataset(dataset_name="scifact")
    
    print(f"Loaded {len(corpus)} documents.")
    
    # We'll just index a small subset for a quick test
    subset_corpus = dict(list(corpus.items())[:1000])
    
    print("Chunking...")
    chunker = Chunker(chunk_size=128, overlap=20)
    chunked_corpus = chunker.chunk_corpus(subset_corpus)
    print(f"Created {len(chunked_corpus)} chunks.")
    
    print("\n--- Testing BM25 ---")
    bm25 = BM25Retriever()
    bm25.index(chunked_corpus)
    
    test_query_id = list(queries.keys())[0]
    test_query = queries[test_query_id]
    print(f"Testing Query: {test_query}")
    
    bm25_results = bm25.retrieve(test_query, top_k=5)
    print("Top 5 BM25 Results:")
    for chunk_id, score in bm25_results:
        doc = chunked_corpus[chunk_id]
        print(f"[{chunk_id}] (Score: {score:.2f}) -> {doc['text'][:100]}...")

    print("\n--- Testing Dense FAISS ---")
    dense = DenseFAISSRetriever()
    dense.index_corpus(chunked_corpus)
    dense_results = dense.retrieve(test_query, top_k=5)
    print("Top 5 Dense FAISS Results:")
    for chunk_id, score in dense_results:
        doc = chunked_corpus[chunk_id]
        print(f"[{chunk_id}] (Score: {score:.2f}) -> {doc['text'][:100]}...")

    print("\n--- Testing Hybrid RRF ---")
    hybrid = HybridRetriever(bm25, dense)
    hybrid_results = hybrid.retrieve(test_query, top_k=5)
    print("Top 5 Hybrid Results:")
    for chunk_id, score in hybrid_results:
        doc = chunked_corpus[chunk_id]
        print(f"[{chunk_id}] (Score: {score:.2f}) -> {doc['text'][:100]}...")

    print("\n--- Testing Reranker ---")
    reranker = CrossEncoderReranker()
    # Rerank the top 20 hybrid results
    candidates = hybrid.retrieve(test_query, top_k=20)
    reranked_results = reranker.rerank(test_query, candidates, chunked_corpus, top_k=5)
    print("Top 5 Reranked Results:")
    for chunk_id, score in reranked_results:
        doc = chunked_corpus[chunk_id]
        print(f"[{chunk_id}] (Score: {score:.2f}) -> {doc['text'][:100]}...")

if __name__ == "__main__":
    main()
