from typing import List, Tuple, Dict

class HybridRetriever:
    def __init__(self, bm25_retriever, dense_retriever, rrf_k: int = 60):
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Retrieves using both BM25 and DenseFAISS, and combines results using RRF.
        """
        # Retrieve more than top_k for fusion to work well
        retrieve_k = max(top_k * 2, 50)
        
        bm25_results = self.bm25_retriever.retrieve(query, top_k=retrieve_k)
        dense_results = self.dense_retriever.retrieve(query, top_k=retrieve_k)
        
        rrf_scores = {}
        
        # Add BM25 RRF score
        for rank, (doc_id, _) in enumerate(bm25_results):
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = 0.0
            rrf_scores[doc_id] += 1.0 / (self.rrf_k + rank + 1)
            
        # Add Dense RRF score
        for rank, (doc_id, _) in enumerate(dense_results):
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = 0.0
            rrf_scores[doc_id] += 1.0 / (self.rrf_k + rank + 1)
            
        # Sort and return top_k
        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]
