from rank_bm25 import BM25Okapi
from typing import List, Dict, Any, Tuple

class BM25Retriever:
    def __init__(self):
        self.bm25 = None
        self.doc_ids = []

    def index(self, corpus: Dict[str, Dict[str, Any]]):
        """
        Indexes the corpus using BM25.
        """
        self.doc_ids = list(corpus.keys())
        tokenized_corpus = []
        for doc_id in self.doc_ids:
            doc = corpus[doc_id]
            text = doc.get("title", "") + " " + doc.get("text", "")
            tokenized_corpus.append(text.split(" "))
            
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Retrieves top-k documents for a query.
        Returns a list of (doc_id, score) tuples.
        """
        if self.bm25 is None:
            raise ValueError("Corpus not indexed yet.")
            
        tokenized_query = query.split(" ")
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k indices
        top_k_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results = [(self.doc_ids[i], scores[i]) for i in top_k_indices]
        return results
