from sentence_transformers import CrossEncoder
from typing import List, Tuple, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)

class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        logging.info(f"Loading cross-encoder model: {model_name}")
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidate_docs: List[Tuple[str, float]], corpus: Dict[str, Dict[str, Any]], top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Reranks a list of candidate documents using a cross-encoder.
        """
        if not candidate_docs:
            return []
            
        pairs = []
        doc_ids = []
        for doc_id, _ in candidate_docs:
            # Reconstruct chunk text if needed or just use text
            doc = corpus.get(doc_id, {})
            text = doc.get("title", "") + " " + doc.get("text", "")
            pairs.append((query, text))
            doc_ids.append(doc_id)
            
        logging.info(f"Reranking {len(pairs)} candidates...")
        scores = self.model.predict(pairs)
        
        # Combine doc_ids with new scores
        scored_docs = [(doc_ids[i], float(scores[i])) for i in range(len(scores))]
        
        # Sort by cross-encoder score
        sorted_docs = sorted(scored_docs, key=lambda x: x[1], reverse=True)
        return sorted_docs[:top_k]
