import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Tuple
import logging

logging.basicConfig(level=logging.INFO)

class DenseFAISSRetriever:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        logging.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.doc_ids = []

    def index_corpus(self, corpus: Dict[str, Dict[str, Any]], batch_size: int = 64):
        """
        Embeds the corpus and builds a FAISS Exact search index (IndexFlatIP).
        """
        self.doc_ids = list(corpus.keys())
        texts = [doc.get("title", "") + " " + doc.get("text", "") for doc in corpus.values()]
        
        logging.info(f"Encoding {len(texts)} documents...")
        embeddings = self.model.encode(texts, batch_size=batch_size, show_progress_bar=True)
        
        # Normalize for Inner Product (Cosine Similarity)
        faiss.normalize_L2(embeddings)
        
        dimension = embeddings.shape[1]
        logging.info(f"Building FAISS IndexFlatIP with dimension {dimension}...")
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)
        
        logging.info("Indexing complete.")

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Retrieves top-k documents for a query using FAISS vector search.
        """
        if self.index is None:
            raise ValueError("Corpus not indexed yet.")
            
        # Encode query
        query_embedding = self.model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for i in range(top_k):
            idx = indices[0][i]
            if idx != -1:
                results.append((self.doc_ids[idx], float(scores[0][i])))
                
        return results
