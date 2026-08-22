import numpy as np
from typing import Dict, List, Any

def get_recall_at_k(qrels: Dict[str, Dict[str, int]], results: Dict[str, Dict[str, float]], k: int) -> float:
    """
    Computes Recall@K.
    """
    recalls = []
    for query_id, rel_docs in qrels.items():
        if query_id not in results:
            continue
            
        relevant_docs = set([doc_id for doc_id, rel in rel_docs.items() if rel > 0])
        if not relevant_docs:
            continue
            
        retrieved_docs = sorted(results[query_id].items(), key=lambda x: x[1], reverse=True)[:k]
        retrieved_docs = set([doc_id for doc_id, _ in retrieved_docs])
        
        # A document chunk is relevant if its original document is relevant
        # Note: chunk ids are formatted as "doc_id_chunk{i}"
        retrieved_base_docs = set([chunk_id.split("_chunk")[0] for chunk_id in retrieved_docs])
        
        relevant_retrieved = len(relevant_docs.intersection(retrieved_base_docs))
        recalls.append(relevant_retrieved / len(relevant_docs))
        
    return np.mean(recalls) if recalls else 0.0

def get_ndcg_at_k(qrels: Dict[str, Dict[str, int]], results: Dict[str, Dict[str, float]], k: int) -> float:
    """
    Computes NDCG@K.
    """
    ndcgs = []
    for query_id, rel_docs in qrels.items():
        if query_id not in results:
            continue
            
        relevant_docs = {doc_id: rel for doc_id, rel in rel_docs.items() if rel > 0}
        if not relevant_docs:
            continue
            
        retrieved_docs = sorted(results[query_id].items(), key=lambda x: x[1], reverse=True)[:k]
        
        dcg = 0
        for i, (chunk_id, _) in enumerate(retrieved_docs):
            base_doc_id = chunk_id.split("_chunk")[0]
            if base_doc_id in relevant_docs:
                rel = relevant_docs[base_doc_id]
                dcg += (2**rel - 1) / np.log2(i + 2)
                
        # Ideal DCG
        ideal_rels = sorted(relevant_docs.values(), reverse=True)[:k]
        idcg = sum((2**rel - 1) / np.log2(i + 2) for i, rel in enumerate(ideal_rels))
        
        if idcg > 0:
            ndcgs.append(dcg / idcg)
        else:
            ndcgs.append(0.0)
            
    return np.mean(ndcgs) if ndcgs else 0.0

def get_mrr(qrels: Dict[str, Dict[str, int]], results: Dict[str, Dict[str, float]]) -> float:
    """
    Computes Mean Reciprocal Rank (MRR).
    """
    rr = []
    for query_id, rel_docs in qrels.items():
        if query_id not in results:
            continue
            
        relevant_docs = set([doc_id for doc_id, rel in rel_docs.items() if rel > 0])
        if not relevant_docs:
            continue
            
        retrieved_docs = sorted(results[query_id].items(), key=lambda x: x[1], reverse=True)
        
        found = False
        for i, (chunk_id, _) in enumerate(retrieved_docs):
            base_doc_id = chunk_id.split("_chunk")[0]
            if base_doc_id in relevant_docs:
                rr.append(1.0 / (i + 1))
                found = True
                break
                
        if not found:
            rr.append(0.0)
            
    return np.mean(rr) if rr else 0.0
