import re
from typing import List, Dict, Any

class Chunker:
    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str) -> List[str]:
        """
        Simple word-based chunker. 
        In a production system, use a tokenizer like tiktoken.
        """
        words = text.split()
        chunks = []
        
        if not words:
            return chunks
            
        for i in range(0, len(words), self.chunk_size - self.overlap):
            chunk = " ".join(words[i:i + self.chunk_size])
            chunks.append(chunk)
            
            if i + self.chunk_size >= len(words):
                break
                
        return chunks

    def chunk_corpus(self, corpus: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """
        Takes a BEIR corpus and chunks the text of each document.
        Returns a new corpus where each chunk is a separate document.
        The document IDs are appended with _chunk{i}.
        """
        chunked_corpus = {}
        for doc_id, doc in corpus.items():
            text = doc.get("title", "") + " " + doc.get("text", "")
            chunks = self.chunk_text(text)
            
            for i, chunk_text in enumerate(chunks):
                chunk_id = f"{doc_id}_chunk{i}"
                chunked_corpus[chunk_id] = {
                    "title": doc.get("title", ""),
                    "text": chunk_text,
                    "metadata": {
                        "original_doc_id": doc_id,
                        "chunk_index": i
                    }
                }
        return chunked_corpus
