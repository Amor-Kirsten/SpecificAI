import json
import os
import math
from typing import List, Dict, Any

class SimpleVectorStore:
    def __init__(self, storage_path: str = "vector_index.json"):
        self.storage_path = storage_path
        # Schema: { document_name: [ { "text": str, "embedding": List[float], "chunk_index": int } ] }
        self.index: Dict[str, List[Dict[str, Any]]] = {}
        self.load()

    def load(self):
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    self.index = json.load(f)
            except Exception as e:
                print(f"Error loading index: {e}")
                self.index = {}
        else:
            self.index = {}

    def save(self):
        try:
            with open(self.storage_path, "w", encoding="utf-8") as f:
                json.dump(self.index, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error saving index: {e}")

    def add_document(self, doc_name: str, chunks: List[str], embeddings: List[List[float]]):
        """
        Adds a document with its text chunks and their pre-computed embeddings.
        If the document already exists, it is overwritten.
        """
        doc_chunks = []
        for i, (chunk_text, emb) in enumerate(zip(chunks, embeddings)):
            doc_chunks.append({
                "text": chunk_text,
                "embedding": emb,
                "chunk_index": i
            })
        self.index[doc_name] = doc_chunks
        self.save()

    def delete_document(self, doc_name: str) -> bool:
        if doc_name in self.index:
            del self.index[doc_name]
            self.save()
            return True
        return False

    def clear(self):
        self.index = {}
        if os.path.exists(self.storage_path):
            try:
                os.remove(self.storage_path)
            except Exception as e:
                print(f"Error removing storage file: {e}")
        self.save()

    def get_documents_summary(self) -> List[Dict[str, Any]]:
        summary = []
        for doc_name, chunks in self.index.items():
            summary.append({
                "name": doc_name,
                "chunks_count": len(chunks),
                "total_chars": sum(len(c["text"]) for c in chunks)
            })
        return summary

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        dot_product = sum(x * y for x, y in zip(a, b))
        magnitude_a = math.sqrt(sum(x * x for x in a))
        magnitude_b = math.sqrt(sum(x * x for x in b))
        if magnitude_a == 0.0 or magnitude_b == 0.0:
            return 0.0
        return dot_product / (magnitude_a * magnitude_b)

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for top_k chunks most similar to query_embedding.
        Returns a list of dicts with: doc_name, text, chunk_index, similarity.
        """
        results = []
        for doc_name, chunks in self.index.items():
            for chunk in chunks:
                similarity = self._cosine_similarity(query_embedding, chunk["embedding"])
                results.append({
                    "doc_name": doc_name,
                    "text": chunk["text"],
                    "chunk_index": chunk["chunk_index"],
                    "similarity": similarity
                })
        
        # Sort by similarity descending
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]

def chunk_text(text: str, chunk_size: int = 300, chunk_overlap: int = 60) -> List[str]:
    """
    Split text into chunks of words.
    """
    words = text.split()
    if not words:
        return []
    
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i : i + chunk_size]
        chunks.append(" ".join(chunk_words))
        step = max(1, chunk_size - chunk_overlap)
        if i + chunk_size >= len(words):
            break
        i += step
        
    return chunks
