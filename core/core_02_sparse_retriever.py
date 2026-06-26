# core/02_sparse_retriever.py
"""
Sparse Retriever using BM25
This is your "Detective Sparse" - finds exact keyword matches
"""

import json
import re
from rank_bm25 import BM25Okapi
from typing import List, Dict, Tuple
from config import config


class SparseRetriever:
    """
    Sparse retrieval using BM25 algorithm.
    
    How it works:
    1. Tokenize documents into words
    2. Build inverted index (which words appear in which documents)
    3. At query time, score documents based on term frequency and document frequency
    
    BM25 is great for:
    - Exact keyword matches
    - Technical terms, IDs, names
    - When you need precise matching
    """
    
    def __init__(self, documents: List[Dict]):
        self.documents = documents
        self.bm25 = None
        self.tokenized_docs = None
        
        self._build_index()
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization - lowercasing and splitting on non-alphanumeric"""
        text = text.lower()
        tokens = re.findall(r'\w+', text)
        return tokens
    
    def _build_index(self):
        """Build BM25 index"""
        print("🔨 Building sparse (BM25) index...")
        
        # Tokenize all documents
        self.tokenized_docs = []
        for doc in self.documents:
            # Combine title and content, then tokenize
            text = f"{doc['title']}. {doc['content']}"
            tokens = self._tokenize(text)
            self.tokenized_docs.append(tokens)
        
        # Create BM25 index
        self.bm25 = BM25Okapi(self.tokenized_docs)
        
        print(f"✅ Sparse index built with {len(self.documents)} documents")
    
    def retrieve(self, query: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        """
        Retrieve documents using BM25 scoring.
        
        Returns: List of (document, bm25_score) tuples
        """
        if top_k is None:
            top_k = config.top_k_sparse
        
        # Tokenize query
        query_tokens = self._tokenize(query)
        
        # Get BM25 scores for all documents
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Format results
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only return docs with positive scores
                results.append((self.documents[idx], float(scores[idx])))
        
        return results


import numpy as np  # Need this for argsort

# Quick test
if __name__ == "__main__":
    # Load sample data
    with open("data/sample_docs.json") as f:
        docs = json.load(f)
    
    # Create retriever
    retriever = SparseRetriever(docs)
    
    # Test query - note how BM25 handles exact terms
    query = "transformer attention mechanism"
    results = retriever.retrieve(query, top_k=3)
    
    print(f"\n🔍 Query: '{query}'")
    print("=" * 50)
    for doc, score in results:
        print(f"Score: {score:.4f} | {doc['title']}")
        print(f"Content: {doc['content'][:100]}...\n")