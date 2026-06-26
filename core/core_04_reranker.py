# core/04_reranker.py
"""
Cross-Encoder Reranker
The slow but accurate judge that re-ranks your results
"""

import json
from typing import List, Dict, Tuple
from sentence_transformers import CrossEncoder
from config import config


class CrossEncoderReranker:
    """
    Reranks retrieved documents using a cross-encoder model.
    
    Why rerank?
    - Initial retrieval (bi-encoder) is fast but less accurate
    - Cross-encoder sees query+doc together, more nuanced
    - Strategy: Retrieve many → Rerank to few
    
    Trade-off:
    - Bi-encoder: O(1) per doc (embed once, search fast)
    - Cross-encoder: O(n) per query (must process each doc)
    """
    
    def __init__(self, model_name: str = None):
        if model_name is None:
            model_name = config.reranker_model
        
        print(f"🔧 Loading cross-encoder: {model_name}")
        self.model = CrossEncoder(model_name)
        print("✅ Cross-encoder loaded")
    
    def rerank(
        self, 
        query: str, 
        documents: List[Dict], 
        top_k: int = None
    ) -> List[Tuple[Dict, float]]:
        """
        Rerank documents based on relevance to query.
        
        Args:
            query: User's question
            documents: List of document dicts to rerank
            top_k: How many to return
        
        Returns:
            Reranked list of (document, relevance_score) tuples
        """
        if top_k is None:
            top_k = config.top_k_rerank
        if not documents:
            return []
        
        # Prepare query-document pairs for cross-encoder
        pairs = [
            (query, f"{doc['title']}. {doc['content']}")
            for doc in documents
        ]
        
        # Get relevance scores
        scores = self.model.predict(pairs, show_progress_bar=False)
        
        # Pair documents with scores and sort
        doc_scores = list(zip(documents, scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        return doc_scores[:top_k]


# Alternative: Cohere Reranker (API-based, often better)
class CohereReranker:
    """
    Cohere's Rerank API - often better than open-source models.
    Requires COHERE_API_KEY environment variable.
    """
    
    def __init__(self):
        import os
        try:
            import cohere
            api_key = os.getenv("COHERE_API_KEY")
            if not api_key:
                raise ValueError("COHERE_API_KEY not set")
            self.client = cohere.Client(api_key)
            self.available = True
            print("✅ Cohere reranker initialized")
        except (ImportError, ValueError) as e:
            print(f"⚠️ Cohere not available: {e}")
            self.available = False
    
    def rerank(
        self, 
        query: str, 
        documents: List[Dict], 
        top_k: int = None
    ) -> List[Tuple[Dict, float]]:
        if not self.available:
            return [(doc, 0.0) for doc in documents[:top_k or 5]]
        
        if top_k is None:
            top_k = config.top_k_rerank
        
        # Prepare documents
        docs_text = [f"{doc['title']}. {doc['content']}" for doc in documents]
        
        # Call Cohere API
        response = self.client.rerank(
            model="rerank-english-v3.0",
            query=query,
            documents=docs_text,
            top_n=top_k
        )
        
        # Format results
        results = []
        for result in response.results:
            doc = documents[result.index]
            results.append((doc, result.relevance_score))
        
        return results


# Quick test
if __name__ == "__main__":
    from core_03_hybrid_search import HybridRetriever
    
    with open("data/sample_docs.json") as f:
        docs = json.load(f)
    
    # Get initial results from hybrid search
    hybrid = HybridRetriever(docs)
    initial_results = hybrid.retrieve("How does attention work in transformers?", top_k=10)
    
    print("\n📋 Initial Hybrid Results (Top 5):")
    for i, (doc, score) in enumerate(initial_results[:5], 1):
        print(f"  {i}. {doc['title']} (RRF: {score:.6f})")
    
    # Rerank with cross-encoder
    reranker = CrossEncoderReranker()
    reranked = reranker.rerank("How does attention work in transformers?", 
                                [doc for doc, _ in initial_results],
                                top_k=5)
    
    print("\n🎯 After Cross-Encoder Reranking (Top 5):")
    for i, (doc, score) in enumerate(reranked, 1):
        print(f"  {i}. {doc['title']} (Relevance: {score:.4f})")
    
    print("\n📊 Notice how the order might change - cross-encoder is more accurate!")