# core/03_hybrid_search.py
"""
Hybrid Search combining Dense + Sparse with Reciprocal Rank Fusion (RRF)
This is where both detectives work together!
"""

import json
from typing import List, Dict, Tuple
from collections import defaultdict
from config import config
from core.core_01_dense_retriever import DenseRetriever
from core.core_02_sparse_retriever import SparseRetriever


class HybridRetriever:
    """
    Hybrid retrieval combining dense and sparse search with RRF.
    
    Why hybrid?
    - Dense: Good for semantic similarity ("revenue" matches "earnings")
    - Sparse: Good for exact matches ("GPT-4" must appear in doc)
    - Together: Best of both worlds!
    
    RRF Formula:
    score(d) = Σ 1/(k + rank(d))
    
    Where k=60 is a constant that prevents high ranks from dominating
    """
    
    def __init__(self, documents: List[Dict]):
        self.documents = documents
        self.dense_retriever = DenseRetriever(documents)
        self.sparse_retriever = SparseRetriever(documents)
    
    def _reciprocal_rank_fusion(
        self, 
        dense_results: List[Tuple[Dict, float]],
        sparse_results: List[Tuple[Dict, float]],
        k: int = None
    ) -> List[Tuple[Dict, float]]:
        """
        Combine results using Reciprocal Rank Fusion.
        
        Args:
            dense_results: Results from dense retriever
            sparse_results: Results from sparse retriever
            k: RRF constant (default 60)
        
        Returns:
            Fused results sorted by RRF score
        """
        if k is None:
            k = config.rrf_k
        
        # Calculate RRF scores
        rrf_scores = defaultdict(float)
        
        # Add scores from dense results
        for rank, (doc, score) in enumerate(dense_results, start=1):
            doc_id = doc['id']
            rrf_scores[doc_id] += 1.0 / (k + rank)
        
        # Add scores from sparse results
        for rank, (doc, score) in enumerate(sparse_results, start=1):
            doc_id = doc['id']
            rrf_scores[doc_id] += 1.0 / (k + rank)
        
        # Create lookup for documents
        doc_lookup = {doc['id']: doc for doc in self.documents}
        
        # Sort by RRF score
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        
        # Return results with scores
        results = [(doc_lookup[doc_id], rrf_scores[doc_id]) for doc_id in sorted_ids]
        
        return results
    
    def retrieve(
        self, 
        query: str, 
        top_k: int = None,
        dense_top_k: int = None,
        sparse_top_k: int = None
    ) -> List[Tuple[Dict, float]]:
        """
        Hybrid retrieval with RRF fusion.
        """
        if top_k is None:
            top_k = config.top_k_hybrid
        if dense_top_k is None:
            dense_top_k = config.top_k_dense
        if sparse_top_k is None:
            sparse_top_k = config.top_k_sparse
        
        # Get results from both retrievers
        dense_results = self.dense_retriever.retrieve(query, top_k=dense_top_k)
        sparse_results = self.sparse_retriever.retrieve(query, top_k=sparse_top_k)
        
        # Fuse with RRF
        fused_results = self._reciprocal_rank_fusion(dense_results, sparse_results)
        
        # Return top_k
        return fused_results[:top_k]
    
    def retrieve_with_details(
        self, 
        query: str,
        top_k: int = None
    ) -> Dict:
        """
        Returns detailed results showing how fusion works.
        Great for understanding and debugging!
        """
        if top_k is None:
            top_k = config.top_k_hybrid
        
        dense_results = self.dense_retriever.retrieve(query, top_k=10)
        sparse_results = self.sparse_retriever.retrieve(query, top_k=10)
        fused_results = self.retrieve(query, top_k=top_k)
        
        return {
            "query": query,
            "dense_results": [(doc['title'], score) for doc, score in dense_results[:5]],
            "sparse_results": [(doc['title'], score) for doc, score in sparse_results[:5]],
            "fused_results": [(doc['title'], score) for doc, score in fused_results],
            "dense_only_ids": {doc['id'] for doc, _ in dense_results},
            "sparse_only_ids": {doc['id'] for doc, _ in sparse_results},
            "overlap_ids": {doc['id'] for doc, _ in dense_results} & {doc['id'] for doc, _ in sparse_results}
        }


# Quick test
if __name__ == "__main__":
    with open("data/sample_docs.json") as f:
        docs = json.load(f)
    
    retriever = HybridRetriever(docs)
    
    # Test query that benefits from hybrid
    query = "transformer attention self-attention mechanism"
    results = retriever.retrieve_with_details(query)
    
    print(f"\n🔍 Query: '{query}'")
    print("=" * 60)
    print("\n📚 Dense (Semantic) Results:")
    for i, (title, score) in enumerate(results['dense_results'], 1):
        print(f"  {i}. {title} (score: {score:.4f})")
    
    print("\n📚 Sparse (Keyword) Results:")
    for i, (title, score) in enumerate(results['sparse_results'], 1):
        print(f"  {i}. {title} (score: {score:.4f})")
    
    print(f"\n🔄 Overlap: {len(results['overlap_ids'])} documents in both lists")
    
    print("\n🏆 FUSED Results (RRF):")
    for i, (title, score) in enumerate(results['fused_results'], 1):
        print(f"  {i}. {title} (RRF score: {score:.6f})")