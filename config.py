# config.py
"""
Configuration for Advanced RAG Project
"""

import os
from dataclasses import dataclass
from typing import List

@dataclass
class Config:
    # GROQ Settings
    groq_api_key: str = "api_key"
    llm_model: str = "openai/gpt-oss-20b"
    
    # Embedding Settings
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384
    
    # Reranker Settings
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"
    
    # Retrieval Settings
    top_k_dense: int = 20
    top_k_sparse: int = 20
    top_k_hybrid: int = 15
    top_k_rerank: int = 5
    
    # RRF Settings
    rrf_k: int = 60
    
    # HYDE Settings
    hyde_enabled: bool = True
    hyde_num_hypotheses: int = 1
    
    # CRAG Settings
    crag_enabled: bool = True
    crag_web_fallback: bool = False  # Set True if you have web search API
    
    # Self-RAG Settings
    self_rag_enabled: bool = True
    relevance_threshold: float = 0.7

# Global config instance
config = Config()

# Set API key
os.environ["GROQ_API_KEY"] = config.groq_api_key