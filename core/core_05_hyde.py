# core/05_hyde.py
"""
HYDE: Hypothetical Document Embeddings
Generate fake answers to improve retrieval
"""

import json
from typing import List, Dict, Optional
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from config import config


class HYDEGenerator:
    """
    Generates hypothetical documents to improve retrieval.
    
    The Problem:
    - Query: "What causes diabetes?" (short)
    - Documents: Long medical articles
    - Mismatch makes embedding similarity less effective
    
    HYDE Solution:
    1. Ask LLM to write a hypothetical answer
    2. Embed this longer, document-like text
    3. Search with this instead of the short query
    
    Now you're comparing document-like text to documents!
    """
    
    def __init__(self, llm=None):
        if llm is None:
            self.llm = ChatGroq(model=config.llm_model, temperature=0.7)
        else:
            self.llm = llm
        
        self.prompt = PromptTemplate.from_template(
            """Please write a comprehensive, factual paragraph that would answer the following question. 
            Write it as if you are an expert explaining the topic in a textbook or technical document.
            Include specific details, terms, and explanations that would typically appear in such a document.

            Question: {question}
            
            Hypothetical Answer:"""
        )
    
    def generate_hypothetical_doc(self, query: str) -> str:
        """Generate a hypothetical document for the query"""
        response = self.llm.invoke(self.prompt.format(question=query))
        return response.content
    
    def generate_multiple_hypotheses(
        self, 
        query: str, 
        num_hypotheses: int = None
    ) -> List[str]:
        """Generate multiple hypothetical documents for diverse retrieval"""
        if num_hypotheses is None:
            num_hypotheses = config.hyde_num_hypotheses
        
        hypotheses = []
        for i in range(num_hypotheses):
            if i == 0:
                # First hypothesis: straightforward answer
                hyp = self.generate_hypothetical_doc(query)
            else:
                # Additional hypotheses: different perspectives
                perspective_prompt = PromptTemplate.from_template(
                    """Write a paragraph about "{question}" from a different technical angle 
                    than a standard textbook explanation. Focus on practical applications 
                    or implementation details.
                    
                    Alternative Explanation:"""
                )
                response = self.llm.invoke(perspective_prompt.format(question=query))
                hyp = response.content
            
            hypotheses.append(hyp)
        
        return hypotheses


class HYDERetriever:
    """
    Retriever that uses HYDE to improve search.
    Can be wrapped around any base retriever.
    """
    
    def __init__(self, base_retriever, hyde_generator: HYDEGenerator = None):
        self.base_retriever = base_retriever
        self.hyde_generator = hyde_generator or HYDEGenerator()
        self.enabled = config.hyde_enabled
    
    def retrieve(
        self, 
        query: str, 
        top_k: int = None,
        use_hyde: bool = None
    ) -> List:
        """
        Retrieve using HYDE if enabled, otherwise use original query.
        """
        if use_hyde is None:
            use_hyde = self.enabled
        
        if not use_hyde:
            return self.base_retriever.retrieve(query, top_k=top_k)
        
        # Generate hypothetical document
        hypothetical_doc = self.hyde_generator.generate_hypothetical_doc(query)
        
        # Use hypothetical doc for retrieval instead of original query
        results = self.base_retriever.retrieve(hypothetical_doc, top_k=top_k)
        
        return results, hypothetical_doc


# Quick test
if __name__ == "__main__":
    from core_03_hybrid_search import HybridRetriever
    
    with open("data/sample_docs.json") as f:
        docs = json.load(f)
    
    # Create base retriever
    hybrid = HybridRetriever(docs)
    
    # Test query
    query = "How do machines learn from data?"
    
    print(f"\n🔍 Original Query: '{query}'")
    print("=" * 60)
    
    # Without HYDE
    print("\n📋 Results WITHOUT HYDE:")
    results_no_hyde = hybrid.retrieve(query, top_k=3)
    for i, (doc, score) in enumerate(results_no_hyde, 1):
        print(f"  {i}. {doc['title']} (score: {score:.6f})")
    
    # With HYDE
    print("\n📝 Generating hypothetical document...")
    hyde_gen = HYDEGenerator()
    hyde_doc = hyde_gen.generate_hypothetical_doc(query)
    
    print(f"\n📄 Hypothetical Document:\n{hyde_doc[:300]}...\n")
    
    print("\n📋 Results WITH HYDE:")
    hyde_retriever = HYDERetriever(hybrid, hyde_gen)
    results_hyde, _ = hyde_retriever.retrieve(query, top_k=3, use_hyde=True)
    for i, (doc, score) in enumerate(results_hyde, 1):
        print(f"  {i}. {doc['title']} (score: {score:.6f})")
    
    print("\n💡 Compare the rankings - HYDE often improves semantic matches!")