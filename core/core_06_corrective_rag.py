# core/06_corrective_rag.py
"""
Corrective RAG: Grade retrieved documents before using them
Quality control for your retrieval!
"""

import json
from typing import List, Dict, Tuple, Optional
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from config import config


class DocumentGrader:
    """
    Grades retrieved documents for relevance to the query.
    
    This is the "quality control inspector" in CRAG.
    Each document gets a grade: relevant, irrelevant, or ambiguous.
    """
    
    def __init__(self, llm=None):
        if llm is None:
            self.llm = ChatGroq(model=config.llm_model, temperature=0)
        
        self.prompt = PromptTemplate.from_template(
            """You are a grader assessing relevance of a retrieved document to a user question.

            User Question: {question}
            
            Retrieved Document:
            Title: {doc_title}
            Content: {doc_content}
            
            Grade the document on whether it contains information that would help answer the question.
            
            Respond in JSON format:
            {{
                "relevant": true/false,
                "reasoning": "Brief explanation of your decision",
                "score": 0.0 to 1.0 (how relevant)
            }}"""
        )
        
        self.parser = JsonOutputParser()
    
    def grade_document(
        self, 
        query: str, 
        document: Dict,
        threshold: float = None
    ) -> Dict:
        """Grade a single document"""
        if threshold is None:
            threshold = config.relevance_threshold
        
        response = self.llm.invoke(
            self.prompt.format(
                question=query,
                doc_title=document['title'],
                doc_content=document['content'][:500]  # Truncate for efficiency
            )
        )
        
        try:
            result = self.parser.parse(response.content)
            result['passed'] = result.get('score', 0) >= threshold
            return result
        except:
            return {
                "relevant": False,
                "reasoning": "Failed to parse grading response",
                "score": 0.0,
                "passed": False
            }
    
    def grade_documents(
        self, 
        query: str, 
        documents: List[Dict],
        threshold: float = None
    ) -> List[Tuple[Dict, Dict]]:
        """
        Grade multiple documents.
        
        Returns: List of (document, grading_result) tuples
        """
        graded = []
        for doc in documents:
            grade = self.grade_document(query, doc, threshold)
            graded.append((doc, grade))
        return graded


class WebSearchFallback:
    """
    Fallback web search when documents are irrelevant.
    (Placeholder - implement with your preferred search API)
    """
    
    def __init__(self):
        self.available = False
        try:
            # Try to initialize your web search here
            # Example: Tavily, SerpAPI, Bing, etc.
            # self.search_client = TavilySearchClient()
            self.available = True
        except:
            pass
    
    def search(self, query: str, max_results: int = 3) -> List[Dict]:
        """Perform web search as fallback"""
        if not self.available:
            return []
        
        # Implement your web search here
        # results = self.search_client.search(query, max_results=max_results)
        # return [{"title": r["title"], "content": r["content"], "source": "web"} for r in results]
        
        return []


class CorrectiveRAG:
    """
    Corrective RAG implementation.
    
    Flow:
    1. Retrieve initial documents
    2. Grade each document for relevance
    3. Keep only relevant ones
    4. (Optional) Web search if too few relevant docs
    5. Proceed with only good documents
    """
    
    def __init__(
        self, 
        base_retriever,
        grader: DocumentGrader = None,
        web_search: WebSearchFallback = None
    ):
        self.base_retriever = base_retriever
        self.grader = grader or DocumentGrader()
        self.web_search = web_search or WebSearchFallback()
        self.enabled = config.crag_enabled
    
    def retrieve(
        self, 
        query: str, 
        top_k: int = None,
        use_correction: bool = None
    ) -> Dict:
        """
        Retrieve with document grading and correction.
        
        Returns dict with:
        - 'documents': Final list of good documents
        - 'grading_details': How each doc was graded
        - 'web_results': Any web fallback results
        - 'stats': Summary statistics
        """
        if use_correction is None:
            use_correction = self.enabled
        
        # Initial retrieval (get more than needed since some will be filtered)
        initial_top_k = (top_k or 5) * 3
        initial_results = self.base_retriever.retrieve(query, top_k=initial_top_k)
        initial_docs = [doc for doc, _ in initial_results]
        
        if not use_correction:
            return {
                'documents': initial_docs[:top_k],
                'grading_details': None,
                'web_results': [],
                'stats': {'corrective_used': False}
            }
        
        # Grade documents
        graded_results = self.grader.grade_documents(query, initial_docs)
        
        # Separate passed and failed
        passed_docs = [(doc, grade) for doc, grade in graded_results if grade['passed']]
        failed_docs = [(doc, grade) for doc, grade in graded_results if not grade['passed']]
        
        # Web search fallback if too few good docs
        web_results = []
        if len(passed_docs) < 2 and config.crag_web_fallback:
            web_results = self.web_search.search(query)
        
        # Final documents
        final_docs = [doc for doc, _ in passed_docs[:top_k]]
        
        return {
            'documents': final_docs,
            'grading_details': {
                'passed': [(doc['title'], grade) for doc, grade in passed_docs],
                'failed': [(doc['title'], grade) for doc, grade in failed_docs]
            },
            'web_results': web_results,
            'stats': {
                'corrective_used': True,
                'initial_count': len(initial_docs),
                'passed_count': len(passed_docs),
                'failed_count': len(failed_docs),
                'web_fallback_used': len(web_results) > 0
            }
        }


# Quick test
if __name__ == "__main__":
    from core_03_hybrid_search import HybridRetriever
    
    with open("data/sample_docs.json") as f:
        docs = json.load(f)
    
    hybrid = HybridRetriever(docs)
    crag = CorrectiveRAG(hybrid)
    
    # Test with a question that might retrieve some irrelevant docs
    query = "How do neural networks learn?"
    
    print(f"\n🔍 Query: '{query}'")
    print("=" * 60)
    
    result = crag.retrieve(query, top_k=5, use_correction=True)
    
    print(f"\n📊 Stats:")
    print(f"  Initial documents: {result['stats']['initial_count']}")
    print(f"  Passed grading: {result['stats']['passed_count']}")
    print(f"  Failed grading: {result['stats']['failed_count']}")
    print(f"  Web fallback used: {result['stats']['web_fallback_used']}")
    
    if result['grading_details']:
        print(f"\n✅ Passed Documents:")
        for title, grade in result['grading_details']['passed']:
            print(f"  • {title} (score: {grade['score']:.2f})")
            print(f"    Reason: {grade['reasoning']}")
        
        print(f"\n❌ Failed Documents:")
        for title, grade in result['grading_details']['failed']:
            print(f"  • {title} (score: {grade['score']:.2f})")
    
    print(f"\n📄 Final Documents to Use:")
    for i, doc in enumerate(result['documents'], 1):
        print(f"  {i}. {doc['title']}")