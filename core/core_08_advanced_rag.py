# core/08_advanced_rag.py
"""
Advanced RAG: Putting It All Together
The complete system with all techniques
"""
import json
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

from config import config
from core.core_01_dense_retriever import DenseRetriever
from core.core_02_sparse_retriever import SparseRetriever
from core.core_03_hybrid_search import HybridRetriever
from core.core_04_reranker import CrossEncoderReranker
from core.core_05_hyde import HYDEGenerator, HYDERetriever
from core.core_06_corrective_rag import CorrectiveRAG, DocumentGrader
from core.core_07_self_rag import SelfRAG

console = Console()


class PipelineMode(Enum):
    """Different pipeline configurations"""
    BASIC = "basic"                    # Simple dense retrieval
    HYBRID = "hybrid"                  # Dense + Sparse with RRF
    HYBRID_RERANK = "hybrid_rerank"   # Hybrid + Cross-encoder reranking
    HYDE_HYBRID = "hyde_hybrid"       # HYDE + Hybrid
    CRAG = "crag"                      # Corrective RAG
    SELF_RAG = "self_rag"             # Self-reflective RAG
    FULL = "full"                      # Everything combined!


@dataclass
class AdvancedRAGResult:
    """Container for RAG results with full metadata"""
    question: str
    answer: str
    confidence: str
    mode: str
    documents_used: List[str]
    timing: Dict[str, float] = field(default_factory=dict)
    steps: List[Dict] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)


class AdvancedRAG:
    """
    Advanced RAG System - Complete Implementation
    
    This system combines:
    1. Hybrid Search (Dense + Sparse with RRF)
    2. Cross-Encoder Reranking
    3. HYDE (Hypothetical Document Embeddings)
    4. Corrective RAG (Document Grading)
    5. Self-RAG (Self-Reflection)
    
    You can use any combination via PipelineMode.
    """
    
    def __init__(self, documents: List[Dict], mode: PipelineMode = PipelineMode.FULL):
        self.documents = documents
        self.mode = mode
        
        console.print(f"\n[bold blue]🚀 Initializing Advanced RAG System[/bold blue]")
        console.print(f"[dim]Mode: {mode.value}[/dim]\n")
        
        # Initialize components based on mode
        self._initialize_components()
        
        console.print("[bold green]✅ System Ready![/bold green]\n")
    
    def _initialize_components(self):
        """Initialize only the components needed for the selected mode"""
        
        # Always need dense retriever
        self.dense_retriever = DenseRetriever(self.documents)
        
        # Sparse for hybrid modes
        if self.mode in [PipelineMode.HYBRID, PipelineMode.HYBRID_RERANK, 
                         PipelineMode.HYDE_HYBRID, PipelineMode.CRAG, PipelineMode.FULL]:
            self.sparse_retriever = SparseRetriever(self.documents)
            self.hybrid_retriever = HybridRetriever.__new__(HybridRetriever)
            self.hybrid_retriever.documents = self.documents
            self.hybrid_retriever.dense_retriever = self.dense_retriever
            self.hybrid_retriever.sparse_retriever = self.sparse_retriever
        
        # Reranker for rerank modes
        if self.mode in [PipelineMode.HYBRID_RERANK, PipelineMode.FULL]:
            self.reranker = CrossEncoderReranker()
        
        # HYDE for hyde modes
        if self.mode in [PipelineMode.HYDE_HYBRID, PipelineMode.FULL]:
            self.hyde_generator = HYDEGenerator()
        
        # CRAG components
        if self.mode in [PipelineMode.CRAG, PipelineMode.FULL]:
            self.document_grader = DocumentGrader()
            self.crag = CorrectiveRAG.__new__(CorrectiveRAG)
            self.crag.base_retriever = self.hybrid_retriever
            self.crag.grader = self.document_grader
            self.crag.web_search = None
        
        # Self-RAG for self-rag mode
        if self.mode in [PipelineMode.SELF_RAG, PipelineMode.FULL]:
            # Use hybrid as base for self-rag
            if self.mode == PipelineMode.SELF_RAG:
                self.sparse_retriever = SparseRetriever(self.documents)
                self.hybrid_retriever = HybridRetriever.__new__(HybridRetriever)
                self.hybrid_retriever.documents = self.documents
                self.hybrid_retriever.dense_retriever = self.dense_retriever
                self.hybrid_retriever.sparse_retriever = self.sparse_retriever
            self.self_rag = SelfRAG(self.hybrid_retriever)
    
    def _get_base_retriever(self) -> object:
        """Get the appropriate base retriever based on mode"""
        if self.mode == PipelineMode.BASIC:
            return self.dense_retriever
        return self.hybrid_retriever
    
    def query(
        self, 
        question: str, 
        top_k: int = None,
        verbose: bool = True
    ) -> AdvancedRAGResult:
        """
        Query the Advanced RAG system.
        
        Args:
            question: User's question
            top_k: Number of documents to retrieve
            verbose: Show detailed output
        
        Returns:
            AdvancedRAGResult with answer and metadata
        """
        import time
        
        if top_k is None:
            top_k = 5
        
        timing = {}
        steps = []
        result_docs = []
        hypothetical_doc = None
        
        if verbose:
            console.print(Panel(f"[bold]{question}[/bold]", title="❓ Question", border_style="blue"))
        
        # =========================================
        # MODE: BASIC (Dense only)
        # =========================================
        if self.mode == PipelineMode.BASIC:
            start = time.time()
            results = self.dense_retriever.retrieve(question, top_k=top_k)
            timing['retrieval'] = time.time() - start
            result_docs = [doc for doc, _ in results]
            steps.append({"step": "dense_retrieval", "doc_count": len(result_docs)})
        
        # =========================================
        # MODE: HYBRID (Dense + Sparse + RRF)
        # =========================================
        elif self.mode == PipelineMode.HYBRID:
            start = time.time()
            results = self.hybrid_retriever.retrieve(question, top_k=top_k)
            timing['retrieval'] = time.time() - start
            result_docs = [doc for doc, _ in results]
            steps.append({"step": "hybrid_retrieval", "doc_count": len(result_docs)})
            
            if verbose:
                self._show_hybrid_details(question, results)
        
        # =========================================
        # MODE: HYBRID_RERANK (Hybrid + Cross-encoder)
        # =========================================
        elif self.mode == PipelineMode.HYBRID_RERANK:
            # Step 1: Hybrid retrieval
            start = time.time()
            hybrid_results = self.hybrid_retriever.retrieve(question, top_k=top_k * 3)
            timing['hybrid'] = time.time() - start
            
            if verbose:
                console.print("[dim]Step 1: Hybrid Retrieval[/dim]")
                for i, (doc, score) in enumerate(hybrid_results[:5], 1):
                    console.print(f"  {i}. {doc['title']} (RRF: {score:.6f})")
            
            # Step 2: Rerank
            start = time.time()
            reranked = self.reranker.rerank(
                question, 
                [doc for doc, _ in hybrid_results],
                top_k=top_k
            )
            timing['rerank'] = time.time() - start
            timing['total'] = timing['hybrid'] + timing['rerank']
            
            result_docs = [doc for doc, _ in reranked]
            steps.append({"step": "hybrid_retrieval", "doc_count": len(hybrid_results)})
            steps.append({"step": "reranking", "doc_count": len(reranked)})
            
            if verbose:
                console.print("\n[dim]Step 2: Cross-Encoder Reranking[/dim]")
                for i, (doc, score) in enumerate(reranked, 1):
                    console.print(f"  {i}. {doc['title']} (Relevance: {score:.4f})")
        
        # =========================================
        # MODE: HYDE_HYBRID (HYDE + Hybrid)
        # =========================================
        elif self.mode == PipelineMode.HYDE_HYBRID:
            # Step 1: Generate hypothetical document
            start = time.time()
            hypothetical_doc = self.hyde_generator.generate_hypothetical_doc(question)
            timing['hyde_generation'] = time.time() - start
            
            if verbose:
                console.print("[dim]Step 1: HYDE - Generated Hypothetical Document[/dim]")
                console.print(Panel(hypothetical_doc[:400] + "...", border_style="yellow"))
            
            # Step 2: Retrieve using hypothetical doc
            start = time.time()
            results = self.hybrid_retriever.retrieve(hypothetical_doc, top_k=top_k)
            timing['hybrid'] = time.time() - start
            timing['total'] = timing['hyde_generation'] + timing['hybrid']
            
            result_docs = [doc for doc, _ in results]
            steps.append({"step": "hyde_generation", "hypothetical_length": len(hypothetical_doc)})
            steps.append({"step": "hybrid_retrieval", "doc_count": len(result_docs)})
            
            if verbose:
                console.print("\n[dim]Step 2: Hybrid Retrieval with HYDE[/dim]")
                for i, (doc, score) in enumerate(results, 1):
                    console.print(f"  {i}. {doc['title']} (score: {score:.6f})")
        
        # =========================================
        # MODE: CRAG (Corrective RAG)
        # =========================================
        elif self.mode == PipelineMode.CRAG:
            start = time.time()
            crag_result = self.crag.retrieve(question, top_k=top_k, use_correction=True)
            timing['crag'] = time.time() - start
            
            result_docs = crag_result['documents']
            steps.append({"step": "crag", **crag_result['stats']})
            
            if verbose:
                self._show_crag_details(crag_result)
        
        # =========================================
        # MODE: SELF_RAG
        # =========================================
        elif self.mode == PipelineMode.SELF_RAG:
            start = time.time()
            self_rag_result = self.self_rag.query(question, top_k=top_k, use_self_rag=True)
            timing['self_rag'] = time.time() - start
            
            # Return early with self-rag's own answer
            return AdvancedRAGResult(
                question=question,
                answer=self_rag_result['answer'],
                confidence=self_rag_result.get('confidence', 'medium'),
                mode=self.mode.value,
                documents_used=self_rag_result.get('documents_used', []),
                timing=timing,
                steps=[{"step": "self_rag", **s} for s in self_rag_result.get('steps', [])],
                metadata={
                    'declined': self_rag_result.get('declined', False),
                    'retrieval_used': self_rag_result.get('retrieval_used', True)
                }
            )
        
        # =========================================
        # MODE: FULL (Everything combined!)
        # =========================================
        elif self.mode == PipelineMode.FULL:
            # Step 1: HYDE
            start = time.time()
            hypothetical_doc = self.hyde_generator.generate_hypothetical_doc(question)
            timing['hyde'] = time.time() - start
            
            if verbose:
                console.print("[dim]Step 1: HYDE - Generated Hypothetical Document[/dim]")
                console.print(Panel(hypothetical_doc[:300] + "...", border_style="yellow"))
            
            # Step 2: Hybrid Retrieval (using HYDE)
            start = time.time()
            hybrid_results = self.hybrid_retriever.retrieve(hypothetical_doc, top_k=top_k * 3)
            timing['hybrid'] = time.time() - start
            
            if verbose:
                console.print("\n[dim]Step 2: Hybrid Retrieval (with HYDE)[/dim]")
                for i, (doc, score) in enumerate(hybrid_results[:5], 1):
                    console.print(f"  {i}. {doc['title']} (RRF: {score:.6f})")
            
            # Step 3: Rerank
            start = time.time()
            reranked = self.reranker.rerank(
                question,  # Use original question for reranking!
                [doc for doc, _ in hybrid_results],
                top_k=top_k * 2
            )
            timing['rerank'] = time.time() - start
            
            if verbose:
                console.print("\n[dim]Step 3: Cross-Encoder Reranking[/dim]")
                for i, (doc, score) in enumerate(reranked[:5], 1):
                    console.print(f"  {i}. {doc['title']} (Relevance: {score:.4f})")
            
            # Step 4: CRAG - Grade documents
            start = time.time()
            docs_to_grade = [doc for doc, _ in reranked]
            graded = self.document_grader.grade_documents(question, docs_to_grade)
            passed_docs = [doc for doc, grade in graded if grade['passed']]
            failed_docs = [(doc, grade) for doc, grade in graded if not grade['passed']]
            timing['crag'] = time.time() - start
            
            if verbose:
                console.print(f"\n[dim]Step 4: CRAG Grading[/dim]")
                console.print(f"  ✅ Passed: {len(passed_docs)} docs")
                console.print(f"  ❌ Failed: {len(failed_docs)} docs")
                for doc, grade in failed_docs:
                    console.print(f"     - {doc['title']}: {grade['reasoning'][:50]}...")
            
            result_docs = passed_docs[:top_k]
            steps.extend([
                {"step": "hyde", "length": len(hypothetical_doc)},
                {"step": "hybrid", "count": len(hybrid_results)},
                {"step": "rerank", "count": len(reranked)},
                {"step": "crag", "passed": len(passed_docs), "failed": len(failed_docs)}
            ])
            
            timing['total'] = sum(timing.values())
        
        # =========================================
        # Generate Answer (for all modes except SELF_RAG)
        # =========================================
        start = time.time()
        from langchain_groq import ChatGroq
        from langchain_core.prompts import PromptTemplate
        
        llm = ChatGroq(model=config.llm_model, temperature=0)
        
        context = "\n\n".join([
            f"Document: {doc['title']}\n{doc['content']}"
            for doc in result_docs
        ])
        
        prompt = PromptTemplate.from_template(
            """Answer the question based on the provided documents. 
            If the documents don't contain relevant information, say so.
            
            Documents:
            {context}
            
            Question: {question}
            
            Answer:"""
        )
        
        answer = llm.invoke(prompt.format(context=context, question=question)).content
        timing['generation'] = time.time() - start
        timing['total'] = timing.get('total', 0) + timing['generation']
        
        if verbose:
            console.print(f"\n[bold green]📄 Answer:[/bold green]")
            console.print(Panel(answer, border_style="green"))
            console.print(f"\n[dim]⏱️ Timing: {timing}[/dim]")
        
        return AdvancedRAGResult(
            question=question,
            answer=answer,
            confidence="high" if result_docs else "low",
            mode=self.mode.value,
            documents_used=[doc['title'] for doc in result_docs],
            timing=timing,
            steps=steps,
            metadata={
                'hypothetical_doc': hypothetical_doc[:200] if hypothetical_doc else None,
                'doc_count': len(result_docs)
            }
        )
    
    def _show_hybrid_details(self, question: str, results: List[Tuple]):
        """Show detailed hybrid search results"""
        console.print("\n[dim]Hybrid Search Results:[/dim]")
        for i, (doc, score) in enumerate(results, 1):
            console.print(f"  {i}. {doc['title']} (RRF: {score:.6f})")
    
    def _show_crag_details(self, crag_result: Dict):
        """Show detailed CRAG results"""
        stats = crag_result['stats']
        console.print(f"\n[dim]CRAG Statistics:[/dim]")
        console.print(f"  Initial: {stats['initial_count']} docs")
        console.print(f"  Passed: {stats['passed_count']} docs")
        console.print(f"  Failed: {stats['failed_count']} docs")
        
        if crag_result['grading_details']:
            console.print(f"\n  [green]✅ Passed:[/green]")
            for title, grade in crag_result['grading_details']['passed']:
                console.print(f"     • {title} ({grade['score']:.2f})")
            
            console.print(f"\n  [red]❌ Failed:[/red]")
            for title, grade in crag_result['grading_details']['failed']:
                console.print(f"     • {title}: {grade['reasoning'][:60]}...")


# Quick test
if __name__ == "__main__":
    with open("data/sample_docs.json") as f:
        docs = json.load(f)
    
    # Test with FULL mode
    rag = AdvancedRAG(docs, mode=PipelineMode.FULL)
    
    query = "How does the attention mechanism in transformers work?"
    result = rag.query(query, verbose=True)
    
    print("\n" + "="*60)
    print("RESULT SUMMARY")
    print("="*60)
    print(f"Mode: {result.mode}")
    print(f"Confidence: {result.confidence}")
    print(f"Documents used: {result.documents_used}")
    print(f"Total time: {result.timing.get('total', 0):.2f}s")