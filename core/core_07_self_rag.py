# core/07_self_rag.py
"""
Self-RAG: Self-reflective generation with retrieval decisions
The LLM learns to know what it doesn't know
"""

import json
from typing import List, Dict, Optional, Tuple
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from config import config


class SelfRAG:
    """
    Self-RAG implementation with self-reflection at each step.
    
    Key self-reflection steps:
    1. Should I retrieve? (some questions don't need it)
    2. Is the retrieval relevant?
    3. Is my answer supported by the context?
    4. Should I say "I don't know"?
    """
    
    def __init__(
        self, 
        retriever,
        llm=None,
        grader_llm=None
    ):
        self.retriever = retriever
        self.llm = llm or ChatGroq(model=config.llm_model, temperature=0)
        self.grader_llm = grader_llm or ChatGroq(model=config.llm_model, temperature=0)
        self.enabled = config.self_rag_enabled
        
        self._setup_prompts()
    
    def _setup_prompts(self):
        """Setup all the self-reflection prompts"""
        
        # Step 1: Should retrieve?
        self.retrieve_decision_prompt = PromptTemplate.from_template(
            """Decide if this question requires retrieving external information to answer accurately.

            Question: {question}
            
            Consider:
            - Is this common knowledge that you already know?
            - Does this require specific, up-to-date, or domain-specific information?
            - Would retrieval help provide a better answer?
            
            Respond in JSON:
            {{
                "should_retrieve": true/false,
                "reasoning": "Brief explanation"
            }}"""
        )
        
        # Step 2: Grade retrieval relevance
        self.retrieval_grade_prompt = PromptTemplate.from_template(
            """Grade if the retrieved documents contain relevant information for the question.

            Question: {question}
            
            Retrieved Documents:
            {documents}
            
            Respond in JSON:
            {{
                "has_relevant_info": true/false,
                "relevant_doc_indices": [list of indices that are relevant],
                "reasoning": "Explanation"
            }}"""
        )
        
        # Step 3: Generate with reflection
        self.generation_prompt = PromptTemplate.from_template(
            """Answer the question based on the provided context. Be precise and only use information from the context.

            Question: {question}
            
            Context:
            {context}
            
            Instructions:
            - Answer ONLY based on the provided context
            - If the context doesn't contain enough information, say "I don't have enough information to fully answer this question"
            - Be specific and cite relevant parts of the context
            - If you're unsure about something, acknowledge it
            
            Answer:"""
        )
        
        # Step 4: Verify answer is supported
        self.verification_prompt = PromptTemplate.from_template(
            """Verify if the answer is fully supported by the context.

            Question: {question}
            
            Context:
            {context}
            
            Answer to verify: {answer}
            
            Check:
            1. Is every claim in the answer supported by the context?
            2. Did the answer avoid adding information not in the context?
            3. Is the answer complete given the context?
            
            Respond in JSON:
            {{
                "is_supported": true/false,
                "unsupported_claims": ["list any unsupported claims"],
                "missing_info": ["any important info from context that was missed"],
                "reasoning": "Explanation"
            }}"""
        )
        
        # Step 5: Final decision
        self.final_decision_prompt = PromptTemplate.from_template(
            """Make a final decision about the answer.

            Original Question: {question}
            
            Draft Answer: {answer}
            
            Verification Results:
            - Is supported: {is_supported}
            - Unsupported claims: {unsupported_claims}
            - Missing info: {missing_info}
            
            Respond in JSON:
            {{
                "final_answer": "The final answer to give to the user, revised if needed",
                "confidence": "high/medium/low",
                "should_decline": true/false,
                "decline_reason": "If declining, explain why"
            }}"""
        )
        
        self.parser = JsonOutputParser()
    
    def _should_retrieve(self, question: str) -> Dict:
        """Decide if retrieval is needed"""
        response = self.grader_llm.invoke(
            self.retrieve_decision_prompt.format(question=question)
        )
        try:
            return self.parser.parse(response.content)
        except:
            return {"should_retrieve": True, "reasoning": "Default to retrieving"}
    
    def _grade_retrieval(self, question: str, documents: List[Dict]) -> Dict:
        """Grade the retrieved documents"""
        docs_text = "\n\n".join([
            f"Document {i+1}:\nTitle: {doc['title']}\nContent: {doc['content'][:300]}"
            for i, doc in enumerate(documents)
        ])
        
        response = self.grader_llm.invoke(
            self.retrieval_grade_prompt.format(
                question=question,
                documents=docs_text
            )
        )
        try:
            return self.parser.parse(response.content)
        except:
            return {
                "has_relevant_info": True,
                "relevant_doc_indices": list(range(len(documents))),
                "reasoning": "Default to using all documents"
            }
    
    def _generate_answer(self, question: str, context: str) -> str:
        """Generate answer from context"""
        response = self.llm.invoke(
            self.generation_prompt.format(
                question=question,
                context=context
            )
        )
        return response.content
    
    def _verify_answer(self, question: str, context: str, answer: str) -> Dict:
        """Verify answer is supported by context"""
        response = self.grader_llm.invoke(
            self.verification_prompt.format(
                question=question,
                context=context,
                answer=answer
            )
        )
        try:
            return self.parser.parse(response.content)
        except:
            return {
                "is_supported": True,
                "unsupported_claims": [],
                "missing_info": [],
                "reasoning": "Default to accepting answer"
            }
    
    def _make_final_decision(self, question: str, answer: str, verification: Dict) -> Dict:
        """Make final decision about the answer"""
        response = self.llm.invoke(
            self.final_decision_prompt.format(
                question=question,
                answer=answer,
                is_supported=verification.get("is_supported", True),
                unsupported_claims=verification.get("unsupported_claims", []),
                missing_info=verification.get("missing_info", [])
            )
        )
        try:
            return self.parser.parse(response.content)
        except:
            return {
                "final_answer": answer,
                "confidence": "medium",
                "should_decline": False,
                "decline_reason": ""
            }
    
    def query(
        self, 
        question: str, 
        top_k: int = None,
        use_self_rag: bool = None
    ) -> Dict:
        """
        Full Self-RAG pipeline with all reflection steps.
        
        Returns:
            Dict with 'answer', 'confidence', 'steps' (for debugging)
        """
        if use_self_rag is None:
            use_self_rag = self.enabled
        
        steps = []  # Track all steps for debugging
        
        if not use_self_rag:
            # Simple RAG without self-reflection
            results = self.retriever.retrieve(question, top_k=top_k or 5)
            docs = [doc for doc, _ in results]
            context = "\n\n".join([f"- {doc['content']}" for doc in docs])
            answer = self._generate_answer(question, context)
            
            return {
                'answer': answer,
                'confidence': 'N/A (Self-RAG disabled)',
                'steps': [('simple_rag', 'Used simple RAG without self-reflection')]
            }
        
        # Step 1: Should we retrieve?
        retrieve_decision = self._should_retrieve(question)
        steps.append(('retrieve_decision', retrieve_decision))
        
        if not retrieve_decision['should_retrieve']:
            # Answer from LLM's own knowledge
            answer = self.llm.invoke(f"Answer this question: {question}").content
            return {
                'answer': answer,
                'confidence': 'high (internal knowledge)',
                'steps': steps,
                'retrieval_used': False
            }
        
        # Step 2: Retrieve documents
        results = self.retriever.retrieve(question, top_k=(top_k or 5) * 2)
        docs = [doc for doc, _ in results]
        steps.append(('retrieved_count', len(docs)))
        
        # Step 3: Grade retrieval
        retrieval_grade = self._grade_retrieval(question, docs)
        steps.append(('retrieval_grade', retrieval_grade))
        
        if not retrieval_grade['has_relevant_info']:
            return {
                'answer': "I don't have relevant information to answer this question accurately.",
                'confidence': 'low',
                'steps': steps,
                'retrieval_used': True,
                'declined': True
            }
        
        # Filter to relevant docs only
        relevant_indices = retrieval_grade.get('relevant_doc_indices', list(range(len(docs))))
        relevant_docs = [docs[i] for i in relevant_indices if i < len(docs)]
        
        # Step 4: Generate answer
        context = "\n\n".join([f"- {doc['content']}" for doc in relevant_docs])
        draft_answer = self._generate_answer(question, context)
        steps.append(('draft_answer', draft_answer[:200] + "..."))
        
        # Step 5: Verify answer
        verification = self._verify_answer(question, context, draft_answer)
        steps.append(('verification', verification))
        
        # Step 6: Final decision
        final = self._make_final_decision(question, draft_answer, verification)
        steps.append(('final_decision', final))
        
        return {
            'answer': final.get('final_answer', draft_answer),
            'confidence': final.get('confidence', 'medium'),
            'declined': final.get('should_decline', False),
            'decline_reason': final.get('decline_reason', ''),
            'steps': steps,
            'retrieval_used': True,
            'documents_used': [doc['title'] for doc in relevant_docs]
        }


# Quick test
if __name__ == "__main__":
    from core_03_hybrid_search import HybridRetriever
    
    with open("data/sample_docs.json") as f:
        docs = json.load(f)
    
    hybrid = HybridRetriever(docs)
    self_rag = SelfRAG(hybrid)
    
    # Test 1: Question that should use retrieval
    query1 = "What is the transformer architecture?"
    
    print(f"\n{'='*60}")
    print(f"🔍 Query: '{query1}'")
    print('='*60)
    
    result1 = self_rag.query(query1, use_self_rag=True)
    
    print(f"\n📄 Answer: {result1['answer'][:500]}...")
    print(f"\n🎯 Confidence: {result1['confidence']}")
    print(f"📚 Documents used: {result1.get('documents_used', [])}")
    
    print(f"\n🔬 Self-Reflection Steps:")
    for step_name, step_data in result1['steps']:
        print(f"  • {step_name}: {str(step_data)[:100]}...")
    
    # Test 2: Question that might need to decline
    query2 = "What is the exact revenue of OpenAI in 2024?"
    
    print(f"\n{'='*60}")
    print(f"🔍 Query: '{query2}'")
    print('='*60)
    
    result2 = self_rag.query(query2, use_self_rag=True)
    
    print(f"\n📄 Answer: {result2['answer']}")
    print(f"\n🎯 Confidence: {result2['confidence']}")
    print(f"🚫 Declined: {result2.get('declined', False)}")