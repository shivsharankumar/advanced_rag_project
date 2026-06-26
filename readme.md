🚀 Advanced RAG Masterclass
A hands-on, educational mini-project to master cutting-edge Retrieval-Augmented Generation (RAG) techniques. Built from scratch to help you understand how these algorithms actually work under the hood.

🧠 Concepts Covered
This project implements 5 advanced RAG techniques, topic by topic, before combining them into one ultimate pipeline:

Hybrid Search (Sparse + Dense + RRF): Marrying the semantic understanding of Dense Embeddings (Sentence-Transformers) with the exact keyword matching of Sparse Search (BM25), fused using Reciprocal Rank Fusion.
Cross-Encoder Reranking: Improving precision by passing query-document pairs through a slower, but highly accurate, Cross-Encoder model.
HYDE (Hypothetical Document Embeddings): Solving the query-document length mismatch by asking an LLM to generate a fake answer first, then using that for retrieval.
Corrective RAG (CRAG): Adding a quality-control layer that grades retrieved documents for relevance and discards the noise.
Self-RAG: Making the LLM self-reflective—deciding if retrieval is even needed, and verifying if its final answer is actually supported by the documents.
🛠️ Tech Stack
Language: Python 3.9+
LLM & Embeddings: Groq API, sentence-transformers
Vector Store: FAISS (CPU)
Sparse Retrieval: Rank-BM25
Reranking: Cross-Encoders (ms-marco-MiniLM)
UI/Formatting: Rich (for beautiful terminal outputs)
⚡ Quick Start
1. Clone the repository
git clone https://github.com/yourusername/advanced-rag-masterclass.gitcd advanced-rag-masterclass
2. Create a virtual environment & install dependencies

python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt

3. Set up your API Key
Open config.py and replace the placeholder with your Groq API key:
groq_api_key: str = "sk-your-actual-api-key-here"
python main.py
You will be prompted to choose between:

Single Demo: Watch the FULL pipeline process one question step-by-step.
Compare Modes: Run the same question through all 7 pipeline modes to see how results and latency change.
Interactive Mode: Chat with the system and switch modes on the fly.
Project Structure:
advanced_rag_project/
│
├── config.py                      # Central configuration (models, API keys, top-k values)
├── main.py                        # Entry point & interactive CLI demo
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
│
├── data/
│   └── sample_docs.json           # 15 sample ML/AI documents for the knowledge base
│
└── core/
    ├── 01_dense_retriever.py      # FAISS + Sentence-Transformers
    ├── 02_sparse_retriever.py     # BM25 Keyword matching
    ├── 03_hybrid_search.py        # Dense + Sparse combined with RRF
    ├── 04_reranker.py             # Cross-Encoder reranking
    ├── 05_hyde.py                 # Hypothetical Document Embeddings
    ├── 06_corrective_rag.py       # Document grading & quality control
    ├── 07_self_rag.py             # Self-reflective generation pipeline
    └── 08_advanced_rag.py         # The "FULL" mode combining everything

📊 Pipeline Modes Explained
| Mode | Techniques Used | Latency | Best For |
| :--- | :--- | :--- | :--- |
| `basic` | Dense Only | ~50ms | Baseline semantic search |
| `hybrid` | Dense + Sparse + RRF | ~80ms | Catching exact keywords + meaning |
| `hybrid_rerank` | Hybrid + Cross-Encoder | ~200ms | High-precision ranking |
| `hyde_hybrid` | HYDE + Hybrid | ~1.5s | Short, vague queries |
| `crag` | Hybrid + Doc Grading | ~2.0s | Noisy/untrusted document pools |
| `self_rag` | Hybrid + Self-Reflection | ~4.0s | High-stakes Q&A (prevents hallucinations) |
| `full` | **ALL techniques combined** | ~5.0s | Maximum accuracy |

How to Use This to Learn
Start at 01_dense_retriever.py: Run it individually (python core/01_dense_retriever.py) to understand basic vector search.
Progress sequentially: Move to 02, then 03. Notice how adding BM25 fixes the "exact keyword" blind spot of dense search.
Test edge cases: Try querying for exact acronyms (e.g., "GPT-4") to see why Sparse search is needed.
Toggle techniques: In main.py interactive mode, use the mode command to switch between hybrid and full to see how HYDE and CRAG change the retrieved documents.