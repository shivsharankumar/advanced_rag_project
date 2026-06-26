# main.py
"""
Advanced RAG Demo - Compare all modes side by side
"""

import json
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

from core.core_08_advanced_rag import AdvancedRAG, PipelineMode

console = Console()


def load_documents():
    """Load sample documents"""
    with open("/home/motherson/Documents/mini_projects/advanced_rag_project/data/sample_docs.json") as f:
        return json.load(f)


def compare_modes(question: str, docs: list):
    """Compare all pipeline modes on the same question"""
    
    modes = [
        (PipelineMode.BASIC, "🟦 Basic (Dense)"),
        (PipelineMode.HYBRID, "🟪 Hybrid (Dense+Sparse+RRF)"),
        (PipelineMode.HYBRID_RERANK, "🟧 Hybrid+Rerank"),
        (PipelineMode.HYDE_HYBRID, "🟨 HYDE+Hybrid"),
        (PipelineMode.CRAG, "🟥 Corrective RAG"),
        (PipelineMode.SELF_RAG, "🟩 Self-RAG"),
        (PipelineMode.FULL, "🌟 FULL (All techniques)"),
    ]
    
    console.print(Panel(f"[bold]{question}[/bold]", title="🎯 Test Question", border_style="cyan"))
    
    results = []
    
    for mode, label in modes:
        console.print(f"\n[bold]{label}[/bold]", style="blue")
        
        rag = AdvancedRAG(docs, mode=mode)
        result = rag.query(question, verbose=False)
        results.append((label, result))
    
    # Summary table
    table = Table(title="📊 Comparison Summary")
    table.add_column("Mode", style="cyan")
    table.add_column("Docs Used", justify="center")
    table.add_column("Confidence", justify="center")
    table.add_column("Time (s)", justify="center")
    table.add_column("Answer Preview", style="dim")
    
    for label, result in results:
        time_str = f"{result.timing.get('total', 0):.2f}"
        answer_preview = result.answer[:60] + "..." if len(result.answer) > 60 else result.answer
        table.add_row(
            label,
            str(len(result.documents_used)),
            result.confidence,
            time_str,
            answer_preview.replace("\n", " ")
        )
    
    console.print("\n")
    console.print(table)
    
    return results


def interactive_demo(docs: list):
    """Interactive demo mode"""
    console.print(Panel(
        "[bold]Advanced RAG Interactive Demo[/bold]\n\n"
        "Commands:\n"
        "  • Type a question to query\n"
        "  • 'compare' - Compare all modes on a question\n"
        "  • 'mode <name>' - Change mode (basic/hybrid/hybrid_rerank/hyde_hybrid/crag/self_rag/full)\n"
        "  • 'quit' - Exit",
        title="🤖 Advanced RAG Assistant",
        border_style="green"
    ))
    
    current_mode = PipelineMode.FULL
    rag = AdvancedRAG(docs, mode=current_mode)
    
    while True:
        console.print(f"\n[bold cyan]Mode: {current_mode.value}[/bold cyan]")
        user_input = console.input("[bold green]You:[/bold green] ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() == 'quit':
            console.print("[yellow]Goodbye! 👋[/yellow]")
            break
        
        elif user_input.lower() == 'compare':
            question = console.input("[bold]Enter question to compare: [/bold]").strip()
            if question:
                compare_modes(question, docs)
        
        elif user_input.lower().startswith('mode '):
            mode_name = user_input[5:].strip().lower()
            try:
                current_mode = PipelineMode(mode_name)
                rag = AdvancedRAG(docs, mode=current_mode)
                console.print(f"[green]Switched to {current_mode.value} mode[/green]")
            except ValueError:
                console.print(f"[red]Unknown mode. Options: {', '.join(m.value for m in PipelineMode)}[/red]")
        
        else:
            result = rag.query(user_input, verbose=True)


def single_demo(docs: list):
    """Single question demo with full mode"""
    rag = AdvancedRAG(docs, mode=PipelineMode.FULL)
    
    questions = [
        "How does the attention mechanism in transformers work?",
        "What is the difference between supervised and unsupervised learning?",
        "Explain retrieval augmented generation",
        "What embedding models should I use for RAG?",
    ]
    
    for question in questions:
        console.print("\n" + "="*70)
        result = rag.query(question, verbose=True)
        console.print("-"*70)


if __name__ == "__main__":
    docs = load_documents()
    
    # Choose demo mode
    print("\nChoose demo mode:")
    print("1. Single question demo (FULL mode)")
    print("2. Compare all modes")
    print("3. Interactive mode")
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == "1":
        single_demo(docs)
    elif choice == "2":
        question = input("Enter question: ").strip()
        compare_modes(question, docs)
    elif choice == "3":
        interactive_demo(docs)
    else:
        print("Running single demo by default...")
        single_demo(docs)