#!/usr/bin/env python3
"""
Hellobooks CLI - AI-powered Accounting Q&A Assistant
Usage:
    python main.py --build          # Build the vector store from knowledge base
    python main.py --query "..."    # Ask a question
    python main.py                  # Interactive mode
"""

import argparse
import sys
import os
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent))
from src.rag_engine import load_documents, build_vector_store, ask

KNOWLEDGE_BASE_DIR = "knowledge_base"
VECTOR_STORE_DIR = "vector_store"

BANNER = """
╔══════════════════════════════════════════════════════╗
║   📚 Hellobooks – AI Accounting Assistant            ║
║   Powered by RAG (Retrieval-Augmented Generation)    ║
╚══════════════════════════════════════════════════════╝
"""

SAMPLE_QUESTIONS = [
    "What is the difference between accounts payable and accounts receivable?",
    "How do I calculate gross profit margin?",
    "What are the three sections of a cash flow statement?",
    "What is double-entry bookkeeping?",
    "What should I include on an invoice?",
    "What is the accounting equation?",
    "How is VAT calculated?",
    "What is free cash flow?",
]


def build_store():
    """Build and save the FAISS vector store from knowledge base documents."""
    print(f"\n🔨 Building vector store from '{KNOWLEDGE_BASE_DIR}/'...\n")
    if not os.path.exists(KNOWLEDGE_BASE_DIR):
        print(f"❌ Knowledge base directory '{KNOWLEDGE_BASE_DIR}' not found.")
        print("   Make sure you are running from the project root directory.")
        sys.exit(1)

    documents = load_documents(KNOWLEDGE_BASE_DIR)
    build_vector_store(documents, store_path=VECTOR_STORE_DIR)
    print("\n✅ Vector store ready! You can now ask questions.\n")


def query_mode(question: str):
    """Single-query mode."""
    print(f"\n🔍 Question: {question}\n")
    print("🤔 Thinking...\n")

    try:
        answer, sources = ask(question, store_path=VECTOR_STORE_DIR)
        print("💡 Answer:\n")
        print(answer)
        print("\n📎 Sources used:")
        for doc in sources:
            print(f"   • {doc['topic']} ({doc['source']}) — relevance: {doc['score']:.2f}")
        print()
    except FileNotFoundError:
        print("❌ Vector store not found. Run with --build first:\n   python main.py --build")
    except ValueError as e:
        print(f"❌ Configuration error: {e}")
    except Exception as e:
        print(f"❌ Error: {e}")


def interactive_mode():
    """Interactive REPL mode."""
    print(BANNER)
    print("Type your accounting question, or:\n")
    print("  'examples'  → see sample questions")
    print("  'quit'      → exit")
    print("  'build'     → rebuild vector store\n")

    while True:
        try:
            user_input = input("📝 Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            print("\n👋 Goodbye!")
            break
        elif user_input.lower() == "examples":
            print("\n📋 Sample questions:")
            for i, q in enumerate(SAMPLE_QUESTIONS, 1):
                print(f"  {i}. {q}")
            print()
        elif user_input.lower() == "build":
            build_store()
        else:
            query_mode(user_input)


def main():
    parser = argparse.ArgumentParser(
        description="Hellobooks – AI Accounting Q&A Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --build
  python main.py --query "What is a balance sheet?"
  python main.py
        """
    )
    parser.add_argument("--build", action="store_true", help="Build the vector store")
    parser.add_argument("--query", "-q", type=str, help="Ask a single question")

    args = parser.parse_args()

    if args.build:
        build_store()
    elif args.query:
        query_mode(args.query)
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
