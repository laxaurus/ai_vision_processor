
import os, stat
base_path = f"/home/yaye/appdev/ai_vision_processor"


# Update the CLI to support Ollama
updated_cli_content = '''"""
Command Line Interface
======================
CLI tool for batch processing and management.
"""

import os
import sys
import asyncio
import argparse
import json
from pathlib import Path
from typing import List

# Add src to path if running directly
project_root = Path(__file__).parent.parent.resolve()
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

from ai_vision_processor.core.engine import DocumentProcessingEngine
from ai_vision_processor.core.providers import (
    OllamaProvider,
    QwenVLProvider, 
    OpenAIGPT4VProvider, 
    MockVisionProvider,
    create_provider
)
from ai_vision_processor.storage.metadata_store import SQLiteMetadataStore
from ai_vision_processor.storage.file_store import FileStorage
from ai_vision_processor.utils.config import AppConfig


def create_engine_from_config(config: AppConfig) -> DocumentProcessingEngine:
    """Create processing engine from configuration"""
    
    # Use factory function which handles all provider types including Ollama
    try:
        provider = create_provider(config.ai.provider)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        if config.ai.provider == "ollama":
            print("\nMake sure Ollama is installed and running:", file=sys.stderr)
            print("  1. Install: https://ollama.ai", file=sys.stderr)
            print("  2. Pull model: ollama pull llava", file=sys.stderr)
            print("  3. Start: ollama serve", file=sys.stderr)
        sys.exit(1)
    
    # Storage
    store = SQLiteMetadataStore(config.storage.db_path)
    file_storage = FileStorage(config.storage.storage_path)
    
    return DocumentProcessingEngine(
        vision_provider=provider,
        metadata_store=store,
        file_storage=file_storage,
        max_concurrent=config.ai.max_concurrent
    )


async def process_files(
    engine: DocumentProcessingEngine,
    file_paths: List[Path],
    output_json: bool = False
):
    """Process files from command line"""
    
    # Read files
    files = []
    for path in file_paths:
        if not path.exists():
            print(f"Error: File not found: {path}", file=sys.stderr)
            continue
        files.append((path.read_bytes(), path.name))
    
    if not files:
        print("No valid files to process", file=sys.stderr)
        return
    
    print(f"Processing {len(files)} files...")
    
    # Process with progress
    processed = 0
    failed = 0
    
    def on_progress(result):
        nonlocal processed, failed
        if result.status.value == "completed":
            processed += 1
            if output_json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print(f"✓ {result.filename}: {result.structured_metadata.document_type.value}")
                print(f"  Vendor: {result.structured_metadata.vendor_name or 'N/A'}")
                print(f"  Amounts: {result.structured_metadata.amounts}")
                print(f"  Storage: {result.storage_path}")
        else:
            failed += 1
            print(f"✗ {result.filename}: FAILED - {result.error_message}")
    
    results = await engine.batch_process(files, progress_callback=on_progress)
    
    print(f"\\nCompleted: {processed}, Failed: {failed}")


async def search_documents(
    engine: DocumentProcessingEngine,
    query: str = None,
    doc_type: str = None,
    limit: int = 10
):
    """Search processed documents"""
    search_query = {'limit': limit}
    
    if query:
        search_query['text'] = query
    if doc_type:
        search_query['document_type'] = doc_type
    
    results = await engine.metadata_store.search(search_query)
    
    print(f"Found {len(results)} documents:\\n")
    for r in results:
        print(f"ID: {r.file_id}")
        print(f"  File: {r.filename}")
        print(f"  Type: {r.structured_metadata.document_type.value}")
        print(f"  Vendor: {r.structured_metadata.vendor_name or 'N/A'}")
        print(f"  Summary: {r.structured_metadata.summary[:80]}...")
        print()


async def show_stats(engine: DocumentProcessingEngine):
    """Show processing statistics"""
    stats = engine.file_storage.get_storage_stats()
    
    print("Storage Statistics")
    print("=" * 40)
    print(f"Total files: {stats['total_files']}")
    print(f"Total size: {stats['total_size_bytes'] / 1024 / 1024:.2f} MB")
    print("\\nBy category:")
    for cat, data in stats['by_category'].items():
        if data['count'] > 0:
            size_mb = data['size_bytes'] / 1024 / 1024
            print(f"  {cat}: {data['count']} files ({size_mb:.2f} MB)")


async def check_ollama():
    """Check Ollama availability"""
    print("Checking Ollama status...")
    
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    
    is_available = await OllamaProvider.check_availability(base_url)
    
    if is_available:
        print(f"✓ Ollama is running at {base_url}")
        
        # Try to list models
        try:
            provider = OllamaProvider(base_url=base_url)
            models = await provider.list_models()
            print(f"\\nAvailable models:")
            for model in models:
                marker = " (vision)" if any(vm in model for vm in OllamaProvider.VISION_MODELS) else ""
                print(f"  - {model}{marker}")
        except Exception as e:
            print(f"Could not list models: {e}")
    else:
        print(f"✗ Ollama is not available at {base_url}")
        print("\\nTo set up Ollama:")
        print("  1. Install from https://ollama.ai")
        print("  2. Pull a vision model: ollama pull llava")
        print("  3. Start server: ollama serve")


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="AI Vision Document Processor CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single file with Ollama (local)
  AI_PROVIDER=ollama ai-vision process invoice.pdf
  
  # Check Ollama status
  ai-vision ollama-status
  
  # Process multiple files
  ai-vision process *.pdf *.jpg
  
  # Search documents
  ai-vision search --type invoice "TechCorp"
  
  # Show statistics
  ai-vision stats
        """
    )
    
    parser.add_argument(
        "--config", "-c",
        help="Configuration file path",
        type=Path
    )
    parser.add_argument(
        "--provider",
        choices=["mock", "ollama", "qwen", "openai"],
        help="AI provider (overrides env)"
    )
    parser.add_argument(
        "--db",
        help="Database path (overrides env)"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Process command
    process_parser = subparsers.add_parser(
        "process",
        help="Process image or PDF files"
    )
    process_parser.add_argument(
        "files",
        nargs="+",
        help="Files to process",
        type=Path
    )
    process_parser.add_argument(
        "--json", "-j",
        action="store_true",
        help="Output JSON format"
    )
    process_parser.add_argument(
        "--prompt", "-p",
        help="Custom analysis prompt"
    )
    
    # Search command
    search_parser = subparsers.add_parser(
        "search",
        help="Search processed documents"
    )
    search_parser.add_argument(
        "query",
        nargs="?",
        help="Search query"
    )
    search_parser.add_argument(
        "--type", "-t",
        help="Filter by document type"
    )
    search_parser.add_argument(
        "--limit", "-l",
        type=int,
        default=10,
        help="Maximum results"
    )
    
    # Stats command
    stats_parser = subparsers.add_parser(
        "stats",
        help="Show statistics"
    )
    
    # Ollama status command
    ollama_parser = subparsers.add_parser(
        "ollama-status",
        help="Check Ollama server status"
    )
    
    # Reprocess command
    reprocess_parser = subparsers.add_parser(
        "reprocess",
        help="Re-process existing document"
    )
    reprocess_parser.add_argument(
        "file_id",
        help="Document ID to reprocess"
    )
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Handle Ollama status check (doesn't need full engine)
    if args.command == "ollama-status":
        asyncio.run(check_ollama())
        return
    
    # Load config
    config = AppConfig.from_env()
    if args.provider:
        config.ai.provider = args.provider
    if args.db:
        config.storage.db_path = args.db
    
    try:
        config.validate()
    except ValueError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Create engine
    try:
        engine = create_engine_from_config(config)
    except Exception as e:
        print(f"Failed to initialize: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Execute command
    if args.command == "process":
        asyncio.run(process_files(engine, args.files, args.json))
    elif args.command == "search":
        asyncio.run(search_documents(engine, args.query, args.type, args.limit))
    elif args.command == "stats":
        asyncio.run(show_stats(engine))
    elif args.command == "reprocess":
        print(f"Reprocessing {args.file_id}...")
        result = asyncio.run(engine.reprocess_file(args.file_id))
        print(f"Status: {result.status.value}")
        print(f"Type: {result.structured_metadata.document_type.value}")


if __name__ == "__main__":
    main()
'''

with open(f"{base_path}/src/ai_vision_processor/cli.py", "w") as f:
    f.write(updated_cli_content)