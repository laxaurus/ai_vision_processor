# File: /mnt/kimi/output/ai_vision_processor/README.md
readme_content = '''# AI Vision Document Processor

A production-ready, modular Python system for processing images and PDFs with AI-powered content recognition using Vision-Language Models (Qwen-VL, GPT-4V, etc.).

## Features

- **Multi-Format Support**: PDF, JPG, PNG, TIFF, WebP, GIF, BMP
- **AI-Powered Analysis**: Extract text, entities, dates, amounts, and document structure
- **Smart Classification**: Automatically categorize documents (invoices, receipts, statements, contracts, etc.)
- **Structured Metadata**: JSON output with confidence scores and extracted fields
- **Intelligent Storage**: Automatic file organization by type and date
- **Full-Text Search**: SQLite with FTS5 for fast content search
- **Batch Processing**: Handle multiple files with concurrent processing
- **REST API**: FastAPI-based web interface with auto-generated docs
- **Extensible**: Plugin architecture for custom processors and workflows

## Quick Start

### 1. Installation

```bash
# Clone repository
git clone https://github.com/yourusername/ai-vision-processor.git
cd ai-vision-processor

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\\Scripts\\activate

# Install dependencies
pip install -r requirements.txt

# Or install as package
pip install -e .
```


![Web test client](docs/web-test-client.png)