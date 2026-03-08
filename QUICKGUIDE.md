 
# Quick Start Guide

## 5-Minute Setup

### 1. Install (1 minute)

```bash
# Clone or extract the project
cd ai_vision_processor

# Run automated setup
make install
# Or on Windows: .\scripts\setup.ps1
```

### 2. Configure (1 minute)

Choose your AI provider:

#### Option A: Ollama (Local - Recommended for privacy)
```bash
# Install Ollama (one-time)
./scripts/setup_ollama.sh
# Or manually: https://ollama.ai

# Pull a vision model
ollama pull llava

# Start Ollama server
ollama serve

# In another terminal, configure:
echo "AI_PROVIDER=ollama" >> .env
echo "OLLAMA_MODEL=llava" >> .env
```

#### Option B: Qwen (Cloud - Alibaba Cloud)
```bash
echo "AI_PROVIDER=qwen" >> .env
echo "QWEN_API_KEY=your-dashscope-key" >> .env
```

#### Option C: OpenAI (Cloud)
```bash
echo "AI_PROVIDER=openai" >> .env
echo "OPENAI_API_KEY=your-openai-key" >> .env
```

#### Option D: Mock (Testing - No API)
```bash
echo "AI_PROVIDER=mock" >> .env
```

### 3. Validate (1 minute)

```bash
# Check setup
python scripts/validate_setup.py

# If using Ollama, check it's running
python -m ai_vision_processor.cli ollama-status
```

### 4. Run (1 minute)

```bash
# Recommended
make run

# Or directly
PYTHONPATH=src python start_server.py

# Server runs at http://localhost:8000
# API docs at http://localhost:8000/docs
```

### 5. Test (1 minute)

```bash
# Using curl
curl -X POST "http://localhost:8000/process" \
  -F "file=@path/to/your/document.pdf"

# Using CLI
PYTHONPATH=src python -m ai_vision_processor.cli process path/to/your/document.pdf
```

## Ollama-Specific Setup

### Install Ollama

**Linux/macOS:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Or use our helper:**
```bash
./scripts/setup_ollama.sh
```

### Available Vision Models

| Model | Size | Speed | Quality | Best For |
|-------|------|-------|---------|----------|
| `llava` | 4.7GB | Medium | Good | General documents |
| `llava-phi3` | 2.8GB | Fast | Good | Quick processing |
| `bakllava` | 4.7GB | Medium | Good | Alternative to llava |
| `moondream` | 1.6GB | Very Fast | Basic | Simple documents, low resource |

### Pull and Use a Model

```bash
# Pull model
ollama pull llava

# Start server (keep running)
ollama serve

# Test in another terminal
curl http://localhost:11434/api/tags
```

### Configure Environment

```bash
# .env file
AI_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llava
OLLAMA_TIMEOUT=120
```

## First API Call

**Request:**
```bash
curl -X POST "http://localhost:8000/process" \
  -F "file=@invoice.pdf" \
  -F 'request={"tags":["urgent"]}'
```

**Response:**
```json
{
  "success": true,
  "file_id": "a1b2c3d4e5f6",
  "status": "completed",
  "document_type": "invoice",
  "summary": "Invoice from TechCorp for software license...",
  "entities": {
    "vendor": "TechCorp Solutions Ltd",
    "amounts": [1250.00, 1000.00, 250.00],
    "dates": ["January 15, 2024", "February 15, 2024"],
    "invoice_number": "INV-2024-001234",
    "payment_status": "unpaid"
  },
  "storage_path": "/storage/invoice/2024/01/a1b2c3d4_invoice.pdf",
  "processing_time_ms": 2450.5,
  "page_count": 1
}
```

## Common Tasks

### Check Ollama status
```bash
PYTHONPATH=src python -m ai_vision_processor.cli ollama-status
```

### Process multiple files
```bash
PYTHONPATH=src python -m ai_vision_processor.cli process *.pdf *.jpg
```

### Search documents
```bash
# Search by vendor
PYTHONPATH=src python -m ai_vision_processor.cli search "TechCorp"

# Search by type
PYTHONPATH=src python -m ai_vision_processor.cli search --type invoice
```

## Troubleshooting

**"Cannot connect to Ollama"**
```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Start Ollama if needed
ollama serve
```

**"Model not found"**
```bash
# Pull the model first
ollama pull llava
```

**Slow processing with Ollama**
- Use smaller model: `ollama pull moondream`
- Increase timeout: `OLLAMA_TIMEOUT=300`

**Out of memory**
- Use `moondream` model (1.6GB)
- Close other applications
- Use cloud provider instead (Qwen/OpenAI)




## Web Test Client

A simple HTML-based web interface is included for easy testing:

```bash
# Start the web server (serves on port 8080)
python serve_web.py
```
# Or open directly in browser
open web_test.html  # macOS
xdg-open web_test.html  # Linux
start web_test.html  # Windows
