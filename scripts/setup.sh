#!/bin/bash
# Setup script for AI Vision Processor

set -e

echo "Setting up AI Vision Document Processor..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Install package in development mode
pip install -e .

# Create directories
mkdir -p data storage logs

# Copy environment file if not exists
if [ ! -f ".env" ]; then
    echo "Creating .env file from template..."
    cp .env.example .env
    echo "Please edit .env with your API keys"
fi

echo ""
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Edit .env with your API configuration"
echo "2. Run: source venv/bin/activate"
echo "3. Start server: python -m ai_vision_processor.api.server"
echo "4. Or use CLI: ai-vision process your-file.pdf"
