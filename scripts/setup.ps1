# Setup script for Windows PowerShell

Write-Host "Setting up AI Vision Document Processor..." -ForegroundColor Green

# Check Python
$pythonVersion = python --version 2>&1
Write-Host "Python version: $pythonVersion"

# Create virtual environment
if (-not (Test-Path "venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv venv
}

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
.\venv\Scripts\Activate.ps1

# Upgrade pip
pip install --upgrade pip

# Install dependencies
Write-Host "Installing dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt

# Install package
pip install -e .

# Create directories
New-Item -ItemType Directory -Force -Path "data"
New-Item -ItemType Directory -Force -Path "storage"
New-Item -ItemType Directory -Force -Path "logs"

# Copy environment file
if (-not (Test-Path ".env")) {
    Write-Host "Creating .env file from template..." -ForegroundColor Yellow
    Copy-Item ".env.example" ".env"
    Write-Host "Please edit .env with your API keys" -ForegroundColor Red
}

Write-Host ""
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:"
Write-Host "1. Edit .env with your API configuration"
Write-Host "2. Run: .\venv\Scripts\Activate.ps1"
Write-Host "3. Start server: python -m ai_vision_processor.api.server"
Write-Host "4. Or use CLI: ai-vision process your-file.pdf"
