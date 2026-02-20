.PHONY: help install test run clean docker-build docker-run

help:
	@echo "AI Vision Document Processor - Available commands:"
	@echo ""
	@echo "  make install      - Install dependencies and setup environment"
	@echo "  make test         - Run test suite"
	@echo "  make run          - Start API server (development with reload)"
	@echo "  make run-prod     - Start API server (production)"
	@echo "  make cli          - Run CLI tool"
	@echo "  make clean        - Remove generated files"
	@echo "  make docker-build - Build Docker image"
	@echo "  make docker-run   - Run with Docker Compose"
	@echo ""

install:
	@echo "Setting up environment..."
	bash scripts/setup.sh

test:
	PYTHONPATH=src pytest tests/ -v --tb=short

run:
	PYTHONPATH=src python start_server.py

run-prod:
	PYTHONPATH=src UVICORN_RELOAD=false python start_server.py

cli:
	@read -p "Enter command: " cmd; \
	PYTHONPATH=src python -m ai_vision_processor.cli $$cmd

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	rm -rf build/ dist/ *.egg-info/
	rm -rf .pytest_cache/ .coverage htmlcov/

docker-build:
	docker build -t ai-vision-processor:latest .

docker-run:
	docker-compose up -d

docker-stop:
	docker-compose down

format:
	black src/ tests/ --line-length 100

lint:
	flake8 src/ --max-line-length 100 --extend-ignore=E203
