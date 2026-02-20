"""
AI Vision Document Processor
============================
A modular, API-friendly system for processing images and PDFs with AI-powered
content recognition using Vision-Language Models (Qwen-VL, GPT-4V, etc.).
"""

__version__ = "1.0.0"
__author__ = "AI Vision Processor Team"

from .core.engine import DocumentProcessingEngine
from .core.providers import VisionProvider, QwenVLProvider, OpenAIGPT4VProvider
from .core.models import ProcessingResult, ExtractedMetadata, DocumentType

__all__ = [
    "DocumentProcessingEngine",
    "VisionProvider", 
    "QwenVLProvider",
    "OpenAIGPT4VProvider",
    "ProcessingResult",
    "ExtractedMetadata",
    "DocumentType",
]
