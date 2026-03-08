"""
Data Models
===========
Pydantic models and dataclasses for the document processing system.
"""

from enum import Enum
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field


class DocumentType(Enum):
    """Document classification types - MUST match profiles in providers.py"""
    INVOICE = "invoice"
    RECEIPT = "receipt"
    STATEMENT = "statement"
    CONTRACT = "contract"
    ID_DOCUMENT = "id"  # Maps to "id" value but named ID_DOCUMENT for clarity
    FORM = "form"
    HANDWRITTEN = "handwritten"
    GENERAL = "general"


class ProcessingStatus(Enum):
    """Processing status values"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ExtractedMetadata:
    """Structured metadata extracted from document"""
    document_type: DocumentType = DocumentType.GENERAL
    confidence: float = 0.0
    entities: Dict[str, Any] = field(default_factory=dict)
    dates: List[str] = field(default_factory=list)
    amounts: List[float] = field(default_factory=list)
    vendor_name: Optional[str] = None
    invoice_number: Optional[str] = None
    due_date: Optional[str] = None
    payment_status: Optional[str] = None
    categories: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    summary: str = ""
    action_items: List[str] = field(default_factory=list)
    reminder_date: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_type": self.document_type.value if self.document_type else "general",
            "confidence": self.confidence,
            "entities": self.entities,
            "dates": self.dates,
            "amounts": self.amounts,
            "vendor_name": self.vendor_name,
            "invoice_number": self.invoice_number,
            "due_date": self.due_date,
            "payment_status": self.payment_status,
            "categories": self.categories,
            "tags": self.tags,
            "summary": self.summary,
            "action_items": self.action_items,
            "reminder_date": self.reminder_date
        }


@dataclass
class ProcessingResult:
    """
    Complete processing result for a document.
    Updated to support discovery mode.
    """
    file_id: str
    filename: str
    file_hash: str
    mime_type: str
    file_size: int
    status: ProcessingStatus
    created_at: str
    processed_at: Optional[str] = None
    raw_description: Optional[str] = None
    structured_metadata: Optional[ExtractedMetadata] = None
    processing_time_ms: Optional[float] = None
    model_used: Optional[str] = None
    error_message: Optional[str] = None
    storage_path: Optional[str] = None
    page_count: int = 1
    
    # Discovery mode fields
    extraction_mode: str = "structured"
    discovery_info: Optional[Dict[str, Any]] = None
    structured_data: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_id": self.file_id,
            "filename": self.filename,
            "file_hash": self.file_hash,
            "mime_type": self.mime_type,
            "file_size": self.file_size,
            "status": self.status.value if self.status else None,
            "created_at": self.created_at,
            "processed_at": self.processed_at,
            "raw_description": self.raw_description,
            "structured_metadata": self.structured_metadata.to_dict() if self.structured_metadata else None,
            "processing_time_ms": self.processing_time_ms,
            "model_used": self.model_used,
            "error_message": self.error_message,
            "storage_path": self.storage_path,
            "page_count": self.page_count,
            "extraction_mode": self.extraction_mode,
            "discovery_info": self.discovery_info,
            "structured_data": self.structured_data
        }


# Pydantic models for API (if FastAPI is available)
try:
    from pydantic import BaseModel
    
    class ProcessingRequest(BaseModel):
        custom_prompt: Optional[str] = None
        tags: Optional[List[str]] = None
        extraction_mode: Optional[str] = "discovery"
    
    class ProcessingResponse(BaseModel):
        success: bool
        file_id: str
        status: str
        document_type: str
        summary: Optional[str] = None
        entities: Dict[str, Any] = field(default_factory=dict)
        storage_path: Optional[str] = None
        processing_time_ms: float = 0.0
        page_count: int = 1
        extraction_mode: str = "structured"
        raw_description: Optional[str] = None
        discovery: Optional[Dict[str, Any]] = None
        structured_data: Optional[Dict[str, Any]] = None
        error: Optional[str] = None
    
    class SearchRequest(BaseModel):
        query: Optional[str] = None
        document_type: Optional[str] = None
        vendor_name: Optional[str] = None
        date_from: Optional[str] = None
        date_to: Optional[str] = None
        tags: Optional[List[str]] = None
        limit: int = 20
    
    class SearchResponse(BaseModel):
        count: int
        documents: List[Dict[str, Any]]
    
    class DocumentTypeStats(BaseModel):
        types: List[str]
        statistics: Dict[str, int]

except ImportError:
    pass