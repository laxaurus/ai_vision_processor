"""
Data Models
===========
Pydantic and dataclass models for the document processing pipeline.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Optional, Dict, List, Any
from pydantic import BaseModel, Field


class DocumentType(str, Enum):
    """Classification of document types"""
    INVOICE = "invoice"
    RECEIPT = "receipt"
    STATEMENT = "statement"
    CONTRACT = "contract"
    ID_DOCUMENT = "id_document"
    FORM = "form"
    HANDWRITTEN = "handwritten"
    GENERAL = "general"
    UNKNOWN = "unknown"


class ProcessingStatus(str, Enum):
    """Processing lifecycle states"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ExtractedMetadata:
    """Structured metadata extracted from AI analysis"""
    document_type: DocumentType = DocumentType.UNKNOWN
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
    
    def to_dict(self) -> Dict:
        """Convert to dictionary with enum handling"""
        return {
            **asdict(self),
            'document_type': self.document_type.value
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "ExtractedMetadata":
        """Create from dictionary"""
        if 'document_type' in data:
            data['document_type'] = DocumentType(data['document_type'])
        return cls(**data)


@dataclass
class ProcessingResult:
    """Complete processing result with all metadata"""
    file_id: str
    filename: str
    file_hash: str
    mime_type: str
    file_size: int
    status: ProcessingStatus
    created_at: str
    processed_at: Optional[str] = None
    raw_description: str = ""
    structured_metadata: ExtractedMetadata = field(default_factory=ExtractedMetadata)
    processing_time_ms: float = 0.0
    model_used: str = ""
    error_message: Optional[str] = None
    storage_path: Optional[str] = None
    page_count: int = 1
    
    def to_dict(self) -> Dict:
        """Full serialization"""
        return {
            **asdict(self),
            'status': self.status.value,
            'structured_metadata': self.structured_metadata.to_dict()
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "ProcessingResult":
        """Deserialize from dictionary"""
        data['status'] = ProcessingStatus(data['status'])
        data['structured_metadata'] = ExtractedMetadata.from_dict(data['structured_metadata'])
        return cls(**data)


# API Request/Response Models
class ProcessingRequest(BaseModel):
    """API request model for document processing"""
    custom_prompt: Optional[str] = Field(
        None, 
        description="Custom prompt to guide AI analysis"
    )
    tags: List[str] = Field(
        default_factory=list,
        description="Additional manual tags to attach"
    )
    priority: str = Field(
        "normal",
        description="Processing priority (low, normal, high)"
    )
    extract_structured: bool = Field(
        True,
        description="Whether to extract structured metadata"
    )


class ProcessingResponse(BaseModel):
    """API response model"""
    success: bool
    file_id: str
    status: str
    document_type: Optional[str] = None
    summary: Optional[str] = None
    entities: Dict = Field(default_factory=dict)
    storage_path: Optional[str] = None
    processing_time_ms: float = 0.0
    page_count: int = 1
    error: Optional[str] = None


class SearchRequest(BaseModel):
    """Search parameters"""
    document_type: Optional[str] = None
    vendor_name: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    query: Optional[str] = None
    limit: int = Field(100, ge=1, le=1000)


class SearchResponse(BaseModel):
    """Search results"""
    count: int
    documents: List[Dict]


class DocumentTypeStats(BaseModel):
    """Document type statistics"""
    types: List[str]
    statistics: Dict[str, int]
