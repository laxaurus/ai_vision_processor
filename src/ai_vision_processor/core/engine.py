"""
Processing Engine - Final Fixed Version
=======================================

This version:
1. Defines ProcessingResult with discovery fields inline
2. Uses correct DocumentType enum values
3. Handles the id_document -> ID_DOCUMENT mapping
"""
"""
Processing Engine - Fixed for Discovery Mode
============================================

Fixes:
- Handles None structured_metadata when saving
- Ensures descriptions is always a list of strings
- Better error handling in process_file
"""

import os
import hashlib
import asyncio
import logging
from pathlib import Path
from typing import Optional, List, Callable, Dict, Any, Tuple
from datetime import datetime

from .models import ProcessingStatus, ExtractedMetadata, DocumentType
from .providers import VisionProvider, ExtractionMode
from .processors import ProcessorRegistry, DocumentProcessor
from .parser import MetadataParser

logger = logging.getLogger(__name__)


# Inline ProcessingResult to avoid conflicts
class ProcessingResult:
    """Complete processing result for a document with discovery mode support."""
    
    def __init__(
        self,
        file_id: str,
        filename: str,
        file_hash: str,
        mime_type: str,
        file_size: int,
        status: ProcessingStatus,
        created_at: str,
        processed_at: Optional[str] = None,
        raw_description: Optional[str] = None,
        structured_metadata: Optional[ExtractedMetadata] = None,
        processing_time_ms: Optional[float] = None,
        model_used: Optional[str] = None,
        error_message: Optional[str] = None,
        storage_path: Optional[str] = None,
        page_count: int = 1,
        extraction_mode: str = "structured",
        discovery_info: Optional[Dict[str, Any]] = None,
        structured_data: Optional[Dict[str, Any]] = None
    ):
        self.file_id = file_id
        self.filename = filename
        self.file_hash = file_hash
        self.mime_type = mime_type
        self.file_size = file_size
        self.status = status
        self.created_at = created_at
        self.processed_at = processed_at
        self.raw_description = raw_description
        self.structured_metadata = structured_metadata
        self.processing_time_ms = processing_time_ms
        self.model_used = model_used
        self.error_message = error_message
        self.storage_path = storage_path
        self.page_count = page_count
        self.extraction_mode = extraction_mode
        self.discovery_info = discovery_info
        self.structured_data = structured_data
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary including all discovery fields"""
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


class DocumentProcessingEngine:
    """Main orchestrator for document processing with discovery mode support."""
    
    def __init__(
        self,
        vision_provider: VisionProvider,
        metadata_store: Any,
        file_storage: Any,
        max_concurrent: int = 3,
        enable_ocr_fallback: bool = False,
        default_extraction_mode: ExtractionMode = ExtractionMode.DISCOVERY
    ):
        self.vision_provider = vision_provider
        self.metadata_store = metadata_store
        self.file_storage = file_storage
        self.metadata_parser = MetadataParser()
        self.processor_registry = ProcessorRegistry()
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.enable_ocr_fallback = enable_ocr_fallback
        self.default_extraction_mode = default_extraction_mode
        
        logger.info(
            f"Initialized engine with {vision_provider.get_model_name()}, "
            f"max_concurrent={max_concurrent}, mode={default_extraction_mode.value}"
        )
    
    async def process_file(
        self,
        file_bytes: bytes,
        filename: str,
        mime_type: Optional[str] = None,
        custom_prompt: Optional[str] = None,
        metadata_override: Optional[Dict] = None,
        extraction_mode: Optional[ExtractionMode] = None
    ) -> ProcessingResult:
        """Process a single file end-to-end with configurable extraction mode."""
        mode = extraction_mode or self.default_extraction_mode
        start_time = asyncio.get_event_loop().time()
        file_id = self._generate_id(file_bytes, filename)
        file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
        
        # Check for existing processed file
        existing = await self.metadata_store.get_by_hash(file_hash)
        if existing:
            logger.info(f"File {filename} already processed as {existing.file_id}")
            return existing
        
        # Get appropriate processor
        try:
            processor = self.processor_registry.get_processor(filename)
        except ValueError as e:
            return self._create_error_result(
                file_id, filename, file_hash, len(file_bytes),
                str(e), start_time
            )
        
        # Initialize result
        result = ProcessingResult(
            file_id=file_id,
            filename=filename,
            file_hash=file_hash,
            mime_type=mime_type or "application/octet-stream",
            file_size=len(file_bytes),
            status=ProcessingStatus.PROCESSING,
            created_at=datetime.now().isoformat(),
            model_used=self.vision_provider.get_model_name(),
            extraction_mode=mode.value
        )
        
        try:
            # Step 1: Convert document to images
            logger.debug(f"Converting {filename} to images...")
            pages = await processor.process(file_bytes, filename)
            result.page_count = len(pages)
            
            # Step 2: AI Analysis with selected mode
            logger.debug(f"Analyzing {len(pages)} pages with mode={mode.value}...")
            
            descriptions = []
            if mode == ExtractionMode.DISCOVERY and len(pages) == 1:
                # Use discovery mode for single-page documents
                analysis_result = await self._analyze_with_discovery(pages[0], custom_prompt)
                
                # FIX: Ensure description is a string
                desc = analysis_result.get("description", "")
                if isinstance(desc, list):
                    desc = "\\n".join(str(d) for d in desc)
                descriptions.append(desc)
                
                result.discovery_info = analysis_result.get("discovery", {})
                result.structured_data = analysis_result.get("structured_data", {})
            else:
                # Use standard multi-page analysis
                descriptions = await self._analyze_pages(pages, custom_prompt, mode)
                result.discovery_info = None
                result.structured_data = None
            
            # FIX: Ensure all descriptions are strings
            descriptions = [str(d) if not isinstance(d, str) else d for d in descriptions]
            result.raw_description = "\\n\\n".join(descriptions)
            
            # Step 3: Parse structured metadata
            logger.debug("Parsing metadata...")
            
            # If we have structured data from discovery mode, use it
            if result.structured_data:
                result.structured_metadata = self._convert_dict_to_metadata(result.structured_data)
            else:
                result.structured_metadata = self.metadata_parser.parse(result.raw_description)
            
            # FIX: Ensure structured_metadata is not None
            if result.structured_metadata is None:
                result.structured_metadata = ExtractedMetadata(
                    document_type=DocumentType.GENERAL,
                    summary="Failed to extract structured metadata"
                )
            
            # Apply manual overrides if provided
            if metadata_override:
                self._apply_metadata_override(result.structured_metadata, metadata_override)
            
            # Step 4: Save file to organized storage
            logger.debug("Saving to storage...")
            storage_path = await self.file_storage.save(file_bytes, result)
            result.storage_path = storage_path
            
            # Finalize
            result.status = ProcessingStatus.COMPLETED
            result.processed_at = datetime.now().isoformat()
            result.processing_time_ms = (
                asyncio.get_event_loop().time() - start_time
            ) * 1000
            
            # Persist to database
            await self.metadata_store.save(result)
            
            logger.info(
                f"Processed {filename} -> {result.structured_metadata.document_type.value} "
                f"({result.processing_time_ms:.0f}ms, mode={mode.value})"
            )
            
        except Exception as e:
            logger.exception(f"Processing failed for {filename}")
            result.status = ProcessingStatus.FAILED
            result.error_message = str(e)
            result.processed_at = datetime.now().isoformat()
            result.processing_time_ms = (
                asyncio.get_event_loop().time() - start_time
            ) * 1000
            
            # FIX: Ensure structured_metadata is not None before saving
            if result.structured_metadata is None:
                result.structured_metadata = ExtractedMetadata(
                    document_type=DocumentType.GENERAL,
                    summary=f"Processing failed: {str(e)}"
                )
            
            await self.metadata_store.save(result)
            raise ProcessingError(f"Failed to process {filename}: {str(e)}") from e
        
        return result
    
    async def _analyze_with_discovery(
        self,
        page_bytes: bytes,
        custom_prompt: Optional[str]
    ) -> Dict[str, Any]:
        """Perform two-stage discovery extraction on a single page."""
        async with self.semaphore:
            try:
                result = await self.vision_provider.extract_with_discovery(
                    page_bytes, custom_prompt
                )
                return result
            except Exception as e:
                logger.error(f"Discovery extraction failed: {e}")
                # Return a valid result structure on failure
                return {
                    "description": f"Discovery failed: {str(e)}",
                    "model": self.vision_provider.get_model_name(),
                    "usage": {},
                    "extraction_mode": "discovery",
                    "discovery": {
                        "error": str(e),
                        "detected_type": "general",
                        "confidence": "low",
                        "profile_used": "General"
                    },
                    "structured_data": None
                }
    
    async def _analyze_pages(
        self,
        pages: List[bytes],
        custom_prompt: Optional[str],
        mode: ExtractionMode
    ) -> List[str]:
        """Analyze multiple pages with specified mode."""
        descriptions = []
        
        for i, page_bytes in enumerate(pages):
            page_prompt = custom_prompt
            if i > 0 and not custom_prompt:
                page_prompt = (
                    "Continue analyzing this document page. "
                    "Focus on totals, signatures, or additional details."
                )
            
            async with self.semaphore:
                try:
                    vision_result = await self.vision_provider.describe_image(
                        page_bytes,
                        page_prompt,
                        mode=mode
                    )
                    
                    # FIX: Ensure description is a string
                    desc = vision_result.get("description", "")
                    if isinstance(desc, list):
                        desc = "\\n".join(str(d) for d in desc)
                    
                    descriptions.append(f"Page {i+1}:\\n{desc}")
                except Exception as e:
                    logger.error(f"Page {i+1} analysis failed: {e}")
                    descriptions.append(f"Page {i+1}: [Analysis failed - {str(e)}]")
        
        return descriptions
    
    def _convert_dict_to_metadata(self, data: Dict[str, Any]) -> ExtractedMetadata:
        """Convert structured dictionary to ExtractedMetadata object."""
        if not data:
            return ExtractedMetadata(
                document_type=DocumentType.GENERAL,
                summary="No structured data available"
            )
        
        doc_type_str = data.get("document_type", "general").lower()
        
        # Map string values to DocumentType enum
        doc_type_map = {
            "invoice": DocumentType.INVOICE,
            "receipt": DocumentType.RECEIPT,
            "statement": DocumentType.STATEMENT,
            "contract": DocumentType.CONTRACT,
            "id": DocumentType.ID_DOCUMENT,
            "id_document": DocumentType.ID_DOCUMENT,
            "form": DocumentType.FORM,
            "handwritten": DocumentType.HANDWRITTEN,
            "general": DocumentType.GENERAL
        }
        
        doc_type = doc_type_map.get(doc_type_str, DocumentType.GENERAL)
        
        return ExtractedMetadata(
            document_type=doc_type,
            confidence=data.get("confidence", 0.0),
            entities=data.get("entities", {}),
            dates=self._extract_dates(data),
            amounts=self._extract_amounts(data),
            vendor_name=data.get("vendor_name") or data.get("merchant_name") or data.get("institution_name"),
            invoice_number=data.get("invoice_number") or data.get("receipt_number") or data.get("document_number"),
            due_date=data.get("due_date"),
            payment_status=data.get("payment_status"),
            categories=data.get("categories", []),
            tags=data.get("tags", []),
            summary=data.get("summary") or data.get("content_summary", ""),
            action_items=data.get("action_items", []),
            reminder_date=data.get("reminder_date")
        )
    
    def _extract_dates(self, data: Dict[str, Any]) -> List[str]:
        """Extract all date fields from structured data."""
        dates = []
        date_fields = [
            "invoice_date", "transaction_date", "date_written", "contract_date",
            "effective_date", "expiry_date", "due_date", "statement_period_start",
            "statement_period_end", "date_of_birth", "issue_date"
        ]
        for field in date_fields:
            if field in data and data[field]:
                dates.append(data[field])
        return dates
    
    def _extract_amounts(self, data: Dict[str, Any]) -> List[float]:
        """Extract all monetary amounts from structured data."""
        amounts = []
        amount_fields = [
            "total_amount", "amount", "opening_balance", "closing_balance",
            "tax_amount", "discount", "contract_value"
        ]
        for field in amount_fields:
            if field in data and data[field]:
                try:
                    amounts.append(float(data[field]))
                except (ValueError, TypeError):
                    pass
        
        if "line_items" in data and isinstance(data["line_items"], list):
            for item in data["line_items"]:
                if isinstance(item, dict) and "amount" in item:
                    try:
                        amounts.append(float(item["amount"]))
                    except (ValueError, TypeError):
                        pass
        
        return amounts
    
    def _generate_id(self, content: bytes, filename: str) -> str:
        """Generate unique file ID."""
        hash_input = f"{filename}:{len(content)}:{datetime.now().isoformat()}"
        return hashlib.md5(hash_input.encode()).hexdigest()[:12]
    
    def _create_error_result(
        self,
        file_id: str,
        filename: str,
        file_hash: str,
        file_size: int,
        error_message: str,
        start_time: float
    ) -> ProcessingResult:
        """Create result object for error cases."""
        return ProcessingResult(
            file_id=file_id,
            filename=filename,
            file_hash=file_hash,
            mime_type="unknown",
            file_size=file_size,
            status=ProcessingStatus.FAILED,
            created_at=datetime.now().isoformat(),
            processed_at=datetime.now().isoformat(),
            error_message=error_message,
            processing_time_ms=(asyncio.get_event_loop().time() - start_time) * 1000,
            model_used=self.vision_provider.get_model_name(),
            extraction_mode="error",
            structured_metadata=ExtractedMetadata(
                document_type=DocumentType.GENERAL,
                summary=f"Error: {error_message}"
            )
        )
    
    def _apply_metadata_override(
        self,
        metadata: ExtractedMetadata,
        override: Dict
    ):
        """Apply manual metadata overrides."""
        if 'tags' in override:
            metadata.tags.extend(override['tags'])
        if 'document_type' in override:
            try:
                metadata.document_type = metadata.document_type.__class__(override['document_type'])
            except:
                pass
        if 'categories' in override:
            metadata.categories.extend(override['categories'])
    
    def get_supported_formats(self) -> List[str]:
        """Return list of supported file extensions."""
        return self.processor_registry.list_supported_types()


class ProcessingError(Exception):
    """Custom exception for processing failures."""
    pass