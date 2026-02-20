"""
Processing Engine
=================
Main orchestrator coordinating document processing pipeline.
"""

import os
import hashlib
import asyncio
import logging
from pathlib import Path
from typing import Optional, List, Callable, Dict, Any, Tuple
from datetime import datetime

from .models import ProcessingResult, ProcessingStatus, ExtractedMetadata
from .providers import VisionProvider
from .processors import ProcessorRegistry, DocumentProcessor
from .parser import MetadataParser

logger = logging.getLogger(__name__)


class DocumentProcessingEngine:
    """
    Main orchestrator for document processing.
    
    Coordinates:
    1. File validation and conversion
    2. AI vision analysis
    3. Metadata extraction
    4. Result storage
    """
    
    def __init__(
        self,
        vision_provider: VisionProvider,
        metadata_store: Any,  # MetadataStore interface
        file_storage: Any,    # FileStorage interface
        max_concurrent: int = 3,
        enable_ocr_fallback: bool = False
    ):
        self.vision_provider = vision_provider
        self.metadata_store = metadata_store
        self.file_storage = file_storage
        self.metadata_parser = MetadataParser()
        self.processor_registry = ProcessorRegistry()
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.enable_ocr_fallback = enable_ocr_fallback
        
        logger.info(
            f"Initialized engine with {vision_provider.get_model_name()}, "
            f"max_concurrent={max_concurrent}"
        )
    
    async def process_file(
        self,
        file_bytes: bytes,
        filename: str,
        mime_type: Optional[str] = None,
        custom_prompt: Optional[str] = None,
        metadata_override: Optional[Dict] = None
    ) -> ProcessingResult:
        """
        Process a single file end-to-end.
        
        Args:
            file_bytes: Raw file content
            filename: Original filename
            mime_type: Optional MIME type hint
            custom_prompt: Optional custom prompt for LLM
            metadata_override: Optional manual metadata to merge
        
        Returns:
            ProcessingResult with all extracted metadata
        """
        start_time = asyncio.get_event_loop().time()
        file_id = self._generate_id(file_bytes, filename)
        file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
        
        # Check for existing processed file (deduplication)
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
            model_used=self.vision_provider.get_model_name()
        )
        
        try:
            # Step 1: Convert document to images
            logger.debug(f"Converting {filename} to images...")
            pages = await processor.process(file_bytes, filename)
            result.page_count = len(pages)
            
            # Step 2: AI Analysis (with semaphore for rate limiting)
            logger.debug(f"Sending {len(pages)} pages to AI...")
            descriptions = await self._analyze_pages(pages, custom_prompt)
            result.raw_description = "\n\n".join(descriptions)
            
            # Step 3: Parse structured metadata
            logger.debug("Parsing metadata...")
            result.structured_metadata = self.metadata_parser.parse(result.raw_description)
            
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
                f"({result.processing_time_ms:.0f}ms)"
            )
            
        except Exception as e:
            logger.exception(f"Processing failed for {filename}")
            result.status = ProcessingStatus.FAILED
            result.error_message = str(e)
            result.processed_at = datetime.now().isoformat()
            result.processing_time_ms = (
                asyncio.get_event_loop().time() - start_time
            ) * 1000
            await self.metadata_store.save(result)
            raise ProcessingError(f"Failed to process {filename}: {str(e)}") from e
        
        return result
    
    async def batch_process(
        self,
        files: List[Tuple[bytes, str]],
        progress_callback: Optional[Callable[[ProcessingResult], None]] = None,
        continue_on_error: bool = True
    ) -> List[ProcessingResult]:
        """
        Process multiple files with progress tracking.
        
        Args:
            files: List of (file_bytes, filename) tuples
            progress_callback: Optional callback for each completion
            continue_on_error: Whether to continue if single file fails
        
        Returns:
            List of ProcessingResult (failed results have status=FAILED)
        """
        results = []
        
        async def process_single(file_bytes: bytes, filename: str):
            try:
                result = await self.process_file(file_bytes, filename)
                if progress_callback:
                    try:
                        progress_callback(result)
                    except Exception as e:
                        logger.warning(f"Progress callback error: {e}")
                return result
            except Exception as e:
                logger.error(f"Batch processing error for {filename}: {e}")
                if not continue_on_error:
                    raise
                # Return error result
                return self._create_error_result(
                    self._generate_id(file_bytes, filename),
                    filename,
                    hashlib.sha256(file_bytes).hexdigest()[:16],
                    len(file_bytes),
                    str(e),
                    asyncio.get_event_loop().time()
                )
        
        # Process with limited concurrency
        semaphore = asyncio.Semaphore(3)  # Max 3 concurrent
        
        async def bounded_process(file_bytes, filename):
            async with semaphore:
                return await process_single(file_bytes, filename)
        
        tasks = [bounded_process(fb, fn) for fb, fn in files]
        results = await asyncio.gather(*tasks)
        
        return results
    
    async def reprocess_file(
        self,
        file_id: str,
        custom_prompt: Optional[str] = None
    ) -> ProcessingResult:
        """
        Re-process an existing file with new parameters.
        """
        # Retrieve original
        original = await self.metadata_store.get(file_id)
        if not original:
            raise ValueError(f"File {file_id} not found")
        
        if not original.storage_path or not os.path.exists(original.storage_path):
            raise ValueError(f"Original file not available for reprocessing")
        
        # Read original bytes
        loop = asyncio.get_event_loop()
        with open(original.storage_path, 'rb') as f:
            file_bytes = await loop.run_in_executor(None, f.read)
        
        # Re-process
        return await self.process_file(
            file_bytes,
            original.filename,
            custom_prompt=custom_prompt
        )
    
    async def _analyze_pages(
        self,
        pages: List[bytes],
        custom_prompt: Optional[str]
    ) -> List[str]:
        """Analyze multiple pages with AI"""
        descriptions = []
        
        for i, page_bytes in enumerate(pages):
            # Adjust prompt for subsequent pages
            page_prompt = custom_prompt
            if i > 0:
                page_prompt = (
                    custom_prompt or 
                    "Continue analyzing this document page. "
                    "Focus on totals, signatures, or additional details."
                )
            
            async with self.semaphore:
                try:
                    vision_result = await self.vision_provider.describe_image(
                        page_bytes,
                        page_prompt
                    )
                    descriptions.append(f"Page {i+1}:\n{vision_result['description']}")
                except Exception as e:
                    logger.error(f"Page {i+1} analysis failed: {e}")
                    descriptions.append(f"Page {i+1}: [Analysis failed - {str(e)}]")
        
        return descriptions
    
    def _generate_id(self, content: bytes, filename: str) -> str:
        """Generate unique file ID"""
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
        """Create result object for error cases"""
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
            model_used=self.vision_provider.get_model_name()
        )
    
    def _apply_metadata_override(
        self,
        metadata: ExtractedMetadata,
        override: Dict
    ):
        """Apply manual metadata overrides"""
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
        """Return list of supported file extensions"""
        return self.processor_registry.list_supported_types()


class ProcessingError(Exception):
    """Custom exception for processing failures"""
    pass
