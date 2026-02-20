"""
Document Processors
===================
Handle different file formats (PDF, images) and convert to AI-processable format.
"""

import io
import asyncio
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, BinaryIO
from PIL import Image
import fitz  # PyMuPDF
import logging

logger = logging.getLogger(__name__)


class DocumentProcessor(ABC):
    """Abstract document processor"""
    
    @abstractmethod
    async def process(self, file_bytes: bytes, filename: str) -> List[bytes]:
        """
        Convert document to list of image bytes (one per page).
        Returns list of JPEG-encoded bytes.
        """
        pass
    
    @abstractmethod
    def get_supported_extensions(self) -> List[str]:
        """Return list of supported file extensions"""
        pass
    
    def validate_file(self, filename: str) -> bool:
        """Check if file extension is supported"""
        ext = Path(filename).suffix.lower()
        return ext in self.get_supported_extensions()


class ImageProcessor(DocumentProcessor):
    """
    Process standard image formats.
    Optimizes images for AI processing (resize, format conversion).
    """
    
    SUPPORTED_FORMATS = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp']
    MAX_DIMENSION = 2048  # Max width or height for AI models
    JPEG_QUALITY = 95
    
    def get_supported_extensions(self) -> List[str]:
        return self.SUPPORTED_FORMATS
    
    async def process(self, file_bytes: bytes, filename: str) -> List[bytes]:
        """
        Normalize image for AI processing.
        Returns list with single image bytes.
        """
        try:
            # Run PIL operations in thread pool
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None, 
                self._process_sync, 
                file_bytes
            )
        except Exception as e:
            logger.error(f"Image processing failed: {e}")
            raise ValueError(f"Invalid or corrupted image file: {str(e)}")
    
    def _process_sync(self, file_bytes: bytes) -> List[bytes]:
        """Synchronous image processing"""
        image = Image.open(io.BytesIO(file_bytes))
        
        # Convert to RGB if necessary (remove alpha, palette)
        if image.mode in ('RGBA', 'P', 'LA', 'L'):
            # Create white background for transparency
            background = Image.new('RGB', image.size, (255, 255, 255))
            if image.mode == 'P':
                image = image.convert('RGBA')
            if image.mode in ('RGBA', 'LA'):
                background.paste(image, mask=image.split()[-1])
                image = background
            else:
                image = image.convert('RGB')
        elif image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize if too large (preserve aspect ratio)
        width, height = image.size
        if width > self.MAX_DIMENSION or height > self.MAX_DIMENSION:
            ratio = self.MAX_DIMENSION / max(width, height)
            new_size = (int(width * ratio), int(height * ratio))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
            logger.debug(f"Resized image from {width}x{height} to {new_size}")
        
        # Save to bytes
        output = io.BytesIO()
        image.save(output, format='JPEG', quality=self.JPEG_QUALITY, optimize=True)
        output.seek(0)
        
        processed_bytes = output.getvalue()
        logger.info(f"Processed image: {len(file_bytes)} -> {len(processed_bytes)} bytes")
        
        return [processed_bytes]


class PDFProcessor(DocumentProcessor):
    """
    Process PDF documents.
    Renders pages to images for AI analysis.
    """
    
    SUPPORTED_FORMATS = ['.pdf']
    DPI = 200  # Resolution for rendering
    MAX_PAGES = 10  # Limit pages to process (prevent huge PDFs)
    
    def get_supported_extensions(self) -> List[str]:
        return self.SUPPORTED_FORMATS
    
    async def process(self, file_bytes: bytes, filename: str) -> List[bytes]:
        """Convert PDF pages to images"""
        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None,
                self._process_sync,
                file_bytes,
                filename
            )
        except Exception as e:
            logger.error(f"PDF processing failed: {e}")
            raise ValueError(f"Invalid or corrupted PDF file: {str(e)}")
    
    def _process_sync(self, file_bytes: bytes, filename: str) -> List[bytes]:
        """Synchronous PDF processing"""
        pages = []
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        
        total_pages = len(doc)
        pages_to_process = min(total_pages, self.MAX_PAGES)
        
        if total_pages > self.MAX_PAGES:
            logger.warning(f"PDF has {total_pages} pages, processing first {self.MAX_PAGES}")
        
        for page_num in range(pages_to_process):
            page = doc.load_page(page_num)
            
            # Render at specified DPI
            mat = fitz.Matrix(self.DPI/72, self.DPI/72)
            pix = page.get_pixmap(matrix=mat)
            
            # Convert to PIL Image
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            
            # Save to bytes
            output = io.BytesIO()
            img.save(output, format='JPEG', quality=95, optimize=True)
            pages.append(output.getvalue())
            
            logger.debug(f"Processed PDF page {page_num + 1}/{pages_to_process}")
        
        doc.close()
        logger.info(f"Converted PDF '{filename}' to {len(pages)} images")
        
        return pages


class ProcessorRegistry:
    """Registry for document processors"""
    
    def __init__(self):
        self._processors: List[DocumentProcessor] = []
        self._register_defaults()
    
    def _register_defaults(self):
        """Register built-in processors"""
        self.register(ImageProcessor())
        self.register(PDFProcessor())
    
    def register(self, processor: DocumentProcessor):
        """Add a processor to registry"""
        self._processors.append(processor)
        logger.info(f"Registered processor: {processor.__class__.__name__}")
    
    def get_processor(self, filename: str) -> DocumentProcessor:
        """Find appropriate processor for file"""
        ext = Path(filename).suffix.lower()
        
        for processor in self._processors:
            if ext in processor.get_supported_extensions():
                return processor
        
        raise ValueError(f"No processor available for file type: {ext}")
    
    def list_supported_types(self) -> List[str]:
        """Get all supported extensions"""
        types = []
        for p in self._processors:
            types.extend(p.get_supported_extensions())
        return types
