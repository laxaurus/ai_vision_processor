"""
FastAPI Server
==============
REST API for document processing with discovery mode support.
"""

import os
import sys
import json
import logging
from contextlib import asynccontextmanager
from typing import Optional, List
from pathlib import Path

# Add src to path if running directly
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent.resolve()
    src_path = project_root / "src"
    sys.path.insert(0, str(src_path))

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Form, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn

from ai_vision_processor.core.engine import DocumentProcessingEngine, ProcessingError
from ai_vision_processor.core.providers import (
    VisionProvider, 
    QwenVLProvider, 
    OpenAIGPT4VProvider,
    OllamaProvider,
    MockVisionProvider,
    create_provider,
    ExtractionMode
)
from ai_vision_processor.core.models import (
    ProcessingRequest, 
    ProcessingResponse,
    SearchRequest,
    SearchResponse,
    DocumentTypeStats
)
from ai_vision_processor.storage.metadata_store import SQLiteMetadataStore, MetadataStore
from ai_vision_processor.storage.file_store import FileStorage

logger = logging.getLogger(__name__)


class APIServer:
    """FastAPI application factory and manager with discovery mode support"""
    
    def __init__(
        self,
        engine: Optional[DocumentProcessingEngine] = None,
        enable_cors: bool = True,
        max_upload_size: int = 100 * 1024 * 1024  # 100MB
    ):
        self.engine = engine
        self.enable_cors = enable_cors
        self.max_upload_size = max_upload_size
        self.app = self._create_app()
    
    def _create_app(self) -> FastAPI:
        """Create and configure FastAPI application"""
        
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            """Startup and shutdown events"""
            # Startup
            logger.info("Starting up API server...")
            if self.engine is None:
                # Auto-initialize with environment config
                self.engine = self._create_default_engine()
                app.state.engine = self.engine
            else:
                app.state.engine = self.engine
            
            # Check Ollama availability if using Ollama
            if isinstance(app.state.engine.vision_provider, OllamaProvider):
                available = await OllamaProvider.check_availability(
                    app.state.engine.vision_provider.base_url
                )
                if not available:
                    logger.warning("Ollama server not detected! Make sure Ollama is running.")
                else:
                    logger.info("Ollama server connected successfully")
            
            yield
            
            # Shutdown
            logger.info("Shutting down API server...")
        
        app = FastAPI(
            title="AI Vision Document Processor",
            description="""
            Process images and PDFs with AI-powered content recognition.
            
            ## NEW: Discovery Mode
            The API now supports three extraction modes:
            
            * **structured** - Traditional field-based extraction
            * **generic** - Open-ended description without field constraints
            * **discovery** - Two-stage extraction: generic analysis → structured extraction
            
            Discovery mode provides the best of both approaches by first analyzing the document
            to identify its type, then extracting relevant fields based on the detected type.
            
            ## Supported AI Providers
            * **Ollama** (Local): llava, bakllava, moondream - https://ollama.ai
            * **Qwen-VL** (Cloud): Alibaba Cloud DashScope
            * **GPT-4V** (Cloud): OpenAI Vision
            * **Mock** (Testing): No API costs, simulated responses
            
            ## Features
            * **Document Classification**: Automatic categorization with confidence scores
            * **Discovery Extraction**: Two-stage analysis for better accuracy
            * **Data Extraction**: Extract dates, amounts, vendor names, invoice numbers
            * **Smart Filing**: Automatic organization by document type and date
            * **Full-Text Search**: SQLite with FTS5 for fast content search
            * **Batch Processing**: Handle multiple files with concurrent processing
            
            ## Supported Formats
            * Images: JPG, PNG, GIF, TIFF, WebP
            * Documents: PDF (multi-page support)
            """,
            version="2.0.0",
            lifespan=lifespan
        )
        
        # CORS
        if self.enable_cors:
            app.add_middleware(
                CORSMiddleware,
                allow_origins=["*"],
                allow_credentials=True,
                allow_methods=["*"],
                allow_headers=["*"],
            )
        
        # Mount storage for file access (if needed)
        if self.engine and hasattr(self.engine, 'file_storage'):
            storage_path = self.engine.file_storage.base_path
            app.mount("/files", StaticFiles(directory=storage_path), name="files")
        
        self._register_routes(app)
        return app
    
    def _register_routes(self, app: FastAPI):
        """Register all API endpoints"""
        
        @app.post(
            "/process",
            response_model=ProcessingResponse,
            summary="Process a single document",
            description="""
            Upload an image or PDF for AI analysis and metadata extraction.
            
            Use the **mode** parameter to control extraction strategy:
            - `discovery` (default): Two-stage extraction for best accuracy
            - `structured`: Traditional field-based extraction
            - `generic`: Open-ended description
            """
        )
        async def process_document(
            background_tasks: BackgroundTasks,
            file: UploadFile = File(..., description="Image or PDF file to process"),
            request: Optional[str] = Form(
                None, 
                description="JSON string of ProcessingRequest options"
            ),
            mode: str = Query(
                "discovery",
                description="Extraction mode: discovery, structured, or generic",
                enum=["discovery", "structured", "generic"]
            )
        ):
            # Validate file size
            content = await file.read()
            if len(content) > self.max_upload_size:
                raise HTTPException(
                    status_code=413, 
                    detail=f"File too large. Max size: {self.max_upload_size // 1024 // 1024}MB"
                )
            
            # Parse request options
            proc_request = ProcessingRequest()
            if request:
                try:
                    proc_request = ProcessingRequest(**json.loads(request))
                except json.JSONDecodeError:
                    raise HTTPException(status_code=400, detail="Invalid JSON in request field")
            
            # Parse extraction mode
            try:
                extraction_mode = ExtractionMode(mode.lower())
            except ValueError:
                raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")
            
            # Process
            try:
                result = await app.state.engine.process_file(
                    file_bytes=content,
                    filename=file.filename,
                    mime_type=file.content_type,
                    custom_prompt=proc_request.custom_prompt,
                    metadata_override={'tags': proc_request.tags} if proc_request.tags else None,
                    extraction_mode=extraction_mode
                )
                
                # Build response with discovery info if available
                response_data = {
                    "success": result.status.value == 'completed',
                    "file_id": result.file_id,
                    "status": result.status.value,
                    "document_type": result.structured_metadata.document_type.value,
                    "summary": result.structured_metadata.summary,
                    "entities": {
                        "vendor": result.structured_metadata.vendor_name,
                        "amounts": result.structured_metadata.amounts,
                        "dates": result.structured_metadata.dates,
                        "invoice_number": result.structured_metadata.invoice_number,
                        "payment_status": result.structured_metadata.payment_status
                    },
                    "storage_path": result.storage_path,
                    "processing_time_ms": round(result.processing_time_ms, 2),
                    "page_count": result.page_count,
                    "extraction_mode": result.extraction_mode,
                    "raw_description": result.raw_description,
                    "error": result.error_message
                }
                
                # Include discovery metadata if available
                if result.discovery_info:
                    response_data["discovery"] = {
                        "detected_type": result.discovery_info.get("detected_type"),
                        "confidence": result.discovery_info.get("confidence"),
                        "raw_analysis": result.discovery_info.get("raw_analysis", "")[:500] + "..."
                    }
                
                # Include structured data if available
                if result.structured_data:
                    response_data["structured_data"] = result.structured_data
                
                return ProcessingResponse(**response_data)
                
            except ProcessingError as e:
                logger.error(f"Processing error: {e}")
                raise HTTPException(status_code=500, detail=str(e))
            except Exception as e:
                logger.exception("Unexpected error during processing")
                raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")
        
        @app.post(
            "/batch",
            summary="Process multiple documents",
            description="Upload multiple files for batch processing with configurable extraction mode"
        )
        async def batch_process(
            files: List[UploadFile] = File(..., description="Multiple files to process"),
            parallel: bool = Query(True, description="Process in parallel"),
            mode: str = Query(
                "discovery",
                description="Extraction mode for all files",
                enum=["discovery", "structured", "generic"]
            )
        ):
            if len(files) > 20:
                raise HTTPException(status_code=400, detail="Maximum 20 files per batch")
            
            try:
                extraction_mode = ExtractionMode(mode.lower())
            except ValueError:
                raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")
            
            file_tuples = []
            for file in files:
                content = await file.read()
                file_tuples.append((content, file.filename))
            
            try:
                results = await app.state.engine.batch_process(
                    file_tuples, 
                    extraction_mode=extraction_mode
                )
                
                return {
                    "processed": len(results),
                    "successful": sum(1 for r in results if r.status.value == 'completed'),
                    "failed": sum(1 for r in results if r.status.value == 'failed'),
                    "extraction_mode": mode,
                    "results": [
                        {
                            "file_id": r.file_id,
                            "filename": r.filename,
                            "status": r.status.value,
                            "document_type": r.structured_metadata.document_type.value,
                            "summary": r.structured_metadata.summary[:100] if r.structured_metadata.summary else None,
                            "raw_description": r.raw_description[:200] if r.raw_description else None,
                            "discovery_type": r.discovery_info.get("detected_type") if r.discovery_info else None
                        }
                        for r in results
                    ]
                }
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @app.post(
            "/discover",
            summary="Discovery mode analysis",
            description="""
            Perform two-stage discovery analysis on a document.
            
            This endpoint explicitly runs discovery mode (generic analysis → structured extraction)
            and returns both the raw discovery analysis and the structured extraction results.
            """
        )
        async def discover_document(
            file: UploadFile = File(..., description="Document to analyze"),
            include_raw: bool = Query(False, description="Include full raw discovery text")
        ):
            content = await file.read()
            if len(content) > self.max_upload_size:
                raise HTTPException(status_code=413, detail="File too large")
            
            try:
                result = await app.state.engine.process_file(
                    file_bytes=content,
                    filename=file.filename,
                    mime_type=file.content_type,
                    extraction_mode=ExtractionMode.DISCOVERY
                )
                
                response = {
                    "file_id": result.file_id,
                    "filename": result.filename,
                    "status": result.status.value,
                    "processing_time_ms": round(result.processing_time_ms, 2),
                    "discovery": result.discovery_info,
                    "structured_data": result.structured_data,
                    "extracted_metadata": result.structured_metadata.to_dict() if result.structured_metadata else None
                }
                
                if include_raw and result.discovery_info:
                    response["discovery"]["raw_analysis"] = result.discovery_info.get("raw_analysis", "")
                
                return response
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @app.get(
            "/document/{file_id}",
            summary="Get document metadata",
            description="Retrieve full processing results including discovery info if available"
        )
        async def get_document(file_id: str):
            result = await app.state.engine.metadata_store.get(file_id)
            if not result:
                raise HTTPException(status_code=404, detail="Document not found")
            
            data = result.to_dict()
            
            # Include discovery metadata if present
            if hasattr(result, 'discovery_info') and result.discovery_info:
                data['discovery'] = result.discovery_info
            if hasattr(result, 'structured_data') and result.structured_data:
                data['structured_data'] = result.structured_data
            if hasattr(result, 'extraction_mode'):
                data['extraction_mode'] = result.extraction_mode
            
            return data
        
        @app.post(
            "/search",
            response_model=SearchResponse,
            summary="Search documents",
            description="Search by metadata fields, content, and discovery-detected types"
        )
        async def search_documents(request: SearchRequest):
            query = {}
            
            if request.document_type:
                query['document_type'] = request.document_type
            if request.vendor_name:
                query['vendor_name'] = request.vendor_name
            if request.date_from:
                query['date_from'] = request.date_from
            if request.date_to:
                query['date_to'] = request.date_to
            if request.tags:
                query['tags'] = request.tags
            if request.query:
                query['text'] = request.query
            
            query['limit'] = request.limit
            
            try:
                results = await app.state.engine.metadata_store.search(query)
                
                # Enhance results with discovery metadata if available
                documents = []
                for r in results:
                    doc = r.to_dict()
                    if hasattr(r, 'discovery_info') and r.discovery_info:
                        doc['discovery_type'] = r.discovery_info.get('detected_type')
                        doc['discovery_confidence'] = r.discovery_info.get('confidence')
                    documents.append(doc)
                
                return SearchResponse(
                    count=len(results),
                    documents=documents
                )
            except Exception as e:
                logger.error(f"Search error: {e}")
                raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
        
        @app.get(
            "/health",
            summary="Health check",
            description="Check API and AI model availability with current extraction mode"
        )
        async def health_check():
            provider_info = {
                "name": app.state.engine.vision_provider.get_model_name(),
                "type": type(app.state.engine.vision_provider).__name__,
                "default_mode": app.state.engine.default_extraction_mode.value
            }
            
            # Check Ollama connectivity if applicable
            if isinstance(app.state.engine.vision_provider, OllamaProvider):
                is_available = await OllamaProvider.check_availability(
                    app.state.engine.vision_provider.base_url
                )
                provider_info["available"] = is_available
            
            return {
                "status": "healthy",
                "provider": provider_info,
                "version": "2.0.0",
                "supported_formats": app.state.engine.get_supported_formats(),
                "extraction_modes": ["discovery", "structured", "generic"],
                "features": ["discovery_mode", "dynamic_extraction", "document_profiles"]
            }
        
        @app.get(
            "/document-types",
            summary="List document type profiles",
            description="Get all supported document types and their extraction fields"
        )
        async def list_document_types():
            from ai_vision_processor.core.providers import DOCUMENT_PROFILES
            
            profiles = {}
            for key, profile in DOCUMENT_PROFILES.items():
                profiles[key] = {
                    "name": profile.name,
                    "description": profile.description,
                    "key_fields": profile.key_fields,
                    "optional_fields": profile.optional_fields
                }
            
            return {
                "document_types": profiles,
                "count": len(profiles)
            }
        
        @app.get(
            "/",
            include_in_schema=False
        )
        async def root():
            return {
                "message": "AI Vision Document Processor API v2.0",
                "features": ["discovery_mode", "structured_extraction", "generic_analysis"],
                "docs": "/docs",
                "health": "/health",
                "document_types": "/document-types"
            }
    
    def _create_default_engine(self) -> DocumentProcessingEngine:
        """Create engine from environment variables"""
        # Parse extraction mode from environment
        mode_str = os.getenv("EXTRACTION_MODE", "discovery").lower()
        try:
            extraction_mode = ExtractionMode(mode_str)
        except ValueError:
            extraction_mode = ExtractionMode.DISCOVERY
        
        # Use factory function for cleaner provider creation
        try:
            provider = create_provider()
        except ValueError as e:
            logger.error(f"Failed to create provider: {e}")
            logger.warning("Falling back to mock provider")
            provider = MockVisionProvider()
        
        # Storage
        db_path = os.getenv("DB_PATH", "data/documents.db")
        store = SQLiteMetadataStore(db_path)
        
        # File storage
        storage_path = os.getenv("STORAGE_PATH", "storage")
        file_storage = FileStorage(storage_path)
        
        return DocumentProcessingEngine(
            vision_provider=provider,
            metadata_store=store,
            file_storage=file_storage,
            default_extraction_mode=extraction_mode
        )
    
    def run(self, host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
        """Run the server"""
        uvicorn.run(
            self.app,
            host=host,
            port=port,
            reload=reload,
            log_level="info"
        )


def create_app(
    engine: Optional[DocumentProcessingEngine] = None,
    **kwargs
) -> FastAPI:
    """Factory function for creating FastAPI app (for uvicorn)"""
    server = APIServer(engine=engine, **kwargs)
    return server.app


if __name__ == "__main__":
    # Direct execution for development
    server = APIServer()
    server.run()
