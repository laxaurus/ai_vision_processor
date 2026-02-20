"""
FastAPI Server
==============
REST API for document processing with automatic documentation.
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
    create_provider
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
    """FastAPI application factory and manager"""
    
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
            
            ## Supported AI Providers
            * **Ollama** (Local): llava, bakllava, moondream - https://ollama.ai
            * **Qwen-VL** (Cloud): Alibaba Cloud DashScope
            * **GPT-4V** (Cloud): OpenAI Vision
            * **Mock** (Testing): No API costs, simulated responses
            
            ## Features
            * **Document Classification**: Automatically categorize invoices, receipts, statements, etc.
            * **Data Extraction**: Extract dates, amounts, vendor names, invoice numbers
            * **Smart Filing**: Automatic organization by document type and date
            * **Search**: Full-text search across all processed documents
            
            ## Supported Formats
            * Images: JPG, PNG, GIF, TIFF, WebP
            * Documents: PDF (multi-page support)
            """,
            version="1.0.0",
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
            description="Upload an image or PDF for AI analysis and metadata extraction"
        )
        async def process_document(
            background_tasks: BackgroundTasks,
            file: UploadFile = File(..., description="Image or PDF file to process"),
            request: Optional[str] = Form(
                None, 
                description="JSON string of ProcessingRequest options"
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
            
            # Process
            try:
                result = await app.state.engine.process_file(
                    file_bytes=content,
                    filename=file.filename,
                    mime_type=file.content_type,
                    custom_prompt=proc_request.custom_prompt,
                    metadata_override={'tags': proc_request.tags} if proc_request.tags else None
                )
                
                return ProcessingResponse(
                    success=result.status.value == 'completed',
                    file_id=result.file_id,
                    status=result.status.value,
                    document_type=result.structured_metadata.document_type.value,
                    summary=result.structured_metadata.summary,
                    entities={
                        "vendor": result.structured_metadata.vendor_name,
                        "amounts": result.structured_metadata.amounts,
                        "dates": result.structured_metadata.dates,
                        "invoice_number": result.structured_metadata.invoice_number,
                        "payment_status": result.structured_metadata.payment_status
                    },
                    storage_path=result.storage_path,
                    processing_time_ms=round(result.processing_time_ms, 2),
                    page_count=result.page_count,
                    error=result.error_message
                )
                
            except ProcessingError as e:
                logger.error(f"Processing error: {e}")
                raise HTTPException(status_code=500, detail=str(e))
            except Exception as e:
                logger.exception("Unexpected error during processing")
                raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")
        
        @app.post(
            "/batch",
            summary="Process multiple documents",
            description="Upload multiple files for batch processing"
        )
        async def batch_process(
            files: List[UploadFile] = File(..., description="Multiple files to process"),
            parallel: bool = Query(True, description="Process in parallel")
        ):
            if len(files) > 20:
                raise HTTPException(status_code=400, detail="Maximum 20 files per batch")
            
            file_tuples = []
            for file in files:
                content = await file.read()
                file_tuples.append((content, file.filename))
            
            try:
                results = await app.state.engine.batch_process(file_tuples)
                
                return {
                    "processed": len(results),
                    "successful": sum(1 for r in results if r.status.value == 'completed'),
                    "failed": sum(1 for r in results if r.status.value == 'failed'),
                    "results": [
                        {
                            "file_id": r.file_id,
                            "filename": r.filename,
                            "status": r.status.value,
                            "document_type": r.structured_metadata.document_type.value,
                            "summary": r.structured_metadata.summary[:100] if r.structured_metadata.summary else None
                        }
                        for r in results
                    ]
                }
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @app.get(
            "/document/{file_id}",
            summary="Get document metadata",
            description="Retrieve full processing results including extracted metadata"
        )
        async def get_document(file_id: str):
            result = await app.state.engine.metadata_store.get(file_id)
            if not result:
                raise HTTPException(status_code=404, detail="Document not found")
            return result.to_dict()
        
        @app.post(
            "/search",
            response_model=SearchResponse,
            summary="Search documents",
            description="Search by metadata fields and content"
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
                return SearchResponse(
                    count=len(results),
                    documents=[r.to_dict() for r in results]
                )
            except Exception as e:
                logger.error(f"Search error: {e}")
                raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
        
        @app.get(
            "/documents",
            summary="List recent documents",
            description="Get recently processed documents with pagination"
        )
        async def list_documents(
            limit: int = Query(20, ge=1, le=100),
            offset: int = Query(0, ge=0),
            status: Optional[str] = None
        ):
            query = {'limit': limit, 'offset': offset}
            if status:
                query['status'] = status
            
            results = await app.state.engine.metadata_store.search(query)
            return {
                "count": len(results),
                "documents": [r.to_dict() for r in results]
            }
        
        @app.get(
            "/types",
            response_model=DocumentTypeStats,
            summary="Document type statistics",
            description="Get counts of documents by type"
        )
        async def get_document_types():
            # Aggregate query
            store = app.state.engine.metadata_store
            if isinstance(store, SQLiteMetadataStore):
                import sqlite3
                with sqlite3.connect(store.db_path) as conn:
                    stats = conn.execute("""
                        SELECT json_extract(structured_metadata, '$.document_type') as type,
                               COUNT(*) as count
                        FROM documents
                        WHERE status = 'completed'
                        GROUP BY type
                    """).fetchall()
                    
                    total_by_status = conn.execute("""
                        SELECT status, COUNT(*) as count
                        FROM documents
                        GROUP BY status
                    """).fetchall()
                
                return DocumentTypeStats(
                    types=[t.value for t in __import__('ai_vision_processor.core.models', fromlist=['DocumentType']).DocumentType],
                    statistics={row[0]: row[1] for row in stats if row[0]}
                )
            else:
                # Fallback for other stores
                return DocumentTypeStats(
                    types=[],
                    statistics={}
                )
        
        @app.delete(
            "/document/{file_id}",
            summary="Delete document",
            description="Remove document metadata and optionally the file"
        )
        async def delete_document(
            file_id: str,
            delete_file: bool = Query(False, description="Also delete the stored file")
        ):
            result = await app.state.engine.metadata_store.get(file_id)
            if not result:
                raise HTTPException(status_code=404, detail="Document not found")
            
            # Delete file if requested
            if delete_file and result.storage_path:
                await app.state.engine.file_storage.delete(result.storage_path)
            
            # Delete metadata
            success = await app.state.engine.metadata_store.delete(file_id)
            
            return {"deleted": success, "file_id": file_id}
        
        @app.get(
            "/health",
            summary="Health check",
            description="Check API and AI model availability"
        )
        async def health_check():
            provider_info = {
                "name": app.state.engine.vision_provider.get_model_name(),
                "type": type(app.state.engine.vision_provider).__name__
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
                "version": "1.0.0",
                "supported_formats": app.state.engine.get_supported_formats()
            }
        
        @app.get(
            "/ollama/models",
            summary="List Ollama models",
            description="List available models in Ollama (only when using Ollama provider)",
            include_in_schema=False
        )
        async def list_ollama_models():
            if not isinstance(app.state.engine.vision_provider, OllamaProvider):
                raise HTTPException(
                    status_code=400, 
                    detail="Ollama provider not in use"
                )
            
            models = await app.state.engine.vision_provider.list_models()
            return {
                "models": models,
                "vision_capable": app.state.engine.vision_provider.VISION_MODELS
            }
        
        @app.get(
            "/",
            include_in_schema=False
        )
        async def root():
            return {
                "message": "AI Vision Document Processor API",
                "docs": "/docs",
                "health": "/health"
            }
    
    def _create_default_engine(self) -> DocumentProcessingEngine:
        """Create engine from environment variables"""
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
            file_storage=file_storage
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
