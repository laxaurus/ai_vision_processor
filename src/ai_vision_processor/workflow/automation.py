"""
Workflow Automation
===================
Post-processing workflows for:
- Elasticsearch indexing
- Reminder creation
- Webhook notifications
- Email alerts
"""

import json
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Callable, List, Optional
from datetime import datetime

from ai_vision_processor.core.models import ProcessingResult, DocumentType

logger = logging.getLogger(__name__)


class WorkflowHandler(ABC):
    """Abstract workflow handler"""
    
    @abstractmethod
    async def handle(self, result: ProcessingResult) -> bool:
        """Process the document result"""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Handler identifier"""
        pass


class ElasticsearchIndexer(WorkflowHandler):
    """Index documents in Elasticsearch for advanced search"""
    
    def __init__(
        self,
        host: str = "localhost:9200",
        index: str = "documents",
        username: Optional[str] = None,
        password: Optional[str] = None
    ):
        self.host = host
        self.index = index
        self.auth = (username, password) if username and password else None
        self._client = None
    
    def get_name(self) -> str:
        return "elasticsearch"
    
    async def handle(self, result: ProcessingResult) -> bool:
        """Index document in Elasticsearch"""
        try:
            from elasticsearch import AsyncElasticsearch
            
            if self._client is None:
                self._client = AsyncElasticsearch(
                    [self.host],
                    basic_auth=self.auth
                )
            
            doc = self._create_document(result)
            
            await self._client.index(
                index=self.index,
                id=result.file_id,
                document=doc
            )
            
            logger.info(f"Indexed document {result.file_id} in Elasticsearch")
            return True
            
        except Exception as e:
            logger.error(f"Elasticsearch indexing failed: {e}")
            return False
    
    def _create_document(self, result: ProcessingResult) -> Dict:
        """Convert result to Elasticsearch document"""
        metadata = result.structured_metadata
        
        return {
            "file_id": result.file_id,
            "filename": result.filename,
            "content": result.raw_description,
            "document_type": metadata.document_type.value,
            "vendor_name": metadata.vendor_name,
            "amounts": metadata.amounts,
            "dates": metadata.dates,
            "tags": metadata.tags,
            "categories": metadata.categories,
            "created_at": result.created_at,
            "suggest": {
                "input": [
                    metadata.vendor_name or "",
                    result.filename,
                    *metadata.tags
                ]
            }
        }


class ReminderCreator(WorkflowHandler):
    """Create reminders/calendar events for time-sensitive documents"""
    
    def __init__(
        self,
        calendar_api: Optional[Any] = None,
        webhook_url: Optional[str] = None
    ):
        self.calendar_api = calendar_api
        self.webhook_url = webhook_url
    
    def get_name(self) -> str:
        return "reminder"
    
    async def handle(self, result: ProcessingResult) -> bool:
        """Create reminder if document has due date"""
        metadata = result.structured_metadata
        
        # Only for invoices and statements with due dates
        if metadata.document_type not in [DocumentType.INVOICE, DocumentType.STATEMENT]:
            return False
        
        if not metadata.due_date and not metadata.reminder_date:
            return False
        
        try:
            reminder_text = self._create_reminder_text(result)
            
            if self.calendar_api:
                await self._create_calendar_event(result, reminder_text)
            
            if self.webhook_url:
                await self._send_webhook(result, reminder_text)
            
            logger.info(f"Created reminder for {result.file_id}")
            return True
            
        except Exception as e:
            logger.error(f"Reminder creation failed: {e}")
            return False
    
    def _create_reminder_text(self, result: ProcessingResult) -> str:
        """Generate reminder description"""
        m = result.structured_metadata
        parts = ["Document Reminder:"]
        
        if m.vendor_name:
            parts.append(f"Vendor: {m.vendor_name}")
        if m.invoice_number:
            parts.append(f"Invoice: {m.invoice_number}")
        if m.amounts:
            parts.append(f"Amount: ${max(m.amounts):.2f}")
        if m.due_date:
            parts.append(f"Due: {m.due_date}")
        
        return "\n".join(parts)
    
    async def _create_calendar_event(self, result: ProcessingResult, text: str):
        """Create calendar event (placeholder)"""
        # Implement with Google Calendar API, Outlook, etc.
        pass
    
    async def _send_webhook(self, result: ProcessingResult, text: str):
        """Send reminder to webhook"""
        import aiohttp
        
        payload = {
            "type": "reminder",
            "file_id": result.file_id,
            "message": text,
            "due_date": result.structured_metadata.due_date,
            "timestamp": datetime.now().isoformat()
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(self.webhook_url, json=payload) as resp:
                return resp.status == 200


class WebhookNotifier(WorkflowHandler):
    """Send webhook notifications for all processed documents"""
    
    def __init__(
        self,
        webhook_url: str,
        events: List[str] = None,
        headers: Optional[Dict] = None
    ):
        self.webhook_url = webhook_url
        self.events = events or ["completed"]
        self.headers = headers or {}
    
    def get_name(self) -> str:
        return "webhook"
    
    async def handle(self, result: ProcessingResult) -> bool:
        """Send webhook notification"""
        if result.status.value not in self.events:
            return True  # Skip but don't fail
        
        try:
            import aiohttp
            
            payload = {
                "event": "document_processed",
                "timestamp": datetime.now().isoformat(),
                "data": result.to_dict()
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.webhook_url,
                    json=payload,
                    headers=self.headers
                ) as resp:
                    success = resp.status in (200, 201, 204)
                    if success:
                        logger.info(f"Webhook sent for {result.file_id}")
                    else:
                        logger.warning(f"Webhook returned {resp.status}")
                    return success
                    
        except Exception as e:
            logger.error(f"Webhook failed: {e}")
            return False


class WorkflowEngine:
    """
    Orchestrates multiple workflow handlers.
    Executes all registered handlers for each processed document.
    """
    
    def __init__(self):
        self.handlers: List[WorkflowHandler] = []
    
    def register(self, handler: WorkflowHandler):
        """Add a workflow handler"""
        self.handlers.append(handler)
        logger.info(f"Registered workflow handler: {handler.get_name()}")
    
    def register_function(
        self, 
        name: str, 
        func: Callable[[ProcessingResult], Any]
    ):
        """Register a simple function as handler"""
        class FunctionHandler(WorkflowHandler):
            def get_name(self):
                return name
            async def handle(self, result):
                try:
                    await func(result)
                    return True
                except:
                    return False
        
        self.register(FunctionHandler())
    
    async def process(self, result: ProcessingResult):
        """Execute all handlers for a result"""
        if not self.handlers:
            return
        
        logger.info(f"Running workflows for {result.file_id}")
        
        for handler in self.handlers:
            try:
                success = await handler.handle(result)
                if not success:
                    logger.warning(f"Handler {handler.get_name()} failed for {result.file_id}")
            except Exception as e:
                logger.error(f"Handler {handler.get_name()} error: {e}")
    
    def create_elastic_handler(self, **kwargs) -> ElasticsearchIndexer:
        """Factory method for Elasticsearch handler"""
        return ElasticsearchIndexer(**kwargs)
    
    def create_reminder_handler(self, **kwargs) -> ReminderCreator:
        """Factory method for reminder handler"""
        return ReminderCreator(**kwargs)
    
    def create_webhook_handler(self, **kwargs) -> WebhookNotifier:
        """Factory method for webhook handler"""
        return WebhookNotifier(**kwargs)
