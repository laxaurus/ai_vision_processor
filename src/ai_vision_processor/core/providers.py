"""
AI Vision Providers - Complete Fixed Version
=============================================

All provider classes included with discovery mode support:
- OllamaProvider (local Ollama API)
- QwenVLProvider (Alibaba DashScope)
- OpenAIGPT4VProvider (OpenAI GPT-4 Vision)
- LocalQwenProvider (local Hugging Face transformers)
- MockVisionProvider (testing)

Fixes applied:
- _ensure_string() method to handle list responses
- Fixed _detect_document_type() for list inputs
- Better error handling in extract_with_discovery()
- All providers support ExtractionMode parameter
"""

import os
import base64
import asyncio
import aiohttp
import json
import imghdr
import re
from typing import Optional, Dict, Any, List, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

import logging

logger = logging.getLogger(__name__)


class ExtractionMode(Enum):
    """Extraction strategy modes"""
    STRUCTURED = "structured"
    GENERIC = "generic"
    DISCOVERY = "discovery"


@dataclass
class DocumentTypeProfile:
    """Profile for a specific document type with tailored extraction fields"""
    name: str
    description: str
    key_fields: List[str]
    optional_fields: List[str] = field(default_factory=list)
    validation_rules: Dict[str, Any] = field(default_factory=dict)
    
    def get_prompt(self) -> str:
        """Generate tailored prompt for this document type"""
        fields_text = "\\n".join([f"  - {field}" for field in self.key_fields])
        optional_text = ""
        if self.optional_fields:
            optional_text = "\\nOptional fields (include if present):\\n" + \
                "\\n".join([f"  - {field}" for field in self.optional_fields])
        
        return f"""Analyze this {self.name} document and extract the following information:

Required fields:
{fields_text}{optional_text}

Document type context: {self.description}

Return the results as structured JSON with these exact field names."""


# Document type profiles for structured extraction
DOCUMENT_PROFILES = {
    "invoice": DocumentTypeProfile(
        name="Invoice",
        description="A bill for goods or services requesting payment",
        key_fields=[
            "vendor_name", "invoice_number", "invoice_date", "due_date",
            "total_amount", "currency", "line_items", "payment_terms",
            "payment_status"
        ],
        optional_fields=["tax_amount", "discount", "purchase_order_number", "payment_method"],
        validation_rules={"total_amount": "numeric", "invoice_date": "date"}
    ),
    "receipt": DocumentTypeProfile(
        name="Receipt",
        description="Proof of payment for goods or services",
        key_fields=[
            "merchant_name", "transaction_date", "total_amount", "currency",
            "items_purchased", "payment_method", "receipt_number"
        ],
        optional_fields=["tax", "store_location", "cashier", "loyalty_points"],
        validation_rules={"total_amount": "numeric", "transaction_date": "date"}
    ),
    "statement": DocumentTypeProfile(
        name="Statement",
        description="Periodic summary of account activity (bank, credit card, etc.)",
        key_fields=[
            "institution_name", "statement_period_start", "statement_period_end",
            "account_number", "opening_balance", "closing_balance", "transactions"
        ],
        optional_fields=["interest_earned", "fees", "minimum_payment", "due_date"],
        validation_rules={"opening_balance": "numeric", "closing_balance": "numeric"}
    ),
    "contract": DocumentTypeProfile(
        name="Contract",
        description="Legal agreement between parties",
        key_fields=[
            "parties", "contract_date", "effective_date", "expiration_date",
            "contract_value", "key_terms", "termination_conditions"
        ],
        optional_fields=["governing_law", "signatures", "witnesses", "amendments"],
        validation_rules={"contract_date": "date"}
    ),
    "id_document": DocumentTypeProfile(
        name="ID Document",
        description="Identification document (passport, driver license, etc.)",
        key_fields=[
            "document_type", "document_number", "full_name", "date_of_birth",
            "issue_date", "expiry_date", "issuing_authority"
        ],
        optional_fields=["nationality", "address", "photo_present", "signature_present"],
        validation_rules={"date_of_birth": "date", "expiry_date": "date"}
    ),
    "form": DocumentTypeProfile(
        name="Form",
        description="Structured document with fields to fill",
        key_fields=[
            "form_type", "form_title", "fields_completed", "submission_date",
            "submitted_by", "approval_status"
        ],
        optional_fields=["form_id", "department", "contact_info", "attachments"],
        validation_rules={}
    ),
    "handwritten": DocumentTypeProfile(
        name="Handwritten Note",
        description="Handwritten text or notes",
        key_fields=[
            "author", "date_written", "content_summary", "key_points",
            "action_items", "sentiment"
        ],
        optional_fields=["recipient", "urgency", "topic_category"],
        validation_rules={}
    ),
    "general": DocumentTypeProfile(
        name="General Document",
        description="Document that doesn't fit other categories",
        key_fields=[
            "document_title", "author_creator", "creation_date",
            "main_topic", "key_points", "document_purpose"
        ],
        optional_fields=["recipient", "confidentiality", "page_count", "language"],
        validation_rules={}
    )
}


class VisionProvider(ABC):
    """Abstract base class for vision-language model providers"""
    
    # Discovery mode prompts
    GENERIC_DISCOVERY_PROMPT = """Analyze this document image comprehensively. Provide:

1. Document Type Assessment:
   - What type of document is this? (invoice, receipt, statement, contract, ID, form, handwritten note, or other)
   - How confident are you in this classification? (high/medium/low)
   - What visual cues led to this conclusion?

2. Content Overview:
   - What is the primary purpose of this document?
   - Who are the parties involved (sender, recipient, vendor, customer, etc.)?
   - What is the overall context?

3. Key Information Detected:
   - List all important data points you can see (dates, numbers, names, amounts, etc.)
   - Note the location/layout of key information
   - Highlight any unusual or noteworthy elements

4. Data Quality Assessment:
   - Is the document legible?
   - Are there any missing or unclear sections?
   - Is this a complete document or a partial view?

5. Suggested Categories/Tags:
   - What categories would help organize this document?
   - Any flags for urgency, importance, or follow-up needed?

Be thorough and descriptive. This is a discovery analysis to understand what structured data should be extracted next."""

    STRUCTURED_BASE_PROMPT = """Extract the following information from this document:

{fields}

Return your response as valid JSON with these exact field names. 
If a field is not present in the document, use null or an empty string.
Be precise and extract only what is explicitly shown in the document."""

    @abstractmethod
    async def describe_image(
        self, 
        image_bytes: bytes, 
        prompt: Optional[str] = None,
        mode: ExtractionMode = ExtractionMode.STRUCTURED
    ) -> Dict[str, Any]:
        """
        Send image to LLM and get description.
        
        Args:
            image_bytes: Raw image data
            prompt: Optional custom prompt (overrides default)
            mode: Extraction strategy - structured, generic, or discovery
        
        Returns:
            Dict with description (str), model info, usage stats, and extraction metadata
        """
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        """Return model identifier"""
        pass
    
    async def extract_with_discovery(
        self,
        image_bytes: bytes,
        custom_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Two-stage extraction: generic discovery → structured extraction.
        
        This method provides the best of both approaches:
        1. First pass: Generic analysis to understand document type and content
        2. Second pass: Targeted extraction based on detected document type
        
        Returns enriched result with both raw discovery and structured data.
        """
        logger.info("Starting discovery mode extraction (two-stage)")
        
        try:
            # Stage 1: Generic discovery
            stage1_result = await self.describe_image(
                image_bytes,
                prompt=self.GENERIC_DISCOVERY_PROMPT,
                mode=ExtractionMode.GENERIC
            )
            
            # FIX: Ensure description is a string, not a list
            discovery_text = self._ensure_string(stage1_result.get("description", ""))
            detected_type = self._detect_document_type(discovery_text)
            confidence = self._extract_confidence(discovery_text)
            
            logger.info(f"Discovery detected document type: {detected_type} (confidence: {confidence})")
            
            # Stage 2: Structured extraction based on detected type
            profile = DOCUMENT_PROFILES.get(detected_type, DOCUMENT_PROFILES["general"])
            structured_prompt = custom_prompt or profile.get_prompt()
            
            stage2_result = await self.describe_image(
                image_bytes,
                prompt=structured_prompt,
                mode=ExtractionMode.STRUCTURED
            )
            
            # FIX: Ensure description is a string
            stage2_description = self._ensure_string(stage2_result.get("description", ""))
            
            # Combine results
            combined_result = {
                "description": stage2_description,
                "model": stage2_result.get("model", self.get_model_name()),
                "usage": stage2_result.get("usage", {}),
                "raw_response": stage2_result.get("raw_response", {}),
                "extraction_mode": "discovery",
                "stages_completed": 2,
                "discovery": {
                    "raw_analysis": discovery_text,
                    "detected_type": detected_type,
                    "confidence": confidence,
                    "profile_used": profile.name
                }
            }
            
            # Try to parse structured JSON from stage 2
            try:
                structured_data = self._extract_json_from_text(stage2_description)
                combined_result["structured_data"] = structured_data
            except Exception as e:
                logger.warning(f"Could not parse structured JSON: {e}")
                combined_result["structured_data"] = None
            
            return combined_result
            
        except Exception as e:
            logger.error(f"Discovery extraction failed: {e}")
            # Return a valid result structure even on failure
            return {
                "description": f"Error during discovery: {str(e)}",
                "model": self.get_model_name(),
                "usage": {},
                "extraction_mode": "discovery",
                "stages_completed": 0,
                "discovery": {
                    "error": str(e),
                    "detected_type": "general",
                    "confidence": "low",
                    "profile_used": "General"
                },
                "structured_data": None
            }
    
    def _ensure_string(self, value: Any) -> str:
        """FIX: Ensure value is a string, converting list to string if necessary"""
        if isinstance(value, str):
            return value
        elif isinstance(value, list):
            # Join list items with newlines
            return "\\n".join(str(item) for item in value)
        elif value is None:
            return ""
        else:
            return str(value)
    
    def _detect_document_type(self, discovery_text: str) -> str:
        """Extract document type from discovery analysis"""
        # FIX: Ensure discovery_text is a string
        discovery_text = self._ensure_string(discovery_text)
        text_lower = discovery_text.lower()
        
        # Scoring system for document type detection
        scores = {
            "invoice": ["invoice", "bill", "payment due", "invoice number", "line items"],
            "receipt": ["receipt", "proof of purchase", "transaction", "cashier", "merchant"],
            "statement": ["statement", "account summary", "balance", "transactions", "period"],
            "contract": ["contract", "agreement", "terms and conditions", "party", "clause"],
            "id_document": ["passport", "driver license", "identification", "id card", "date of birth"],
            "form": ["form", "application", "fields", "fill out", "submission"],
            "handwritten": ["handwritten", "handwriting", "written note", "cursive", "personal note"]
        }
        
        type_scores = {}
        for doc_type, keywords in scores.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            if score > 0:
                type_scores[doc_type] = score
        
        if type_scores:
            return max(type_scores, key=type_scores.get)
        return "general"
    
    def _extract_confidence(self, discovery_text: str) -> str:
        """Extract confidence level from discovery text"""
        discovery_text = self._ensure_string(discovery_text)
        text_lower = discovery_text.lower()
        if "high confidence" in text_lower or "very confident" in text_lower:
            return "high"
        elif "low confidence" in text_lower or "uncertain" in text_lower or "unclear" in text_lower:
            return "low"
        return "medium"
    
    def _extract_json_from_text(self, text: str) -> Optional[Dict]:
        """Extract JSON object from text that may contain markdown or other content"""
        text = self._ensure_string(text)
        
        # Try to find JSON block
        json_match = re.search(r'```json\\s*(\\{.*?\\})\\s*```', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except:
                pass
        
        # Try to find any JSON object
        json_match = re.search(r'(\\{[\\s\\S]*?\\})', text)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except:
                pass
        
        # Try to parse entire text as JSON
        try:
            return json.loads(text)
        except:
            pass
        
        return None


class OllamaProvider(VisionProvider):
    """
    Ollama local API provider for vision models.
    Supports models like llava, bakllava, moondream, etc.
    """
    
    VISION_MODELS = [
        "llava", "llava-phi3", "llava-llama3", "llava-mistral",
        "bakllava", "moondream", "llava-v1.6", "llava-v1.5"
    ]
    
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llava",
        timeout: int = 120,
        default_mode: ExtractionMode = ExtractionMode.DISCOVERY
    ):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.timeout = timeout
        self.api_url = f"{self.base_url}/api/generate"
        self.default_mode = default_mode
        
        logger.info(f"Initialized OllamaProvider with model: {model}, default_mode: {default_mode.value}")
    
    def get_model_name(self) -> str:
        return f"ollama-{self.model}"
    
    async def describe_image(
        self, 
        image_bytes: bytes, 
        prompt: Optional[str] = None,
        mode: ExtractionMode = ExtractionMode.STRUCTURED
    ) -> Dict[str, Any]:
        """Send image to Ollama vision model with specified extraction mode."""
        if mode == ExtractionMode.DISCOVERY:
            return await self.extract_with_discovery(image_bytes, prompt)
        
        if mode == ExtractionMode.GENERIC:
            final_prompt = prompt or self.GENERIC_DISCOVERY_PROMPT
        else:
            final_prompt = prompt or self._get_structured_prompt()
        
        return await self._call_ollama(image_bytes, final_prompt)
    
    def _get_structured_prompt(self) -> str:
        """Get default structured prompt"""
        return """Analyze this document image in detail. Identify:
- Document type (invoice, receipt, statement, contract, ID, form, handwritten, general)
- Key information (vendor, dates, amounts, invoice numbers)
- Payment status and due dates
- Action items or reminders needed
- Suggested tags and categories

Format the response clearly with headers for each section."""
    
    async def _call_ollama(self, image_bytes: bytes, prompt: str) -> Dict[str, Any]:
        """Make actual API call to Ollama"""
        image_b64 = base64.b64encode(image_bytes).decode('utf-8')
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 2000
            }
        }
        
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(self.api_url, json=payload) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        raise Exception(f"Ollama API Error {response.status}: {error_text}")
                    
                    result = await response.json()
                    
                    # FIX: Ensure description is always a string
                    description = result.get('response', '')
                    if isinstance(description, list):
                        description = "\\n".join(str(d) for d in description)
                    
                    return {
                        "description": description,
                        "model": self.model,
                        "usage": {
                            "prompt_tokens": result.get('prompt_eval_count', 0),
                            "completion_tokens": result.get('eval_count', 0),
                            "total_tokens": result.get('prompt_eval_count', 0) + result.get('eval_count', 0)
                        },
                        "raw_response": result,
                        "extraction_mode": "standard"
                    }
                    
        except asyncio.TimeoutError:
            raise Exception(f"Ollama request timeout after {self.timeout}s. Is Ollama running?")
        except aiohttp.ClientConnectorError as e:
            raise Exception(f"Cannot connect to Ollama at {self.base_url}. Is it running? Error: {e}")
        except Exception as e:
            logger.error(f"Ollama API error: {e}")
            raise
    
    async def list_models(self) -> List[str]:
        """List available models in Ollama"""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{self.base_url}/api/tags") as response:
                    if response.status == 200:
                        data = await response.json()
                        return [m['name'] for m in data.get('models', [])]
                    return []
        except:
            return []
    
    def is_vision_capable(self) -> bool:
        """Check if current model is known to support vision"""
        return any(vm in self.model.lower() for vm in self.VISION_MODELS)
    
    @classmethod
    async def check_availability(cls, base_url: str = "http://localhost:11434") -> bool:
        """Check if Ollama is running"""
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
                async with session.get(f"{base_url}/api/tags") as response:
                    return response.status == 200
        except:
            return False


class QwenVLProvider(VisionProvider):
    """
    Qwen-VL model provider via DashScope API or OpenAI-compatible endpoints.
    Supports both cloud and on-premise deployments with discovery mode.
    """
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        base_url: str = "https://dashscope-intl.aliyuncs.com/api/v1",
        model: str = "qwen-vl-plus",
        default_mode: ExtractionMode = ExtractionMode.DISCOVERY
    ):
        self.api_key = api_key or os.getenv("QWEN_API_KEY")
        if not self.api_key:
            raise ValueError("Qwen API key required. Set QWEN_API_KEY environment variable.")
        
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.default_mode = default_mode
        
        # Support both DashScope and OpenAI-compatible formats
        if "dashscope" in base_url:
            self.endpoint = f"{self.base_url}/services/aigc/multimodal-generation/generation"
            self.is_dashscope = True
        else:
            self.endpoint = f"{self.base_url}/chat/completions"
            self.is_dashscope = False
        
        logger.info(f"Initialized QwenVLProvider with model: {model}, default_mode: {default_mode.value}")
    
    def get_model_name(self) -> str:
        return f"qwen-vl-{self.model}"
    
    async def describe_image(
        self, 
        image_bytes: bytes, 
        prompt: Optional[str] = None,
        mode: ExtractionMode = ExtractionMode.STRUCTURED
    ) -> Dict[str, Any]:
        """Send image to Qwen-VL for analysis with mode support"""
        if mode == ExtractionMode.DISCOVERY:
            return await self.extract_with_discovery(image_bytes, prompt)
        
        if mode == ExtractionMode.GENERIC:
            final_prompt = prompt or self.GENERIC_DISCOVERY_PROMPT
        else:
            final_prompt = prompt or self._get_structured_prompt()
        
        return await self._call_qwen(image_bytes, final_prompt)
    
    def _get_structured_prompt(self) -> str:
        """Get default structured prompt for Qwen"""
        return """Analyze this document image in detail. Identify:
- Document type (invoice, receipt, statement, contract, ID, form, handwritten, general)
- Key information (vendor, dates, amounts, invoice numbers)
- Payment status and due dates
- Action items or reminders needed
- Suggested tags and categories

Format the response clearly with headers for each section."""
    
    async def _call_qwen(self, image_bytes: bytes, prompt: str) -> Dict[str, Any]:
        """Make actual API call to Qwen"""
        image_b64 = base64.b64encode(image_bytes).decode('utf-8')
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        if self.is_dashscope:
            payload = {
                "model": self.model,
                "input": {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"image": f"data:image/png;base64,{image_b64}"},
                                {"text": prompt}
                            ]
                        }
                    ]
                },
                "parameters": {
                    "max_tokens": 2000,
                    "temperature": 0.2
                }
            }
        else:
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_b64}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": 2000,
                "temperature": 0.2
            }
        
        timeout = aiohttp.ClientTimeout(total=60, connect=10)
        
        async with aiohttp.ClientSession(timeout=timeout) as session:
            try:
                async with session.post(
                    self.endpoint,
                    headers=headers,
                    json=payload
                ) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        raise Exception(f"API Error {response.status}: {error_text}")
                    
                    result = await response.json()
                    
                    if self.is_dashscope:
                        content = result['output']['choices'][0]['message']['content']
                    else:
                        content = result['choices'][0]['message']['content']
                    
                    # FIX: Ensure content is a string
                    if isinstance(content, list):
                        content = "\\n".join(str(c) for c in content)
                    
                    return {
                        "description": content,
                        "model": self.model,
                        "usage": result.get('usage', {}),
                        "raw_response": result,
                        "extraction_mode": "standard"
                    }
                    
            except asyncio.TimeoutError:
                raise Exception("Request timeout - AI service took too long to respond")
            except Exception as e:
                logger.error(f"Qwen API error: {str(e)}")
                raise


class OpenAIGPT4VProvider(VisionProvider):
    """OpenAI GPT-4 Vision provider with discovery mode support"""
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        model: str = "gpt-4-vision-preview",
        default_mode: ExtractionMode = ExtractionMode.DISCOVERY
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required")
        
        self.model = model
        self.endpoint = "https://api.openai.com/v1/chat/completions"
        self.default_mode = default_mode
        logger.info(f"Initialized OpenAI provider with model: {model}, default_mode: {default_mode.value}")
    
    def get_model_name(self) -> str:
        return self.model
    
    async def describe_image(
        self, 
        image_bytes: bytes, 
        prompt: Optional[str] = None,
        mode: ExtractionMode = ExtractionMode.STRUCTURED
    ) -> Dict[str, Any]:
        """Send image to GPT-4 Vision with mode support"""
        if mode == ExtractionMode.DISCOVERY:
            return await self.extract_with_discovery(image_bytes, prompt)
        
        if mode == ExtractionMode.GENERIC:
            final_prompt = prompt or self.GENERIC_DISCOVERY_PROMPT
        else:
            final_prompt = prompt or self._get_structured_prompt()
        
        return await self._call_openai(image_bytes, final_prompt)
    
    def _get_structured_prompt(self) -> str:
        return """Analyze this document image carefully. Provide:
1. Document type (invoice, receipt, statement, contract, ID, form, handwritten note, or general)
2. Key entities (names, organizations, addresses, phone numbers, emails)
3. All dates mentioned
4. All monetary amounts with currency
5. Vendor/company name if present
6. Invoice or reference numbers
7. Payment status if visible
8. Brief summary of content
9. Any action items or reminders needed
10. Suggested filing categories

Return as structured JSON if possible."""
    
    async def _call_openai(self, image_bytes: bytes, prompt: str) -> Dict[str, Any]:
        """Make actual API call to OpenAI"""
        image_b64 = base64.b64encode(image_bytes).decode('utf-8')
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_b64}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ],
            "max_tokens": 2000,
            "temperature": 0.2
        }
        
        timeout = aiohttp.ClientTimeout(total=60, connect=10)
        
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                self.endpoint,
                headers=headers,
                json=payload
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(f"OpenAI API Error {response.status}: {error_text}")
                
                result = await response.json()
                content = result['choices'][0]['message']['content']
                
                # FIX: Ensure content is a string
                if isinstance(content, list):
                    content = "\\n".join(str(c) for c in content)
                
                return {
                    "description": content,
                    "model": self.model,
                    "usage": result.get('usage', {}),
                    "extraction_mode": "standard"
                }


class LocalQwenProvider(VisionProvider):
    """
    Local Qwen-VL deployment using transformers.
    Requires: pip install transformers torch accelerate
    """
    
    def __init__(self, model_path: str = "Qwen/Qwen-VL-Chat", default_mode: ExtractionMode = ExtractionMode.DISCOVERY):
        self.model_path = model_path
        self._model = None
        self._tokenizer = None
        self._device = None
        self.default_mode = default_mode
        logger.info(f"Initialized local Qwen provider: {model_path}")
    
    def get_model_name(self) -> str:
        return f"local-{self.model_path.replace('/', '-')}"
    
    def _load_model(self):
        """Lazy load model"""
        if self._model is None:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                
                logger.info("Loading local Qwen-VL model... This may take a minute.")
                
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_path,
                    trust_remote_code=True
                )
                
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    device_map="auto",
                    trust_remote_code=True,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
                ).eval()
                
                self._device = next(self._model.parameters()).device
                logger.info(f"Model loaded on {self._device}")
                
            except ImportError:
                raise ImportError(
                    "Local model requires: pip install transformers torch accelerate"
                )
        
        return self._model, self._tokenizer
    
    async def describe_image(
        self, 
        image_bytes: bytes, 
        prompt: Optional[str] = None,
        mode: ExtractionMode = ExtractionMode.STRUCTURED
    ) -> Dict[str, Any]:
        if mode == ExtractionMode.DISCOVERY:
            return await self.extract_with_discovery(image_bytes, prompt)
        
        # Run in thread pool to not block
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, 
            self._sync_describe, 
            image_bytes, 
            prompt
        )
    
    def _sync_describe(self, image_bytes: bytes, prompt: Optional[str]) -> Dict[str, Any]:
        import tempfile
        import torch
        
        model, tokenizer = self._load_model()
        
        # Save to temp file (Qwen requires file path)
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name
        
        try:
            default_prompt = "Describe this document in detail, including type, key information, dates, and amounts."
            query = tokenizer.from_list_format([
                {'image': tmp_path},
                {'text': prompt or default_prompt},
            ])
            
            with torch.no_grad():
                response, history = model.chat(
                    tokenizer, 
                    query=query, 
                    history=None
                )
            
            # FIX: Ensure response is a string
            if isinstance(response, list):
                response = "\\n".join(str(r) for r in response)
            
            return {
                "description": response,
                "model": self.model_path,
                "usage": {},
                "extraction_mode": "standard"
            }
        finally:
            os.unlink(tmp_path)


class MockVisionProvider(VisionProvider):
    """Mock provider for testing without API costs - supports discovery mode simulation"""
    
    def __init__(self, delay: float = 0.5, default_mode: ExtractionMode = ExtractionMode.DISCOVERY):
        self.delay = delay
        self.default_mode = default_mode
    
    def get_model_name(self) -> str:
        return "mock-vision-provider"
    
    async def describe_image(
        self, 
        image_bytes: bytes, 
        prompt: Optional[str] = None,
        mode: ExtractionMode = ExtractionMode.STRUCTURED
    ) -> Dict[str, Any]:
        """Simulate vision analysis with mode support"""
        await asyncio.sleep(self.delay)
        
        if mode == ExtractionMode.DISCOVERY:
            return await self.extract_with_discovery(image_bytes, prompt)
        
        if mode == ExtractionMode.GENERIC:
            return self._generic_response()
        else:
            return self._structured_response()
    
    def _generic_response(self) -> Dict[str, Any]:
        """Simulate generic discovery response"""
        return {
            "description": """
Document Type Assessment:
- Type: Invoice (high confidence)
- Visual cues: Company letterhead, line items table, total amount section, payment terms

Content Overview:
- Purpose: Request for payment for software services
- Parties: TechCorp Solutions Ltd (vendor), Client Company (customer)
- Context: B2B software licensing transaction

Key Information Detected:
- Invoice Number: INV-2024-001234
- Date: January 15, 2024
- Due Date: February 15, 2024
- Total: $1,250.00 USD
- Line items: Software License ($1,000), Support Package ($250)
- Payment terms: Net 30

Data Quality: Complete and legible

Suggested Categories: #software #licensing #b2b #expenses #q1-2024
            """,
            "model": "mock",
            "usage": {"prompt_tokens": 100, "completion_tokens": 150},
            "extraction_mode": "generic"
        }
    
    def _structured_response(self) -> Dict[str, Any]:
        """Simulate structured extraction response"""
        return {
            "description": json.dumps({
                "vendor_name": "TechCorp Solutions Ltd",
                "invoice_number": "INV-2024-001234",
                "invoice_date": "2024-01-15",
                "due_date": "2024-02-15",
                "total_amount": 1250.00,
                "currency": "USD",
                "line_items": [
                    {"description": "Software License (Annual)", "amount": 1000.00},
                    {"description": "Support Package", "amount": 250.00}
                ],
                "payment_terms": "Net 30",
                "payment_status": "Unpaid"
            }, indent=2),
            "model": "mock",
            "usage": {"prompt_tokens": 100, "completion_tokens": 150},
            "extraction_mode": "structured"
        }


# Factory function for easy provider creation
def create_provider(
    provider_type: Optional[str] = None,
    mode: str = "discovery",
    **kwargs
) -> VisionProvider:
    """
    Factory function to create appropriate provider from config.
    
    Args:
        provider_type: 'ollama', 'qwen', 'openai', 'local', 'mock'
        mode: 'discovery', 'generic', 'structured' - extraction strategy
        **kwargs: Provider-specific configuration
    
    Returns:
        Configured VisionProvider instance
    """
    provider_type = (provider_type or os.getenv("AI_PROVIDER", "mock")).lower()
    
    # Parse extraction mode
    try:
        extraction_mode = ExtractionMode(mode.lower())
    except ValueError:
        extraction_mode = ExtractionMode.DISCOVERY
        logger.warning(f"Unknown mode '{mode}', defaulting to discovery")
    
    logger.info(f"Creating provider: {provider_type} with mode: {extraction_mode.value}")
    
    if provider_type == "ollama":
        return OllamaProvider(
            base_url=kwargs.get('base_url', os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")),
            model=kwargs.get('model', os.getenv("OLLAMA_MODEL", "llava")),
            timeout=int(kwargs.get('timeout', os.getenv("OLLAMA_TIMEOUT", "120"))),
            default_mode=extraction_mode
        )
    elif provider_type == "qwen":
        return QwenVLProvider(
            api_key=kwargs.get('api_key', os.getenv("QWEN_API_KEY")),
            base_url=kwargs.get('base_url', os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/api/v1")),
            model=kwargs.get('model', os.getenv("QWEN_MODEL", "qwen-vl-plus")),
            default_mode=extraction_mode
        )
    elif provider_type == "openai":
        return OpenAIGPT4VProvider(
            api_key=kwargs.get('api_key', os.getenv("OPENAI_API_KEY")),
            model=kwargs.get('model', os.getenv("OPENAI_MODEL", "gpt-4-vision-preview")),
            default_mode=extraction_mode
        )
    elif provider_type == "local":
        return LocalQwenProvider(
            model_path=kwargs.get('model_path', os.getenv("LOCAL_MODEL_PATH", "Qwen/Qwen-VL-Chat")),
            default_mode=extraction_mode
        )
    else:
        return MockVisionProvider(
            delay=kwargs.get('delay', 0.5),
            default_mode=extraction_mode
        )