"""
AI Vision Providers
===================
Strategy pattern implementation for different Vision-Language Models.
Supports Qwen-VL, GPT-4V, Ollama (local), and mock providers.
"""

import os
import base64
import asyncio
import aiohttp
import json
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
import logging

logger = logging.getLogger(__name__)


class VisionProvider(ABC):
    """Abstract base class for vision-language model providers"""
    
    @abstractmethod
    async def describe_image(
        self, 
        image_bytes: bytes, 
        prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """Send image to LLM and get description"""
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        """Return model identifier"""
        pass
    
    def get_default_prompt(self) -> str:
        """Default analysis prompt"""
        return """
        Analyze this document image carefully. Provide:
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
        
        Return as structured JSON if possible.
        """


class OllamaProvider(VisionProvider):
    """
    Ollama local API provider for vision models.
    Supports models like llava, bakllava, moondream, etc.
    
    Requires Ollama running locally: https://ollama.ai
    Install vision models: ollama pull llava  (or bakllava, etc.)
    """
    
    DEFAULT_PROMPT = """Analyze this document image in detail. Identify:
- Document type (invoice, receipt, statement, contract, ID, form, handwritten, general)
- Key information (vendor, dates, amounts, invoice numbers)
- Payment status and due dates
- Action items or reminders needed
- Suggested tags and categories

Format the response clearly with headers for each section."""
    
    VISION_MODELS = [
        "llava", "llava-phi3", "llava-llama3", "llava-mistral",
        "bakllava", "moondream", "llava-v1.6", "llava-v1.5"
    ]
    
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llava",
        timeout: int = 120
    ):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.timeout = timeout
        self.api_url = f"{self.base_url}/api/generate"
        
        logger.info(f"Initialized OllamaProvider with model: {model} at {base_url}")
    
    def get_model_name(self) -> str:
        return f"ollama-{self.model}"
    
    async def describe_image(
        self, 
        image_bytes: bytes, 
        prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """Send image to Ollama vision model"""
        final_prompt = prompt or self.DEFAULT_PROMPT
        
        # Convert image to base64
        image_b64 = base64.b64encode(image_bytes).decode('utf-8')
        
        # Ollama API payload
        payload = {
            "model": self.model,
            "prompt": final_prompt,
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
                async with session.post(
                    self.api_url,
                    json=payload
                ) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        raise Exception(f"Ollama API Error {response.status}: {error_text}")
                    
                    result = await response.json()
                    
                    # Ollama returns response in 'response' field
                    description = result.get('response', '')
                    
                    # Extract usage info if available
                    usage = {
                        "prompt_tokens": result.get('prompt_eval_count', 0),
                        "completion_tokens": result.get('eval_count', 0),
                        "total_tokens": result.get('prompt_eval_count', 0) + result.get('eval_count', 0)
                    }
                    
                    return {
                        "description": description,
                        "model": self.model,
                        "usage": usage,
                        "raw_response": result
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
    Supports both cloud and on-premise deployments.
    """
    
    DEFAULT_PROMPT = """Analyze this document image in detail. Identify:
- Document type (invoice, receipt, statement, contract, ID, form, handwritten, general)
- Key information (vendor, dates, amounts, invoice numbers)
- Payment status and due dates
- Action items or reminders needed
- Suggested tags and categories

Format the response clearly with headers for each section."""
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        base_url: str = "https://dashscope.aliyuncs.com/api/v1",
        model: str = "qwen-vl-plus"
    ):
        self.api_key = api_key or os.getenv("QWEN_API_KEY")
        if not self.api_key:
            raise ValueError("Qwen API key required. Set QWEN_API_KEY environment variable.")
        
        self.base_url = base_url.rstrip('/')
        self.model = model
        
        # Support both DashScope and OpenAI-compatible formats
        if "dashscope" in base_url:
            self.endpoint = f"{self.base_url}/services/aigc/multimodal-generation/generation"
            self.is_dashscope = True
        else:
            self.endpoint = f"{self.base_url}/chat/completions"
            self.is_dashscope = False
        
        logger.info(f"Initialized QwenVLProvider with model: {model}")
    
    def get_model_name(self) -> str:
        return f"qwen-vl-{self.model}"
    
    async def describe_image(
        self, 
        image_bytes: bytes, 
        prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """Send image to Qwen-VL for analysis"""
        final_prompt = prompt or self.DEFAULT_PROMPT
        image_b64 = base64.b64encode(image_bytes).decode('utf-8')
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        if self.is_dashscope:
            # DashScope native format
            payload = {
                "model": self.model,
                "input": {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"image": f"data:image/jpeg;base64,{image_b64}"},
                                {"text": final_prompt}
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
            # OpenAI-compatible format
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": final_prompt},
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
                    
                    # Parse response based on format
                    if self.is_dashscope:
                        content = result['output']['choices'][0]['message']['content']
                    else:
                        content = result['choices'][0]['message']['content']
                    
                    return {
                        "description": content,
                        "model": self.model,
                        "usage": result.get('usage', {}),
                        "raw_response": result
                    }
                    
            except asyncio.TimeoutError:
                raise Exception("Request timeout - AI service took too long to respond")
            except Exception as e:
                logger.error(f"Qwen API error: {str(e)}")
                raise


class OpenAIGPT4VProvider(VisionProvider):
    """OpenAI GPT-4 Vision provider"""
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        model: str = "gpt-4-vision-preview"
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required")
        
        self.model = model
        self.endpoint = "https://api.openai.com/v1/chat/completions"
        logger.info(f"Initialized OpenAI provider with model: {model}")
    
    def get_model_name(self) -> str:
        return self.model
    
    async def describe_image(
        self, 
        image_bytes: bytes, 
        prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """Send image to GPT-4 Vision"""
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
                        {
                            "type": "text", 
                            "text": prompt or self.get_default_prompt()
                        },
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
                return {
                    "description": result['choices'][0]['message']['content'],
                    "model": self.model,
                    "usage": result.get('usage', {})
                }


class LocalQwenProvider(VisionProvider):
    """
    Local Qwen-VL deployment using transformers.
    Requires: pip install transformers torch accelerate
    """
    
    def __init__(self, model_path: str = "Qwen/Qwen-VL-Chat"):
        self.model_path = model_path
        self._model = None
        self._tokenizer = None
        self._device = None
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
        prompt: Optional[str] = None
    ) -> Dict[str, Any]:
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
            
            return {
                "description": response,
                "model": self.model_path,
                "usage": {}
            }
        finally:
            os.unlink(tmp_path)


class MockVisionProvider(VisionProvider):
    """Mock provider for testing without API costs"""
    
    def __init__(self, delay: float = 0.5):
        self.delay = delay
    
    def get_model_name(self) -> str:
        return "mock-vision-provider"
    
    async def describe_image(
        self, 
        image_bytes: bytes, 
        prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        await asyncio.sleep(self.delay)
        
        # Simulate realistic invoice response
        return {
            "description": '''
            DOCUMENT TYPE: Invoice
            VENDOR: TechCorp Solutions Ltd
            INVOICE NUMBER: INV-2024-001234
            DATE: January 15, 2024
            DUE DATE: February 15, 2024
            TOTAL AMOUNT: $1,250.00
            CURRENCY: USD
            
            LINE ITEMS:
            - Software License (Annual): $1,000.00
            - Support Package: $250.00
            
            PAYMENT STATUS: Unpaid
            PAYMENT TERMS: Net 30
            
            SUGGESTED CATEGORIES: #software #licensing #b2b #expenses
            ACTION ITEMS: 
            1. Verify budget approval
            2. Schedule payment before due date
            3. File in Q1-2024 vendor expenses
            
            REMINDER: Set payment reminder for February 10, 2024
            ''',
            "model": "mock",
            "usage": {"prompt_tokens": 100, "completion_tokens": 150}
        }


# Factory function for easy provider creation
def create_provider(
    provider_type: Optional[str] = None,
    **kwargs
) -> VisionProvider:
    """
    Factory function to create appropriate provider from config.
    
    Args:
        provider_type: 'ollama', 'qwen', 'openai', 'local', 'mock'
        **kwargs: Provider-specific configuration
    """
    provider_type = (provider_type or os.getenv("AI_PROVIDER", "mock")).lower()
    
    if provider_type == "ollama":
        return OllamaProvider(
            base_url=kwargs.get('base_url', os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")),
            model=kwargs.get('model', os.getenv("OLLAMA_MODEL", "llava")),
            timeout=int(kwargs.get('timeout', os.getenv("OLLAMA_TIMEOUT", "120")))
        )
    elif provider_type == "qwen":
        return QwenVLProvider(
            api_key=kwargs.get('api_key', os.getenv("QWEN_API_KEY")),
            base_url=kwargs.get('base_url', os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/api/v1")),
            model=kwargs.get('model', os.getenv("QWEN_MODEL", "qwen-vl-plus"))
        )
    elif provider_type == "openai":
        return OpenAIGPT4VProvider(
            api_key=kwargs.get('api_key', os.getenv("OPENAI_API_KEY")),
            model=kwargs.get('model', os.getenv("OPENAI_MODEL", "gpt-4-vision-preview"))
        )
    elif provider_type == "local":
        return LocalQwenProvider(
            model_path=kwargs.get('model_path', os.getenv("LOCAL_MODEL_PATH", "Qwen/Qwen-VL-Chat"))
        )
    else:
        return MockVisionProvider()
