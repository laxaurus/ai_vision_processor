"""
Configuration Management
========================
Environment-based configuration with validation.
"""

import os
from dataclasses import dataclass, field
from typing import Optional, List
from pathlib import Path


@dataclass
class AIConfig:
    """AI Provider configuration"""
    provider: str = "mock"  # mock, qwen, openai, local
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: str = "qwen-vl-plus"
    max_concurrent: int = 3
    timeout: int = 60
    
    @classmethod
    def from_env(cls) -> "AIConfig":
        return cls(
            provider=os.getenv("AI_PROVIDER", "mock"),
            api_key=os.getenv("QWEN_API_KEY") or os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("QWEN_BASE_URL"),
            model=os.getenv("AI_MODEL", "qwen-vl-plus"),
            max_concurrent=int(os.getenv("AI_MAX_CONCURRENT", "3")),
            timeout=int(os.getenv("AI_TIMEOUT", "60"))
        )


@dataclass
class StorageConfig:
    """Storage configuration"""
    db_path: str = "data/documents.db"
    storage_path: str = "storage"
    max_file_size: int = 100 * 1024 * 1024  # 100MB
    
    @classmethod
    def from_env(cls) -> "StorageConfig":
        return cls(
            db_path=os.getenv("DB_PATH", "data/documents.db"),
            storage_path=os.getenv("STORAGE_PATH", "storage"),
            max_file_size=int(os.getenv("MAX_FILE_SIZE", str(100 * 1024 * 1024)))
        )


@dataclass
class APIConfig:
    """API Server configuration"""
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    enable_docs: bool = True
    
    @classmethod
    def from_env(cls) -> "APIConfig":
        cors = os.getenv("CORS_ORIGINS", "*")
        return cls(
            host=os.getenv("API_HOST", "0.0.0.0"),
            port=int(os.getenv("API_PORT", "8000")),
            reload=os.getenv("API_RELOAD", "false").lower() == "true",
            cors_origins=cors.split(",") if cors != "*" else ["*"],
            enable_docs=os.getenv("API_DOCS", "true").lower() == "true"
        )


@dataclass
class WorkflowConfig:
    """Workflow automation configuration"""
    elasticsearch_url: Optional[str] = None
    elasticsearch_index: str = "documents"
    webhook_url: Optional[str] = None
    reminder_webhook: Optional[str] = None
    
    @classmethod
    def from_env(cls) -> "WorkflowConfig":
        return cls(
            elasticsearch_url=os.getenv("ELASTICSEARCH_URL"),
            elasticsearch_index=os.getenv("ELASTICSEARCH_INDEX", "documents"),
            webhook_url=os.getenv("WEBHOOK_URL"),
            reminder_webhook=os.getenv("REMINDER_WEBHOOK")
        )


@dataclass
class AppConfig:
    """Application configuration"""
    ai: AIConfig = field(default_factory=AIConfig.from_env)
    storage: StorageConfig = field(default_factory=StorageConfig.from_env)
    api: APIConfig = field(default_factory=APIConfig.from_env)
    workflow: WorkflowConfig = field(default_factory=WorkflowConfig.from_env)
    log_level: str = "INFO"
    
    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            ai=AIConfig.from_env(),
            storage=StorageConfig.from_env(),
            api=APIConfig.from_env(),
            workflow=WorkflowConfig.from_env(),
            log_level=os.getenv("LOG_LEVEL", "INFO")
        )
    
    def validate(self) -> bool:
        """Validate configuration"""
        if self.ai.provider in ("qwen", "openai") and not self.ai.api_key:
            raise ValueError(f"API key required for provider: {self.ai.provider}")
        
        # Ensure directories exist
        Path(self.storage.db_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.storage.storage_path).mkdir(parents=True, exist_ok=True)
        
        return True
