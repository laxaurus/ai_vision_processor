#!/usr/bin/env python3
"""
Server startup script with proper path configuration.
Can be run directly without installing the package.
"""

import sys
import os
from pathlib import Path


# Add src to Python path
project_root = Path(__file__).parent.resolve()
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

# Now import and run
from src.ai_vision_processor.api.server import create_app, APIServer
import uvicorn

if __name__ == "__main__":
    # Check if we should use auto-reload
    reload = os.getenv("UVICORN_RELOAD", "false").lower() == "true"
    
    # Create app with proper configuration
    server = APIServer()
    app = server.app
    
    # Run with uvicorn
    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        reload=reload,
        log_level="info"
    )
