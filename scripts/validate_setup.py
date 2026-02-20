#!/usr/bin/env python3
"""
Setup validation script
Checks that all dependencies are installed and configuration is valid
"""

import sys
import importlib
from pathlib import Path


def check_python_version():
    """Check Python version >= 3.9"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print(f"❌ Python 3.9+ required, found {version.major}.{version.minor}")
        return False
    print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    return True


def check_dependencies():
    """Check required packages"""
    required = [
        'fastapi',
        'uvicorn',
        'PIL',
        'fitz',  # PyMuPDF
        'aiohttp',
        'pydantic',
    ]
    
    all_ok = True
    for package in required:
        try:
            if package == 'fitz':
                importlib.import_module('fitz')
            elif package == 'PIL':
                importlib.import_module('PIL')
            else:
                importlib.import_module(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"❌ {package} not installed")
            all_ok = False
    
    return all_ok


def check_directories():
    """Check required directories exist"""
    dirs = ['data', 'storage', 'logs']
    base = Path(__file__).parent.parent
    
    all_ok = True
    for dir_name in dirs:
        path = base / dir_name
        if path.exists():
            print(f"✓ {dir_name}/ directory exists")
        else:
            print(f"⚠ {dir_name}/ directory missing (will be created)")
            path.mkdir(exist_ok=True)
    
    return all_ok


def check_env_file():
    """Check environment configuration"""
    base = Path(__file__).parent.parent
    env_file = base / '.env'
    example_file = base / '.env.example'
    
    if env_file.exists():
        print("✓ .env file found")
        
        # Check content
        content = env_file.read_text()
        if 'your-' in content or 'changeme' in content:
            print("⚠ .env contains placeholder values - please update with real API keys")
            return False
        return True
    else:
        print(f"❌ .env file not found")
        if example_file.exists():
            print(f"  Copy {example_file} to {env_file} and configure")
        return False


def main():
    print("AI Vision Document Processor - Setup Validation")
    print("=" * 50)
    print()
    
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Directories", check_directories),
        ("Configuration", check_env_file),
    ]
    
    results = []
    for name, check_func in checks:
        print(f"\n{name}:")
        print("-" * 30)
        results.append(check_func())
    
    print("\n" + "=" * 50)
    if all(results):
        print("✓ All checks passed! Ready to run.")
        print("\nStart the server with:")
        print("  python -m ai_vision_processor.api.server")
        return 0
    else:
        print("❌ Some checks failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
