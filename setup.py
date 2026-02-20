"""
Setup configuration for ai-vision-processor
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="ai-vision-processor",
    version="1.0.0",
    author="AI Vision Processor Team",
    description="AI-powered document processing with Vision-Language Models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/ai-vision-processor",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        "local": ["transformers>=4.35.0", "torch>=2.1.0", "accelerate>=0.24.0"],
        "elastic": ["elasticsearch>=8.11.0"],
        "dev": ["pytest>=7.4.0", "pytest-asyncio>=0.21.0", "httpx>=0.25.0", "black", "flake8"],
    },
    entry_points={
        "console_scripts": [
            "ai-vision=ai_vision_processor.cli:main",
        ],
    },
)
