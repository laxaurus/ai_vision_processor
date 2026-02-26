#!/usr/bin/env python3
"""
Standalone test script for Qwen-VL on Alibaba Cloud (DashScope)

Usage:
    python test_qwen_vl.py "your text prompt here" /path/to/image.jpg

Environment:
    Set QWEN_API_KEY environment variable with your DashScope API key
"""

import os
import sys
import base64
import argparse
import asyncio
import aiohttp
from pathlib import Path


async def test_qwen_vl(prompt: str, image_path: str, api_key: str = None) -> dict:
    """
    Test Qwen-VL API with provided prompt and image

    Args:
        prompt: Text prompt for the model
        image_path: Path to image file
        api_key: DashScope API key (optional, defaults to env var)

    Returns:
        Response dictionary from API
    """
    # Get API key from parameter or environment
    api_key = api_key or os.getenv("QWEN_API_KEY")
    if not api_key:
        raise ValueError("QWEN_API_KEY environment variable not set")

    # Validate image file exists
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    # Read and encode image
    with open(img_path, 'rb') as f:
        image_bytes = f.read()
    image_b64 = base64.b64encode(image_bytes).decode('utf-8')

    # Determine image format based on file extension
    ext = img_path.suffix.lower()
    if ext in ['.jpg', '.jpeg']:
        image_format = 'image/jpeg'
    elif ext == '.png':
        image_format = 'image/png'
    elif ext in ['.webp', '.gif']:
        image_format = f'image/{ext[1:]}'  # Remove the dot
    else:
        # Default to jpeg for unknown formats
        image_format = 'image/jpeg'

    # Prepare request
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # Create payload for DashScope API
    payload = {
        "model": "qwen-vl-plus",
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"image": f"data:{image_format};base64,{image_b64}"}, 
                        #{"image": f"{image_format};base64,{image_b64}"},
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

    endpoint = "https://dashscope-intl.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
    timeout = aiohttp.ClientTimeout(total=60, connect=10)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(
            endpoint,
            headers=headers,
            json=payload
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"API Error {response.status}: {error_text}")

            result = await response.json()
            return result


def main():
    parser = argparse.ArgumentParser(description="Test Qwen-VL on Alibaba Cloud")
    parser.add_argument("prompt", help="Text prompt for the model")
    parser.add_argument("image_path", help="Path to image file")
    parser.add_argument("--api-key", help="DashScope API key (defaults to QWEN_API_KEY env var)")

    args = parser.parse_args()

    if not os.getenv("QWEN_API_KEY") and not args.api_key:
        print("Error: Either set QWEN_API_KEY environment variable or provide --api-key argument")
        sys.exit(1)

    try:
        # Run async function
        result = asyncio.run(test_qwen_vl(args.prompt, args.image_path, args.api_key))

        # Print response
        print("=" * 50)
        print("Qwen-VL Response:")
        print("=" * 50)

        # Extract and print the actual content
        content = result['output']['choices'][0]['message']['content']
        if isinstance(content, list):
            # Handle case where content is a list of objects
            for item in content:
                if 'text' in item:
                    print(item['text'])
        else:
            print(content)

        print("\n" + "=" * 50)
        print("Raw response structure:")
        print(f"Model: {result.get('output', {}).get('model', 'Unknown')}")
        print(f"Finish reason: {result['output']['choices'][0].get('finish_reason', 'Unknown')}")

    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()