"""
Unit tests for document processors
"""

import pytest
from PIL import Image
import io
from ai_vision_processor.core.processors import ImageProcessor, PDFProcessor, ProcessorRegistry


@pytest.fixture
def sample_image():
    """Create a sample image in memory"""
    img = Image.new('RGB', (100, 100), color='red')
    output = io.BytesIO()
    img.save(output, format='PNG')
    return output.getvalue()


@pytest.fixture
def sample_pdf():
    """Create a minimal PDF in memory"""
    # This is a minimal valid PDF structure
    pdf_content = b"%PDF-1.4\n1 0 obj\n<<\n/Type /Catalog\n/Pages 2 0 R\n>>\nendobj\n2 0 obj\n<<\n/Type /Pages\n/Kids [3 0 R]\n/Count 1\n>>\nendobj\n3 0 obj\n<<\n/Type /Page\n/Parent 2 0 R\n/MediaBox [0 0 612 792]\n>>\nendobj\nxref\n0 4\n0000000000 65535 f\n0000000009 00000 n\n0000000058 00000 n\n0000000115 00000 n\ntrailer\n<<\n/Size 4\n/Root 1 0 R\n>>\nstartxref\n196\n%%EOF"
    return pdf_content


@pytest.mark.asyncio
async def test_image_processor(sample_image):
    processor = ImageProcessor()
    assert processor.validate_file("test.jpg")
    assert processor.validate_file("test.PNG")
    assert not processor.validate_file("test.pdf")
    
    pages = await processor.process(sample_image, "test.png")
    assert len(pages) == 1
    assert len(pages[0]) > 0  # Has content


@pytest.mark.asyncio
async def test_processor_registry():
    registry = ProcessorRegistry()
    
    # Should find image processor
    img_proc = registry.get_processor("test.jpg")
    assert isinstance(img_proc, ImageProcessor)
    
    # Should find PDF processor
    pdf_proc = registry.get_processor("test.pdf")
    assert isinstance(pdf_proc, PDFProcessor)
    
    # Should raise for unknown type
    with pytest.raises(ValueError):
        registry.get_processor("test.xyz")
