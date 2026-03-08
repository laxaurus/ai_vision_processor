"""
Unit tests for metadata parser
"""

import pytest
from src.ai_vision_processor.core.parser import MetadataParser
from src.ai_vision_processor.core.models import DocumentType


@pytest.fixture
def parser():
    return MetadataParser()


def test_detect_invoice(parser):
    text = "This is an INVOICE from TechCorp. Invoice #12345. Total: $500.00"
    doc_type = parser._detect_document_type(text.lower())
    assert doc_type == DocumentType.INVOICE


def test_detect_receipt(parser):
    text = "Payment received. Receipt #001. Thank you for your purchase."
    doc_type = parser._detect_document_type(text.lower())
    assert doc_type == DocumentType.RECEIPT


def test_extract_amounts(parser):
    text = "Total: $1,250.50, Tax: $50.00, Subtotal: $1200.50"
    amounts = parser._extract_amounts(text)
    assert 1250.50 in amounts
    assert 50.00 in amounts


def test_extract_dates(parser):
    text = "Date: 01/15/2024, Due: 2024-02-15"
    dates = parser._extract_dates(text)
    assert len(dates) >= 1


def test_extract_invoice_number(parser):
    text = "Invoice #: INV-2024-001"
    number = parser._extract_invoice_number(text)
    assert number == "INV-2024-001"


def test_full_parse(parser):
    text = """
    DOCUMENT TYPE: Invoice
    Vendor: Acme Corp
    Invoice Number: 12345
    Date: January 15, 2024
    Total Amount: $1000.00
    #invoice #b2b
    """
    metadata = parser.parse(text)
    
    assert metadata.document_type == DocumentType.INVOICE
    assert metadata.vendor_name == "Acme Corp"
    assert 1000.00 in metadata.amounts
    assert "invoice" in metadata.tags
