"""
Metadata Parser
===============
Parse raw LLM output into structured metadata using regex and NLP patterns.
"""

import re
import json
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta

from .models import ExtractedMetadata, DocumentType

logger = logging.getLogger(__name__)


class MetadataParser:
    """
    Extract structured metadata from AI text output.
    Uses regex patterns and heuristics for reliable extraction.
    """
    
    def __init__(self):
        self.type_keywords = {
            DocumentType.INVOICE: [
                'invoice', 'bill', 'payment due', 'tax invoice', 
                'commercial invoice', 'proforma invoice'
            ],
            DocumentType.RECEIPT: [
                'receipt', 'purchase receipt', 'payment received', 
                'pos receipt', 'sales receipt', 'cash receipt'
            ],
            DocumentType.STATEMENT: [
                'statement', 'account summary', 'bank statement', 
                'billing statement', 'monthly statement', 'financial statement'
            ],
            DocumentType.CONTRACT: [
                'contract', 'agreement', 'terms and conditions', 
                'legal document', 'service agreement', 'nda'
            ],
            DocumentType.ID_DOCUMENT: [
                'passport', 'driver license', 'id card', 'identification',
                'national id', 'residence permit'
            ],
            DocumentType.FORM: [
                'form', 'application form', 'questionnaire', 
                'survey', 'intake form', 'registration'
            ],
            DocumentType.HANDWRITTEN: [
                'handwritten', 'hand writing', 'manuscript', 
                'note', 'memo', 'personal note'
            ]
        }
        
        # Compile regex patterns
        self.patterns = {
            'amount': re.compile(r'[\$\€\£\¥]\s*[\d,]+\.?\d*|\b\d+\.\d{2}\b'),
            'date': re.compile(
                r'\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b',
                re.IGNORECASE
            ),
            'email': re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
            'phone': re.compile(r'\b(?:\+?1?[-.]?\(?\d{3}\)?[-.]?\d{3}[-.]?\d{4})\b'),
            'invoice_number': re.compile(
                r'(?:invoice|inv|bill|ref)[\s#:]*([A-Z0-9\-]{3,20})',
                re.IGNORECASE
            ),
            'hashtag': re.compile(r'#(\w+)'),
        }
    
    def parse(self, raw_description: str) -> ExtractedMetadata:
        """
        Main parsing method.
        Extracts all structured fields from AI text output.
        """
        metadata = ExtractedMetadata()
        text_lower = raw_description.lower()
        
        # 1. Determine document type
        metadata.document_type = self._detect_document_type(text_lower)
        metadata.confidence = self._calculate_confidence(text_lower, metadata.document_type)
        
        # 2. Extract summary (first meaningful paragraph)
        metadata.summary = self._extract_summary(raw_description)
        
        # 3. Extract dates
        metadata.dates = self._extract_dates(raw_description)
        
        # 4. Extract monetary amounts
        metadata.amounts = self._extract_amounts(raw_description)
        
        # 5. Extract entities
        metadata.entities = self._extract_entities(raw_description)
        
        # 6. Extract specific fields
        metadata.invoice_number = self._extract_invoice_number(raw_description)
        metadata.vendor_name = self._extract_vendor(raw_description)
        metadata.payment_status = self._extract_payment_status(text_lower)
        
        # 7. Extract tags/categories
        metadata.tags = self._extract_tags(raw_description)
        metadata.categories = self._suggest_categories(metadata)
        
        # 8. Generate action items
        metadata.action_items = self._generate_action_items(metadata, raw_description)
        
        # 9. Calculate reminder date for time-sensitive docs
        if metadata.document_type in [DocumentType.INVOICE, DocumentType.STATEMENT]:
            metadata.reminder_date = self._calculate_reminder_date(metadata)
            metadata.due_date = self._extract_due_date(raw_description, metadata.dates)
        
        return metadata
    
    def _detect_document_type(self, text: str) -> DocumentType:
        """Score document type based on keyword matches"""
        scores = {}
        
        for doc_type, keywords in self.type_keywords.items():
            score = sum(2 if kw in text else 0 for kw in keywords)
            # Boost score for explicit mentions
            if f"document type: {doc_type.value}" in text:
                score += 5
            scores[doc_type] = score
        
        if scores:
            best_type = max(scores, key=scores.get)
            if scores[best_type] > 0:
                return best_type
        
        return DocumentType.GENERAL
    
    def _calculate_confidence(self, text: str, detected_type: DocumentType) -> float:
        """Calculate confidence score based on keyword density"""
        if detected_type == DocumentType.GENERAL:
            return 0.5
        
        keywords = self.type_keywords.get(detected_type, [])
        matches = sum(1 for kw in keywords if kw in text)
        
        # Base confidence on match ratio
        confidence = min(0.95, 0.6 + (matches * 0.1))
        return round(confidence, 2)
    
    def _extract_summary(self, text: str) -> str:
        """Extract first meaningful paragraph as summary"""
        # Clean up text
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        
        # Skip header lines, find first substantial content
        for line in lines[:5]:
            if len(line) > 30 and not line.startswith(('1.', '2.', '-', '*')):
                return line[:200]
        
        # Fallback to first line
        return lines[0][:200] if lines else text[:200]
    
    def _extract_dates(self, text: str) -> List[str]:
        """Extract all date patterns"""
        matches = self.patterns['date'].findall(text)
        # Clean and deduplicate
        seen = set()
        dates = []
        for match in matches:
            clean = match.strip()
            if clean not in seen:
                seen.add(clean)
                dates.append(clean)
        return dates[:5]  # Limit to 5 dates
    
    def _extract_amounts(self, text: str) -> List[float]:
        """Extract monetary amounts"""
        matches = self.patterns['amount'].findall(text)
        amounts = []
        
        for match in matches:
            try:
                # Clean the match
                clean = match.replace('$', '').replace('€', '').replace('£', '').replace(',', '').strip()
                if clean:
                    val = float(clean)
                    if val > 0 and val not in amounts:
                        amounts.append(val)
            except ValueError:
                continue
        
        return sorted(amounts, reverse=True)[:10]  # Top 10 amounts
    
    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract email, phone, organization names"""
        entities = {
            'emails': self.patterns['email'].findall(text),
            'phones': self.patterns['phone'].findall(text),
            'organizations': self._extract_organizations(text)
        }
        return {k: v for k, v in entities.items() if v}
    
    def _extract_organizations(self, text: str) -> List[str]:
        """Extract company/organization names using heuristics"""
        orgs = []
        
        # Pattern: "From: Company Name" or "Vendor: Company Name"
        patterns = [
            r'(?:from|vendor|company|billed by|sold by)[:\s]+([A-Z][A-Za-z0-9\s&]+(?:Ltd|Inc|LLC|Corp|GmbH|Co\.?)?)',
            r'([A-Z][A-Za-z0-9\s&]+(?:Ltd|Inc|LLC|Corp|GmbH|Co\.?))'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                clean = match.strip()
                if len(clean) > 2 and clean not in orgs:
                    orgs.append(clean)
        
        return orgs[:3]
    
    def _extract_invoice_number(self, text: str) -> Optional[str]:
        """Extract invoice/reference number"""
        match = self.patterns['invoice_number'].search(text)
        if match:
            return match.group(1).strip()
        
        # Fallback: look for standalone patterns
        fallback = re.search(r'\b(INV?[-]?\d{3,}|\d{3,}[-]?INV)\b', text, re.IGNORECASE)
        if fallback:
            return fallback.group(1)
        
        return None
    
    def _extract_vendor(self, text: str) -> Optional[str]:
        """Extract vendor/company name"""
        orgs = self._extract_organizations(text)
        return orgs[0] if orgs else None
    
    def _extract_payment_status(self, text: str) -> Optional[str]:
        """Determine if invoice is paid/unpaid/pending"""
        if any(kw in text for kw in ['paid', 'payment received', 'completed']):
            return 'paid'
        elif any(kw in text for kw in ['unpaid', 'payment due', 'outstanding', 'pending']):
            return 'unpaid'
        elif any(kw in text for kw in ['overdue', 'late']):
            return 'overdue'
        return None
    
    def _extract_tags(self, text: str) -> List[str]:
        """Extract hashtags and suggested categories"""
        tags = self.patterns['hashtag'].findall(text)
        
        # Also look for category suggestions
        category_patterns = [
            r'(?:category|categories|tags?)[:\s]+([\w,\s]+)',
            r'(?:suggested|file under)[:\s]+([\w,\s]+)'
        ]
        
        for pattern in category_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                items = [t.strip() for t in match.split(',')]
                tags.extend(items)
        
        # Clean and deduplicate
        seen = set()
        clean_tags = []
        for tag in tags:
            clean = tag.lower().strip('#')
            if clean and clean not in seen and len(clean) > 1:
                seen.add(clean)
                clean_tags.append(clean)
        
        return clean_tags[:10]
    
    def _suggest_categories(self, metadata: ExtractedMetadata) -> List[str]:
        """Generate filing categories based on metadata"""
        categories = []
        
        # By document type
        if metadata.document_type != DocumentType.GENERAL:
            categories.append(metadata.document_type.value)
        
        # By vendor
        if metadata.vendor_name:
            vendor_cat = metadata.vendor_name.lower().replace(' ', '_')[:20]
            categories.append(f"vendor_{vendor_cat}")
        
        # By date
        if metadata.dates:
            try:
                # Extract year from first date
                year_match = re.search(r'20\d{2}', metadata.dates[0])
                if year_match:
                    categories.append(f"year_{year_match.group()}")
            except:
                pass
        
        # By content
        if metadata.amounts and max(metadata.amounts) > 1000:
            categories.append("high_value")
        
        return categories
    
    def _generate_action_items(self, metadata: ExtractedMetadata, text: str) -> List[str]:
        """Generate suggested actions based on document content"""
        actions = []
        
        # Payment actions
        if metadata.document_type == DocumentType.INVOICE:
            if metadata.payment_status == 'unpaid':
                actions.append(f"Schedule payment to {metadata.vendor_name or 'vendor'}")
            actions.append("Verify invoice against purchase order")
        
        # Date-based actions
        if metadata.due_date:
            actions.append(f"Follow up before due date: {metadata.due_date}")
        
        # Look for explicit action items in text
        action_patterns = [
            r'action items?[:\s]+(.+?)(?:\n|$)',
            r'todo[:\s]+(.+?)(?:\n|$)',
            r'follow up[:\s]+(.+?)(?:\n|$)'
        ]
        
        for pattern in action_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
            for match in matches:
                clean = match.strip()
                if len(clean) > 5:
                    actions.append(clean[:100])
        
        return actions[:5]  # Limit to top 5
    
    def _extract_due_date(self, text: str, extracted_dates: List[str]) -> Optional[str]:
        """Extract specific due date"""
        # Look for explicit due date mention
        patterns = [
            r'due date[:\s]+(' + self.patterns['date'].pattern + r')',
            r'due[:\s]+(' + self.patterns['date'].pattern + r')',
            r'payment due[:\s]+(' + self.patterns['date'].pattern + r')'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        
        # Fallback: use last date if invoice and unpaid
        if extracted_dates and 'due' in text.lower():
            return extracted_dates[-1]
        
        return None
    
    def _calculate_reminder_date(self, metadata: ExtractedMetadata) -> Optional[str]:
        """Calculate when to remind user about this document"""
        if not metadata.due_date:
            return None
        
        try:
            # Parse due date (simplified - production should use dateparser)
            # Set reminder 3 days before due date
            return None  # Placeholder for actual date calculation
        except:
            return None
