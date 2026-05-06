"""
Data ingestion module: Extract text/tables from multiple sources.
Supports: PDFs, APIs, databases, web scrapers.
"""
import pdfplumber
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


class Document:
    """Represents a single document chunk."""
    def __init__(self, content: str, metadata: Dict[str, Any]):
        self.content = content
        self.metadata = metadata
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "metadata": self.metadata
        }


class PDFIngester:
    """Extract text and tables from PDF files."""
    
    @staticmethod
    def ingest_pdf(pdf_path: str, extract_tables: bool = True) -> List[Document]:
        """
        Extract text and optionally tables from PDF.
        
        Args:
            pdf_path: Path to PDF file
            extract_tables: Whether to extract tabular data
            
        Returns:
            List of Document objects
        """
        documents = []
        pdf_path = Path(pdf_path)
        
        if not pdf_path.exists():
            logger.warning(f"PDF not found: {pdf_path}")
            return documents
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    # Extract text
                    text = page.extract_text() or ""
                    if text.strip():
                        doc = Document(
                            content=text,
                            metadata={
                                "source": str(pdf_path),
                                "page": page_num,
                                "type": "text"
                            }
                        )
                        documents.append(doc)
                    
                    # Extract tables
                    if extract_tables:
                        tables = page.extract_tables()
                        for table_idx, table in enumerate(tables or []):
                            if table:
                                df = pd.DataFrame(table[1:], columns=table[0])
                                table_content = df.to_markdown()
                                doc = Document(
                                    content=table_content,
                                    metadata={
                                        "source": str(pdf_path),
                                        "page": page_num,
                                        "table_index": table_idx,
                                        "type": "table"
                                    }
                                )
                                documents.append(doc)
        except Exception as e:
            logger.error(f"Error ingesting PDF {pdf_path}: {e}")
        
        logger.info(f"Extracted {len(documents)} documents from {pdf_path}")
        return documents


class APIIngester:
    """Stub for API-based data ingestion."""
    @staticmethod
    def ingest_from_api(endpoint: str, **kwargs) -> List[Document]:
        # TODO: Implement API integration (healthcare APIs, REST endpoints)
        pass


class DatabaseIngester:
    """Stub for database-based data ingestion."""
    @staticmethod
    def ingest_from_database(connection_str: str, query: str) -> List[Document]:
        # TODO: Implement DB integration (PostgreSQL, MongoDB, etc.)
        pass
