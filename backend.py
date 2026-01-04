"""
CSR Research RAG Application - Backend
Handles report search, PDF processing, RAG pipeline, and data extraction
"""

import os
import re
import time
import logging
from pathlib import Path
from typing import List, Optional, Callable
from datetime import datetime

# Core frameworks
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

# Environment and settings
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# HTTP and utilities
import requests
from tenacity import retry, stop_after_attempt, wait_exponential
import PyPDF2
import yaml

# LlamaIndex and RAG
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings, Document, StorageContext
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.node_parser import SentenceSplitter

# Pinecone
from pinecone import Pinecone

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Load configuration from config.yaml
def load_config():
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

config = load_config()


# ==================== CONFIGURATION ====================

class AppSettings(BaseSettings):
    """Application settings from environment variables"""
    OPENAI_API_KEY: str
    PERPLEXITY_API_KEY: str
    PINECONE_API_KEY: str
    PINECONE_INDEX_NAME: str = "csr-research"
    PINECONE_ENVIRONMENT: str = "gcp-starter"
    MAX_PDF_SIZE_MB: int = 50
    PDF_DOWNLOAD_TIMEOUT: int = 300
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"


settings = AppSettings()


# ==================== PYDANTIC SCHEMAS ====================

class Company(BaseModel):
    """Company information from CSV"""
    name: str
    website: str


class FoundDocument(BaseModel):
    """Individual document found during search"""
    url: str
    document_type: str  # "Annual Report 2024", "Sustainability Report 2025", etc.
    year: str  # "2024" or "2025"


class ReportSearchResult(BaseModel):
    """Result from Perplexity search for company reports"""
    documents: List[FoundDocument] = Field(default_factory=list)
    found: bool
    search_content: Optional[str] = None  # For web-generated fallback


class CSRData(BaseModel):
    """Extracted CSR information"""
    csr_budget: str = "Not Available"
    focus_areas: List[str] = Field(default_factory=list)
    committee_members: List[str] = Field(default_factory=list)
    implementation_partners: List[str] = Field(default_factory=list)


class ProcessingResult(BaseModel):
    """Final result for a company processing"""
    company: Company
    search_result: ReportSearchResult
    csr_data: CSRData
    status: str  # "Success" | "Failed"
    error_message: Optional[str] = None
    processing_time: float


# ==================== UTILITY FUNCTIONS ====================

def sanitize_company_name(name: str) -> str:
    """Sanitize company name for use in file names and namespaces"""
    # Remove special characters, replace spaces with underscores
    sanitized = re.sub(r'[^\w\s-]', '', name)
    sanitized = re.sub(r'[\s]+', '_', sanitized)
    return sanitized.lower()[:50]  # Limit length


def extract_urls(text: str) -> List[str]:
    """Extract URLs from text using regex"""
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    urls = re.findall(url_pattern, text)

    # Clean up URLs - remove citation markers and trailing punctuation
    cleaned_urls = []
    for url in urls:
        # Remove citation markers like [1], [2], [10] anywhere in the URL
        cleaned_url = re.sub(r'\[\d+\]', '', url)

        # Remove trailing punctuation that's not part of the actual URL
        # Common patterns: [4]. or [4], or trailing . , ; )
        cleaned_url = re.sub(r'[.,;)\]]+$', '', cleaned_url)

        # Remove any remaining brackets at the end
        cleaned_url = cleaned_url.rstrip('[]')

        cleaned_urls.append(cleaned_url)

    # Remove duplicates while preserving order
    seen = set()
    unique_urls = []
    for url in cleaned_urls:
        if url not in seen and url:
            seen.add(url)
            unique_urls.append(url)

    # Filter for PDF URLs or investor relations pages
    pdf_urls = [url for url in unique_urls if '.pdf' in url.lower()]
    if pdf_urls:
        return pdf_urls

    # Look for investor relations or CSR pages
    relevant_urls = [url for url in unique_urls if any(keyword in url.lower()
                     for keyword in config['search']['url_keywords'])]

    return relevant_urls or unique_urls[:3]  # Return first 3 URLs if no specific matches


# ==================== PERPLEXITY AGENT ====================

class PerplexityAgent:
    """Agent for searching company reports using Perplexity API"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.perplexity.ai/chat/completions"

    def search_report(self, company: Company) -> ReportSearchResult:
        """
        Search for all available company reports (2024-2025) using comprehensive query

        Strategy:
        - Single query searching for all report types (Annual, Sustainability, ESG, Impact)
        - Extracts ALL matching PDFs from response
        - Validates each URL for company match and year
        - Returns list of FoundDocument objects with metadata
        """
        # Extract domain from website
        domain = self._extract_domain(company.website)

        # Construct comprehensive search query with explicit URL request
        report_types = ", ".join(config['search']['document_types'])
        year_range = " or ".join(config['search']['report_years'])

        query = config['prompts']['perplexity_search'].format(
            company_name=company.name,
            company_website=company.website,
            report_types=report_types,
            year_range=year_range
        )

        logger.info(f"Searching with comprehensive query: {query}")

        try:
            response = self._call_perplexity(query)

            if not response:
                logger.warning(f"No response from Perplexity for {company.name}")
                return self._fallback_web_search(company)

            # Extract all PDF URLs from response
            urls = extract_urls(response)

            if not urls:
                logger.warning(f"No PDF URLs found for {company.name}")
                return self._fallback_web_search(company)

            # Parse response to identify document types and years
            found_documents = self._parse_documents(urls, response, company)

            if found_documents:
                logger.info(f"Found {len(found_documents)} documents for {company.name}")
                return ReportSearchResult(
                    documents=found_documents,
                    found=True
                )
            else:
                logger.warning(f"No valid documents after validation for {company.name}")
                return self._fallback_web_search(company)

        except Exception as e:
            logger.error(f"Error in Perplexity search for {company.name}: {e}")
            return self._fallback_web_search(company)

    def _extract_domain(self, website: str) -> str:
        """Extract domain from website URL"""
        # Remove protocol
        domain = website.replace('http://', '').replace('https://', '')
        # Remove www.
        domain = domain.replace('www.', '')
        # Remove trailing slash and path
        domain = domain.split('/')[0]
        return domain

    def _parse_documents(self, urls: List[str], response_text: str, company: Company) -> List[FoundDocument]:
        """Parse URLs and response to identify document types and years"""
        found_documents = []

        for url in urls:
            # Skip non-PDF URLs
            if not url.lower().endswith('.pdf') and 'pdf' not in url.lower():
                continue

            # Determine document type by checking URL and surrounding context
            doc_type = self._identify_document_type(url, response_text)
            if not doc_type:
                continue

            # Determine year
            year = self._identify_year(url, response_text)
            if year not in config['search']['report_years']:
                logger.debug(f"Skipping URL with invalid year: {url}")
                continue

            # Validate URL belongs to company
            if not self._validate_company_match(url, response_text, company):
                logger.debug(f"Skipping URL - company mismatch: {url}")
                continue

            # Create FoundDocument
            found_documents.append(FoundDocument(
                url=url,
                document_type=f"{doc_type} {year}",
                year=year
            ))

        return found_documents

    def _identify_document_type(self, url: str, context: str) -> Optional[str]:
        """Identify the type of document from URL and context"""
        url_lower = url.lower()

        # Check URL for document type indicators
        if 'annual' in url_lower and 'report' in url_lower:
            return "Annual Report"
        elif any(term in url_lower for term in ['sustainability', 'esg', 'integrated']):
            if 'sustainability' in url_lower:
                return "Sustainability Report"
            elif 'esg' in url_lower:
                return "ESG Report"
            elif 'integrated' in url_lower:
                return "Integrated Report"
        elif 'impact' in url_lower:
            return "Impact Report"

        # Check context around URL (look for mentions within 200 chars)
        try:
            url_pos = context.lower().find(url[:50].lower())
            if url_pos != -1:
                snippet = context[max(0, url_pos-200):url_pos+200].lower()

                if 'annual report' in snippet:
                    return "Annual Report"
                elif 'sustainability' in snippet:
                    return "Sustainability Report"
                elif 'esg report' in snippet:
                    return "ESG Report"
                elif 'impact report' in snippet:
                    return "Impact Report"
                elif 'integrated report' in snippet:
                    return "Integrated Report"
        except:
            pass

        return None

    def _identify_year(self, url: str, context: str) -> Optional[str]:
        """Identify the year of the document"""
        # Check URL for year
        for year in config['search']['report_years']:
            if year in url:
                return year

        # Check context around URL
        try:
            url_pos = context.find(url[:50])
            if url_pos != -1:
                snippet = context[max(0, url_pos-100):url_pos+100]
                for year in config['search']['report_years']:
                    if year in snippet:
                        return year
        except:
            pass

        return None

    def _validate_company_match(self, url: str, context: str, company: Company) -> bool:
        """Validate that URL belongs to the company"""
        domain = self._extract_domain(company.website)
        url_domain = self._extract_domain(url)

        # Check if URL is from company domain
        if domain in url_domain or url_domain in domain:
            return True

        # Check if company name appears near URL in context
        try:
            url_pos = context.lower().find(url[:50].lower())
            if url_pos != -1:
                snippet = context[max(0, url_pos-300):url_pos+300].lower()
                company_name_lower = company.name.lower()

                # Check for company name or key parts
                if company_name_lower in snippet:
                    return True

                # Check for significant words from company name (3+ chars)
                words = [w for w in company_name_lower.split() if len(w) > 3]
                if any(word in snippet for word in words):
                    return True
        except:
            pass

        return False

    def _fallback_web_search(self, company: Company) -> ReportSearchResult:
        """Fallback to web search for CSR information when no PDFs found"""
        try:
            logger.info(f"Fallback: searching for {company.name} CSR information")
            fallback_query = config['prompts']['fallback_search'].format(
                company_name=company.name,
                company_website=company.website,
                year=config['search']['report_years'][0]
            )
            response = self._call_perplexity(fallback_query)

            if response:
                return ReportSearchResult(
                    documents=[],
                    found=False,
                    search_content=response[:5000]  # Limit content size
                )
        except Exception as e:
            logger.error(f"Error in fallback search: {e}")

        # No results found
        return ReportSearchResult(
            documents=[],
            found=False
        )

    def _call_perplexity(self, query: str) -> Optional[str]:
        """Make API call to Perplexity"""
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }

            payload = {
                "model": config['models']['perplexity']['model'],
                "messages": [
                    {"role": "user", "content": query}
                ]
            }

            response = requests.post(
                self.base_url,
                headers=headers,
                json=payload,
                timeout=config['models']['perplexity']['timeout']
            )

            if response.status_code == 200:
                data = response.json()
                return data["choices"][0]["message"]["content"]
            else:
                logger.error(f"Perplexity API error: {response.status_code} - {response.text}")
                return None

        except Exception as e:
            logger.error(f"Exception in Perplexity API call: {e}")
            return None


# ==================== PDF HANDLER ====================

class PDFHandler:
    """Handler for downloading and parsing PDF files"""

    def __init__(self, storage_path: str = "storage"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(exist_ok=True)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def download_pdf(self, url: str, company_name: str, document_type: str = "Report", year: str = None) -> Path:
        """
        Download PDF with retry logic and metadata tagging

        Args:
            url: PDF URL to download
            company_name: Name of the company
            document_type: Type of document (e.g., "Annual Report", "Sustainability Report")
            year: Year of the report
        """
        if year is None:
            year = config['pdf']['default_year']

        try:
            logger.info(f"Downloading {document_type} {year} from: {url}")

            # Make request with streaming
            response = requests.get(
                url,
                stream=True,
                timeout=(config['pdf']['connection_timeout'], config['pdf']['read_timeout']),  # connection timeout, read timeout
                headers={'User-Agent': 'Mozilla/5.0'},
                allow_redirects=True
            )

            response.raise_for_status()

            # Validate content type
            content_type = response.headers.get('content-type', '').lower()
            if 'application/pdf' not in content_type and not url.endswith('.pdf'):
                raise ValueError(f"URL does not point to a PDF file. Content-Type: {content_type}")

            # Create file path with document type and year
            sanitized_name = sanitize_company_name(company_name)
            sanitized_doc_type = sanitize_company_name(document_type)
            file_path = self.storage_path / f"{sanitized_name}_{sanitized_doc_type}_{year}_{int(time.time())}.pdf"

            # Download with size limit
            max_size = settings.MAX_PDF_SIZE_MB * 1024 * 1024
            downloaded_size = 0

            with open(file_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        downloaded_size += len(chunk)
                        if downloaded_size > max_size:
                            raise ValueError(f"PDF exceeds maximum size of {settings.MAX_PDF_SIZE_MB}MB")
                        f.write(chunk)

            # Validate PDF
            if not self._validate_pdf(file_path):
                file_path.unlink()  # Delete invalid file
                raise ValueError("Downloaded file is not a valid PDF")

            logger.info(f"Successfully downloaded {document_type} {year} to: {file_path}")
            return file_path

        except Exception as e:
            logger.error(f"Error downloading PDF: {e}")
            raise

    def _validate_pdf(self, file_path: Path) -> bool:
        """Validate that file is a proper PDF"""
        try:
            # Check file size
            if file_path.stat().st_size < 100:  # Less than 100 bytes
                return False

            # Check PDF magic bytes
            with open(file_path, 'rb') as f:
                header = f.read(4)
                if header != b'%PDF':
                    return False

            # Try to open with PyPDF2
            with open(file_path, 'rb') as f:
                PyPDF2.PdfReader(f)

            return True

        except Exception as e:
            logger.error(f"PDF validation error: {e}")
            return False

    def parse_pdf_with_llamaindex(self, file_path: Path, document_type: str = "Report",
                                   year: str = "2024", source_url: str = "") -> List[Document]:
        """
        Parse PDF and return LlamaIndex documents with source metadata

        Args:
            file_path: Path to PDF file
            document_type: Type of document (e.g., "Annual Report", "Sustainability Report")
            year: Year of the report
            source_url: Original URL of the document
        """
        try:
            logger.info(f"Parsing {document_type} {year}: {file_path}")

            # Use LlamaIndex SimpleDirectoryReader
            reader = SimpleDirectoryReader(input_files=[str(file_path)])
            documents = reader.load_data()

            # Validate text extraction
            total_text = " ".join([doc.text for doc in documents])
            if len(total_text) < 100:
                raise ValueError("PDF appears to be scanned or has insufficient text. OCR not enabled.")

            # Tag all documents with source metadata
            for doc in documents:
                doc.metadata.update({
                    "document_type": document_type,
                    "year": year,
                    "source_url": source_url,
                    "file_path": str(file_path)
                })

            logger.info(f"Successfully parsed {len(documents)} pages from {document_type} {year}")
            return documents

        except Exception as e:
            logger.error(f"Error parsing PDF: {e}")
            raise


# ==================== RAG PIPELINE ====================

class RAGPipeline:
    """RAG pipeline using LlamaIndex and Pinecone"""

    def __init__(self):
        # Initialize Pinecone
        self.pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index = self.pc.Index(settings.PINECONE_INDEX_NAME)

        # Configure LlamaIndex settings
        Settings.embed_model = OpenAIEmbedding(
            model=config['models']['openai']['embedding_model'],
            api_key=settings.OPENAI_API_KEY
        )
        Settings.llm = OpenAI(
            model=config['models']['openai']['llm_model'],
            temperature=config['models']['openai']['temperature'],
            api_key=settings.OPENAI_API_KEY
        )

        logger.info("RAG Pipeline initialized")

    def ingest_and_query(self, documents: List[Document], company_name: str) -> CSRData:
        """
        Ingest documents into Pinecone and extract CSR data

        Steps:
        1. Chunk documents
        2. Create vector store with company namespace
        3. Build index
        4. Query for CSR data
        """
        try:
            # Create namespace for this company
            namespace = f"company_{sanitize_company_name(company_name)}_{int(time.time())}"
            logger.info(f"Creating namespace: {namespace}")

            # Create vector store
            vector_store = PineconeVectorStore(
                pinecone_index=self.index,
                namespace=namespace
            )

            # Create storage context (required for proper Pinecone upload)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)

            # Create index with custom chunking
            node_parser = SentenceSplitter(
                chunk_size=config['rag']['chunk_size'],
                chunk_overlap=config['rag']['chunk_overlap']
            )

            # Build index
            logger.info("Building vector index...")
            index = VectorStoreIndex.from_documents(
                documents,
                storage_context=storage_context,
                transformations=[node_parser]
            )

            # Create query engine
            query_engine = index.as_query_engine(
                similarity_top_k=config['rag']['similarity_top_k']
            )

            # Extract CSR data with targeted queries
            logger.info("Extracting CSR data...")
            csr_data = self._extract_csr_data(query_engine)

            logger.info(f"Successfully extracted CSR data for {company_name}")
            return csr_data

        except Exception as e:
            logger.error(f"Error in RAG pipeline: {e}")
            raise

    def _extract_csr_data(self, query_engine) -> CSRData:
        """Execute queries to extract CSR fields"""

        queries = {
            "csr_budget": config['prompts']['csr_extraction']['budget'],
            "focus_areas": config['prompts']['csr_extraction']['focus_areas'],
            "committee_members": config['prompts']['csr_extraction']['committee_members'],
            "implementation_partners": config['prompts']['csr_extraction']['implementation_partners']
        }

        extracted_data = {}

        for field, query in queries.items():
            try:
                logger.info(f"Querying for: {field}")
                response = query_engine.query(query)

                # Parse response
                if field == "csr_budget":
                    extracted_data[field] = str(response).strip() if response else "Not Available"
                else:
                    # Parse list fields
                    response_text = str(response).strip()
                    if response_text and response_text.lower() not in ["not available", "none", "not mentioned"]:
                        # Try to extract list items
                        items = [item.strip() for item in response_text.split('\n') if item.strip()]
                        # Remove numbering if present
                        items = [re.sub(r'^\d+[\.)]\s*', '', item) for item in items]
                        extracted_data[field] = [item for item in items if item][:10]  # Limit to 10 items
                    else:
                        extracted_data[field] = []

            except Exception as e:
                logger.error(f"Error extracting {field}: {e}")
                if field == "csr_budget":
                    extracted_data[field] = "Not Available"
                else:
                    extracted_data[field] = []

        return CSRData(**extracted_data)


# ==================== ORCHESTRATOR ====================

def process_companies(
    companies: List[Company],
    progress_callback: Optional[Callable] = None
) -> List[ProcessingResult]:
    """
    Process multiple companies sequentially

    Args:
        companies: List of companies to process
        progress_callback: Optional callback function to report progress

    Returns:
        List of processing results
    """
    results = []

    # Initialize services
    perplexity_agent = PerplexityAgent(api_key=settings.PERPLEXITY_API_KEY)
    pdf_handler = PDFHandler()
    rag_pipeline = RAGPipeline()

    for idx, company in enumerate(companies):
        start_time = time.time()

        try:
            logger.info(f"Processing company {idx + 1}/{len(companies)}: {company.name}")

            # Update progress
            if progress_callback:
                progress_callback(company.name, "🔍 Searching for CSR reports (Annual, Sustainability, ESG, Impact reports for 2024-2025)...")
                time.sleep(0.5)  # Brief pause so users can see the status

            # Step 1: Search for reports
            search_result = perplexity_agent.search_report(company)

            # Step 2: Get documents from all found reports
            all_documents = []

            if search_result.found and search_result.documents:
                if progress_callback:
                    doc_list = ", ".join([d.document_type for d in search_result.documents])
                    progress_callback(company.name, f"✅ Found {len(search_result.documents)} report(s): {doc_list}")
                    time.sleep(0.8)  # Pause to show what was found

                # Process each found document
                for doc_idx, found_doc in enumerate(search_result.documents):
                    if progress_callback:
                        progress_callback(
                            company.name,
                            f"📥 Downloading {found_doc.document_type} ({doc_idx+1}/{len(search_result.documents)})..."
                        )
                        time.sleep(0.3)

                    try:
                        # Download PDF with metadata
                        pdf_path = pdf_handler.download_pdf(
                            url=found_doc.url,
                            company_name=company.name,
                            document_type=found_doc.document_type,
                            year=found_doc.year
                        )

                        if progress_callback:
                            progress_callback(
                                company.name,
                                f"📖 Reading and processing {found_doc.document_type}..."
                            )
                            time.sleep(0.3)

                        # Parse PDF with metadata
                        documents = pdf_handler.parse_pdf_with_llamaindex(
                            file_path=pdf_path,
                            document_type=found_doc.document_type,
                            year=found_doc.year,
                            source_url=found_doc.url
                        )

                        all_documents.extend(documents)
                        logger.info(f"Successfully processed {found_doc.document_type} {found_doc.year}")

                        if progress_callback:
                            progress_callback(
                                company.name,
                                f"✓ Successfully processed {found_doc.document_type} ({len(documents)} pages)"
                            )
                            time.sleep(0.5)

                    except Exception as e:
                        logger.warning(f"Failed to process {found_doc.document_type}: {e}")
                        if progress_callback:
                            progress_callback(
                                company.name,
                                f"⚠️ Could not process {found_doc.document_type}, trying other reports..."
                            )
                        # Continue with other documents even if one fails
                        continue

                # If no documents were successfully processed, fall back to web search
                if not all_documents:
                    logger.warning("All PDF downloads failed, falling back to web search")
                    if progress_callback:
                        progress_callback(company.name, "🌐 Reports unavailable, gathering information from web sources...")

                    fallback_query = config['prompts']['fallback_search'].format(
                        company_name=company.name,
                        company_website=company.website,
                        year=config['search']['report_years'][0]
                    )
                    fallback_content = perplexity_agent._call_perplexity(fallback_query)

                    if fallback_content:
                        all_documents = [Document(text=fallback_content[:5000])]
                    else:
                        raise ValueError("All PDFs failed and web search fallback returned no content")

            elif search_result.search_content:
                # Use web-generated content (no PDFs found)
                if progress_callback:
                    progress_callback(company.name, "🌐 No published reports found, gathering information from web sources...")
                all_documents = [Document(text=search_result.search_content)]

            if not all_documents:
                raise ValueError("No documents available for processing")

            logger.info(f"Total documents collected for {company.name}: {len(all_documents)}")

            # Step 3: Extract CSR data from all documents
            if progress_callback:
                progress_callback(company.name, "🤖 Analyzing documents and extracting CSR information (budget, focus areas, partners)...")
                time.sleep(0.5)

            csr_data = rag_pipeline.ingest_and_query(all_documents, company.name)

            # Success
            processing_time = time.time() - start_time

            if progress_callback:
                progress_callback(company.name, f"✅ Complete! Extracted CSR data from {len(all_documents)} document page(s) in {processing_time:.1f} seconds")
                time.sleep(1.0)  # Let users see the completion message

            results.append(ProcessingResult(
                company=company,
                search_result=search_result,
                csr_data=csr_data,
                status="Success",
                processing_time=processing_time
            ))

            logger.info(f"Successfully processed {company.name} in {processing_time:.2f}s")

        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = str(e)
            logger.error(f"Failed to process {company.name}: {error_msg}")

            results.append(ProcessingResult(
                company=company,
                search_result=search_result if 'search_result' in locals() else ReportSearchResult(found=False, source_type="Error"),
                csr_data=CSRData(),
                status="Failed",
                error_message=error_msg,
                processing_time=processing_time
            ))

    return results


# ==================== FASTAPI APPLICATION ====================

app = FastAPI(title="CSR Research RAG API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }


@app.post("/process")
async def process_csv(file: UploadFile):
    """
    Process uploaded CSV file with company data

    Expected CSV columns: Company Name, Website
    """
    try:
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(pd.io.common.BytesIO(contents))

        # Validate columns
        if "Company Name" not in df.columns or "Website" not in df.columns:
            raise HTTPException(
                status_code=400,
                detail="CSV must contain 'Company Name' and 'Website' columns"
            )

        # Extract companies
        companies = [
            Company(name=row["Company Name"], website=row["Website"])
            for _, row in df.iterrows()
            if pd.notna(row["Company Name"]) and pd.notna(row["Website"])
        ]

        if not companies:
            raise HTTPException(
                status_code=400,
                detail="No valid companies found in CSV"
            )

        # Process companies
        results = process_companies(companies)

        # Return results
        return {
            "status": "completed",
            "total_companies": len(companies),
            "successful": len([r for r in results if r.status == "Success"]),
            "failed": len([r for r in results if r.status == "Failed"]),
            "results": [r.dict() for r in results]
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing CSV: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
