# CSR Research Intelligence Platform

A RAG-powered application that automatically finds and analyzes Corporate Social Responsibility (CSR) reports to extract structured information.

## Features

- **Intelligent Report Search**: Uses Perplexity API to find the latest CSR, Sustainability, and Annual Reports (2024-2025)
- **Automated PDF Processing**: Downloads and parses PDF reports with retry logic
- **RAG-Based Extraction**: Uses LlamaIndex and Pinecone to extract structured CSR data
- **Web Fallback**: Falls back to web search when official reports aren't available
- **Live Progress Tracking**: Real-time updates as companies are processed
- **Export Capabilities**: Download results as CSV for further analysis

## Extracted Information

For each company, the system extracts:
- **CSR Budget**: Monetary allocation for CSR activities
- **Focus Areas**: Main themes and sectors (e.g., Education, Healthcare, Environment)
- **Committee Members**: Names and roles of CSR committee members
- **Implementation Partners**: NGOs and organizations partnering on CSR initiatives

## Tech Stack

- **Frontend**: Streamlit
- **Backend**: FastAPI
- **RAG Orchestration**: LlamaIndex
- **Vector Database**: Pinecone
- **Search**: Perplexity API
- **LLM**: GPT-5-mini (OpenAI)
- **Embeddings**: text-embedding-3-small (OpenAI)

## Prerequisites

- Python 3.10 or higher
- API Keys for:
  - OpenAI API
  - Perplexity API
  - Pinecone

## Installation

### 1. Clone the Repository

```bash
cd /Users/atharvadiwan/Claude\ Workspace/Agency_apps/CSR_rag_intelligence
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On macOS/Linux
# OR
venv\Scripts\activate  # On Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Setup Environment Variables

Copy the example environment file:

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:

```env
# LLM & Embeddings
OPENAI_API_KEY=sk-your-openai-key
PERPLEXITY_API_KEY=pplx-your-perplexity-key

# Vector Store
PINECONE_API_KEY=your-pinecone-key
PINECONE_ENVIRONMENT=gcp-starter
PINECONE_INDEX_NAME=csr-research

# Application Settings
MAX_PDF_SIZE_MB=50
PDF_DOWNLOAD_TIMEOUT=300
LOG_LEVEL=INFO
```

### 5. Create Pinecone Index

Before running the application, create a Pinecone index:

1. Log in to [Pinecone Console](https://app.pinecone.io/)
2. Create a new index with:
   - **Name**: `csr-research` (or match your `PINECONE_INDEX_NAME`)
   - **Dimensions**: `1536`
   - **Metric**: `cosine`
   - **Environment**: Match your `PINECONE_ENVIRONMENT`

## Configuration

The application uses `config.yaml` for all model and prompt configurations. This makes it easy to customize the application without modifying the code.

### Customizing Models

Edit `config.yaml` to change:
- **OpenAI Models**: Update `models.openai.embedding_model` and `models.openai.llm_model`
- **Perplexity Model**: Update `models.perplexity.model`
- **Temperature**: Adjust `models.openai.temperature` (0.0-2.0, lower = more deterministic)

Example:
```yaml
models:
  openai:
    embedding_model: "text-embedding-3-small"
    llm_model: "gpt-5-mini-2025-08-07"
    temperature: 0.1
  perplexity:
    model: "sonar"
    timeout: 30
```

### Customizing Prompts

All prompts are in the `prompts` section of `config.yaml`:
- **Search Query**: Modify `prompts.perplexity_search` to change how reports are searched
- **CSR Extraction**: Edit queries under `prompts.csr_extraction` to extract different fields

Available placeholders in prompts:
- `{company_name}` - Company name
- `{company_website}` - Company website URL
- `{year_range}` - Report years (e.g., "2024 or 2025")
- `{report_types}` - Document types to search for
- `{year}` - Specific year for fallback queries

Example:
```yaml
prompts:
  perplexity_search: |
    Find PDF download links for {company_name} reports from {year_range}.
    Search for: {report_types}.
    Website: {company_website}.
    IMPORTANT: List the complete PDF URLs in your response.
    Format each URL as: https://...

  csr_extraction:
    budget: "What is the CSR budget or corporate social responsibility spending amount?"
    focus_areas: "What are the main CSR focus areas, themes, or sectors?"
```

### Adjusting RAG Parameters

Fine-tune retrieval behavior in the `rag` section:
- `chunk_size`: Text chunk size for embeddings (512-2048, default: 1024)
- `chunk_overlap`: Overlap between chunks (100-400, default: 200)
- `similarity_top_k`: Number of chunks to retrieve (5-20, default: 10)

Larger chunks provide more context but may dilute relevance. More overlap helps maintain coherence across chunk boundaries.

### Search Configuration

Customize search behavior:
- `report_years`: List of years to search for (e.g., `["2024", "2025"]`)
- `url_keywords`: Keywords to identify relevant URLs
- `document_types`: Types of reports to search for

**Note**: After modifying `config.yaml`, restart the application for changes to take effect.

## Usage

### Option 1: Streamlit Only (Recommended for Quick Start)

This runs everything in a single process:

```bash
streamlit run app.py
```

The app will be available at `http://localhost:8501`

### Option 2: Separate Backend and Frontend

Run FastAPI backend in one terminal:

```bash
uvicorn backend:app --reload --port 8000
```

Run Streamlit frontend in another terminal:

```bash
streamlit run app.py
```

- FastAPI docs: `http://localhost:8000/docs`
- Streamlit app: `http://localhost:8501`

## CSV File Format

Your input CSV must contain these columns:
- `Company Name`: Full company name
- `Website`: Company website URL

Example:

```csv
Company Name,Website
Apple Inc.,https://www.apple.com
Microsoft Corporation,https://www.microsoft.com
Reliance Industries,https://www.ril.com
Tata Consultancy Services,https://www.tcs.com
```

## How It Works

### 1. Report Search Strategy

The system uses a sequential search approach with Perplexity:

1. **First**: Search for 2025 Annual Report PDF
2. **Second**: Search for 2024 Annual Report PDF
3. **Third**: Search for 2024 Sustainability Report PDF
4. **Fourth**: Search for CSR Report 2024
5. **Fallback**: General web search for CSR information

### 2. PDF Processing

- Downloads PDFs with retry logic (3 attempts)
- Validates PDF format and size (max 50MB by default)
- Parses text content using LlamaIndex
- Skips scanned PDFs (OCR not enabled)

### 3. RAG Pipeline

- **Chunking**: Splits documents into 1024-character chunks with 200-character overlap
- **Embedding**: Uses OpenAI's text-embedding-3-small model
- **Storage**: Stores vectors in Pinecone with company-specific namespaces
- **Retrieval**: Queries top-10 most relevant chunks for each extraction field

### 4. Data Extraction

Executes 4 targeted queries:
1. CSR budget and spending amounts
2. Main focus areas and sectors
3. Committee member names and roles
4. Implementation partner organizations

Uses GPT-5-mini with low temperature (0.1) for consistent, accurate extraction.

### 5. Source Attribution

Each result includes a source status:
- **Annual Report 2024/2025**: Official annual report found
- **Sustainability Report 2024/2025**: Official sustainability report found
- **CSR Report 2024**: CSR-specific report found
- **Web Generated**: No official report found, used web search results

## Project Structure

```
CSR_rag_intelligence/
├── app.py                    # Streamlit frontend
├── backend.py                # FastAPI backend + all logic
├── requirements.txt          # Python dependencies
├── .env.example             # Environment variables template
├── .env                     # Your actual environment variables (gitignored)
├── .gitignore               # Git ignore file
├── README.md                # This file
└── storage/                 # Temporary PDF downloads (created at runtime)
```

## API Endpoints (FastAPI)

### `GET /health`
Health check endpoint

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2025-01-03T10:30:00"
}
```

### `POST /process`
Process uploaded CSV file

**Request:**
- Content-Type: `multipart/form-data`
- Body: CSV file with `Company Name` and `Website` columns

**Response:**
```json
{
  "status": "completed",
  "total_companies": 10,
  "successful": 8,
  "failed": 2,
  "results": [...]
}
```

## Troubleshooting

### Common Issues

**1. Pinecone Index Not Found**
- Ensure you've created the index in Pinecone Console
- Verify `PINECONE_INDEX_NAME` matches your index name
- Check `PINECONE_ENVIRONMENT` is correct

**2. PDF Download Fails**
- Some websites block automated downloads
- PDFs behind login walls won't be accessible
- Check internet connection and firewall settings

**3. Scanned PDF Error**
- The system doesn't support OCR (image-based PDFs)
- Look for text-based PDF versions
- System will fall back to web search if available

**4. Rate Limiting**
- Perplexity API has rate limits
- Add delays between requests if needed
- Consider upgrading your Perplexity plan

**5. High API Costs**
- Using GPT-5-mini keeps costs low
- Each company processes ~10-20 chunks
- Monitor usage in OpenAI dashboard

## Cost Estimation

Approximate costs per company (as of January 2025):

- **Perplexity API**: $0.01 - $0.05 per company (4-5 searches)
- **OpenAI Embeddings**: $0.002 - $0.01 per company (varies by PDF size)
- **OpenAI GPT-5-mini**: $0.01 - $0.05 per company (4 extraction queries)
- **Pinecone**: Free tier covers ~100K vectors (adequate for testing)

**Total**: ~$0.03 - $0.10 per company

For 100 companies: ~$3 - $10

## Development

### Running Tests

```bash
pytest
```

### Code Structure

**backend.py** contains:
- `AppSettings`: Configuration management
- `Company`, `ReportSearchResult`, `CSRData`, `ProcessingResult`: Pydantic schemas
- `PerplexityAgent`: Handles report search
- `PDFHandler`: Downloads and parses PDFs
- `RAGPipeline`: LlamaIndex + Pinecone integration
- `process_companies()`: Orchestrator function
- FastAPI endpoints

**app.py** contains:
- Streamlit UI components
- CSV upload and validation
- Progress tracking
- Results display
- Export functionality

## Limitations

1. **No OCR Support**: Cannot process scanned/image-based PDFs
2. **English Only**: Optimized for English-language reports
3. **2024-2025 Reports**: Focuses on recent reports only
4. **Synchronous Processing**: Processes companies one at a time
5. **PDF Access**: Cannot access PDFs behind paywalls or login walls

## Future Enhancements

- [ ] Add OCR support for scanned PDFs
- [ ] Multi-language support
- [ ] Async batch processing for faster throughput
- [ ] Database for storing results
- [ ] User authentication
- [ ] Custom extraction field configuration
- [ ] Comparison view across companies
- [ ] Trend analysis over multiple years

## License

This project is provided as-is for research and educational purposes.

## Support

For issues or questions:
1. Check the Troubleshooting section
2. Review FastAPI docs at `http://localhost:8000/docs`
3. Check application logs in console output

## Credits

Built with:
- [Streamlit](https://streamlit.io/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [LlamaIndex](https://www.llamaindex.ai/)
- [Pinecone](https://www.pinecone.io/)
- [Perplexity AI](https://www.perplexity.ai/)
- [OpenAI](https://openai.com/)
