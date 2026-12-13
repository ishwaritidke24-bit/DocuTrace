# DocuTrace: Evidence-First Document Intelligence

DocuTrace is an AI-powered document intelligence system that enables users to upload PDF documents and ask questions about their content. It combines Retrieval-Augmented Generation (RAG), semantic vector search via Qdrant, Gemini embeddings, and grounded LLM generation with verbatim page-level citations.

The goal is simple: make document-based AI transparent, verifiable, and reliable.

## Features

- **PDF Upload & Validation:** Upload PDF documents (up to 10 MB and 100 pages) with incremental page extraction and chunking via PyMuPDF, supporting both synchronous uploads and asynchronous background processing with live stage polling (`GET /upload/status/{document_id}`).
- **Semantic Embeddings & Vector Storage:** Generates 768-dimensional embeddings using Google's `gemini-embedding-001` model (`RETRIEVAL_DOCUMENT` for indexing, `RETRIEVAL_QUERY` for queries) stored in Qdrant (`pdf_documents_v2` collection).
- **Hybrid Multi-Query Retrieval & Re-Ranking:** Expands user questions into targeted query formulations, merges candidates with Reciprocal Rank Fusion (RRF) and keyword signals, and filters passages against a calibrated similarity threshold (`MIN_SIMILARITY_SCORE=0.50`).
- **Evidence-Grounded Answers with Page References:** Uses `gemini-3.5-flash-lite` to generate answers strictly from retrieved excerpts, including inline `[Page N]` citations and structured `sources` metadata (`page`, `chunk`, `score`, and verbatim `text`).
- **Document Isolation & Integrity:** Enforces per-document filtering (`document_id`), deterministic UUIDv5 point IDs, completion manifests so incomplete uploads cannot be queried, and automatic Qdrant rollback on upload failure.
- **Interactive React Frontend:** A React + Vite web application (`frontend/`) for uploading PDFs, tracking multi-stage indexing progress, asking questions, and inspecting verbatim source passages and page citations.
- **Production Health Probes:** Dedicated `/health/live` (`/livez`), `/health/ready` (`/readyz`), and `/health` endpoints for container and cloud monitoring.

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn, Pydantic
- **LLM (Answer Generation):** Google Gemini (`gemini-3.5-flash-lite` via `google-genai` SDK)
- **Embeddings:** Google Gemini Embedding (`gemini-embedding-001`, 768 dimensions)
- **Vector Database:** Qdrant (`qdrant-client` — Qdrant Cloud in production; local embedded storage `./qdrant_data` permitted in explicit development mode)
- **Document Processing:** PyMuPDF (`pymupdf`)
- **Frontend:** React 19, Vite, Lucide React, GSAP, Lenis

## How It Works

1. **Upload & Validate:** The user uploads a PDF via the React frontend (`POST /upload?background=true`) or REST API. The backend validates file type, size, page count, and extractable text.
2. **Incremental Extraction & Indexing:** PyMuPDF extracts text page by page and splits it into overlapping chunks tagged with `page` and `chunk` metadata. Batches of 8 chunks are embedded with `gemini-embedding-001` (`RETRIEVAL_DOCUMENT`) and upserted into Qdrant, followed by a completion manifest.
3. **Query & Retrieval:** When a user asks a question (`POST /query`), the query is embedded with `gemini-embedding-001` (`RETRIEVAL_QUERY`), searched against Qdrant with strict `document_id` filtering, and re-ranked using multi-query RRF.
4. **Grounded Generation & Page Citations:** Up to 4 passages meeting the similarity threshold are passed to `gemini-3.5-flash-lite`. The API returns the generated `answer` with `[Page N]` references along with the `sources` array (`page`, `chunk`, `score`, `text`), which the frontend renders as inspectable citation cards. If no passages meet the relevance threshold, DocuTrace declines to guess.

## Getting Started

### Prerequisites

- Python 3.11+
- Node.js & npm (for the React frontend)
- A Google Gemini API key (`GEMINI_API_KEY`)
- A Qdrant Cloud cluster (`QDRANT_URL` and `QDRANT_API_KEY`) for production, or `ENVIRONMENT=development` for local embedded Qdrant storage

### Backend Setup

#### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd DocuTrace
```

#### 2. Create and Activate a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

#### 3. Install Backend Dependencies

```bash
python -m pip install -r requirements.txt
```

#### 4. Configure Backend Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here

# For local development with embedded Qdrant (./qdrant_data):
ENVIRONMENT=development

# Or for Qdrant Cloud (required in production):
# QDRANT_URL=https://your-cluster-id.cloud.qdrant.io:6333
# QDRANT_API_KEY=your_qdrant_api_key_here
# QDRANT_COLLECTION_NAME=pdf_documents_v2
# MIN_SIMILARITY_SCORE=0.50
# ALLOWED_ORIGINS=http://localhost:5173
```

Keep your API keys private. Never commit `.env` files to version control.

#### 5. Run the Backend API

```bash
python -m uvicorn main:app --reload
```

For production / single-worker constrained environments (as configured in `Dockerfile` and `render.yaml`):

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
```

Once the server starts, open:

- API documentation (Swagger UI): `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### Frontend Setup

#### 1. Install Frontend Dependencies

```bash
cd frontend
npm install
```

#### 2. Configure Frontend Environment Variables (Optional)

In `frontend/.env`, set `VITE_API_URL` to point to your local or deployed backend (if omitted, `frontend/src/App.jsx` defaults to `https://docutrace-api-z7xd.onrender.com`):

```env
VITE_API_URL=http://127.0.0.1:8000
```

#### 3. Run the Frontend Development Server

```bash
npm run dev
```

Open the local Vite URL printed in the terminal (typically `http://localhost:5173`).

## Project Structure

```text
DocuTrace/
├── main.py                  # FastAPI application, endpoints, chunking, and RRF retrieval
├── llm_service.py           # Grounded answer generation using gemini-3.5-flash-lite
├── search_engine.py         # Gemini embedding (gemini-embedding-001) and Qdrant indexing/search
├── requirements.txt         # Backend Python dependencies
├── Dockerfile               # Container image configuration
├── render.yaml              # Render deployment blueprint
├── vercel.json              # Vercel routing configuration
├── api/
│   └── index.py             # Serverless/API entrypoint
├── frontend/                # React + Vite web application
│   ├── src/
│   │   ├── App.jsx          # Upload, polling, querying, and citation UI
│   │   ├── main.jsx
│   │   └── index.css
│   ├── package.json
│   └── vite.config.js
├── .env                     # Local backend environment variables (not committed)
└── README.md
```

## Project Goals

- Improve the reliability of document-based question answering with evidence-first retrieval.
- Ground every generated response in retrieved document excerpts with verifiable page and chunk references.
- Operate within constrained cloud memory limits (512 MB RAM) by offloading both embedding and LLM inference to Gemini APIs and vector storage to Qdrant Cloud.

## Future Improvements

- Multi-document querying and side-by-side document comparison.
- User authentication and persistent document workspaces.
- OCR support for scanned or image-only PDFs.

## Author

Developed by **Ishwari Tidke**.
