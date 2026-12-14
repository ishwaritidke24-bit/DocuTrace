import asyncio
from contextlib import asynccontextmanager
import gc
import math
import os
import re
import sys
import threading
import time
import uuid
from dotenv import load_dotenv

load_dotenv()

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import logging
import pymupdf
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from qdrant_client.http.exceptions import UnexpectedResponse

logger = logging.getLogger("docutrace")

from llm_service import generate_answer
from search_engine import (
    index_chunk_batch,
    index_chunks,
    search_chunks,
    delete_document_chunks,
    verify_qdrant_connection,
    is_explicit_development_mode,
    get_qdrant_client,
    mark_document_completed,
    is_document_ready,
    log_stage,
    COLLECTION_NAME,
    VECTOR_SIZE,
    embed_query,
)
from fastapi.responses import JSONResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup validation of environment and critical configuration
    print("[DocuTrace Startup] Validating runtime configuration...")
    is_dev = is_explicit_development_mode()
    gemini_key = os.getenv("GEMINI_API_KEY")
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")

    if not gemini_key:
        if not is_dev:
            raise RuntimeError("Production configuration error: GEMINI_API_KEY is required in production.")
        print("[DocuTrace WARNING] GEMINI_API_KEY is not configured! Question-answering will fail.")
    else:
        print("[DocuTrace OK] GEMINI_API_KEY is configured.")

    if not is_dev:
        if not qdrant_url or not qdrant_api_key:
            raise RuntimeError(
                "Production configuration error: QDRANT_URL and QDRANT_API_KEY are required in production. "
                "Local embedded Qdrant (./qdrant_data) is disabled to prevent silent data loss on ephemeral "
                "filesystems and container memory exhaustion. "
                "Please configure QDRANT_URL and QDRANT_API_KEY in Render Dashboard -> Environment."
            )
        print(f"[DocuTrace OK] QDRANT_URL is set: {qdrant_url}")
        try:
            cli = get_qdrant_client()
            status = verify_qdrant_connection(cli)
            print(
                f"[DocuTrace OK] Connected to Qdrant Cloud (collections: {status['collections_count']}, "
                f"latency: {status['latency_ms']}ms)."
            )
        except Exception as exc:
            # Log the error and keep the server alive so /health/live stays 200
            # and /health/ready reports 503 with the exact Qdrant error instead of
            # crashing Uvicorn with exit status 3 in a Render restart loop.
            print(
                f"[DocuTrace ERROR] Qdrant Cloud connection check failed during startup: {exc}. "
                "Server will start in degraded mode; /health/ready will report 503 until Qdrant Cloud is reachable.",
                flush=True,
            )
    else:
        print("[DocuTrace] Running in explicit development mode. Local embedded Qdrant (./qdrant_data) permitted.")
        try:
            verify_qdrant_connection()
        except Exception as exc:
            print(f"[DocuTrace WARNING] Qdrant verification returned: {exc}")

    yield


app = FastAPI(title="DocuTrace API", lifespan=lifespan)

raw_origins = os.getenv("ALLOWED_ORIGINS") or os.getenv("FRONTEND_URL", "")
configured_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "https://docu-trace-rust.vercel.app",
]

allowed_origins = list(dict.fromkeys(default_origins + configured_origins))
allow_all = "*" in allowed_origins or raw_origins.strip() == "*"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if allow_all else allowed_origins,
    allow_origin_regex=None if allow_all else r"https://.*\.vercel\.app",
    allow_credentials=not allow_all,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Upload and resource limits for constrained hosting (e.g. Render 512MB RAM)
MAX_PDF_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_PDF_PAGES = 100
MAX_CHUNKS = 1500
BATCH_SIZE = 8
UPLOAD_TIMEOUT_SECONDS = 120.0

# Concurrency lock to prevent multiple heavy PDF processing tasks from exceeding memory limits
_upload_lock = threading.Lock()
_query_semaphore = threading.BoundedSemaphore(5)


def get_query_semaphore() -> threading.BoundedSemaphore:
    """Obtain the query concurrency semaphore (max 5 concurrent queries)."""
    return _query_semaphore


def get_upload_lock() -> threading.Lock:
    """Obtain the upload concurrency lock."""
    return _upload_lock


# In-memory registry for tracking live upload jobs and multi-stage status
_upload_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def get_upload_job(document_id: str) -> dict | None:
    """Retrieve a copy of the live upload job record."""
    with _jobs_lock:
        job = _upload_jobs.get(document_id)
        return dict(job) if job is not None else None


def update_upload_job(document_id: str, **kwargs) -> None:
    """Thread-safe update of an active upload job's stage, progress, or timings."""
    with _jobs_lock:
        if document_id in _upload_jobs:
            job = _upload_jobs[document_id]
            for key, val in kwargs.items():
                if key == "progress" and isinstance(val, dict):
                    job.setdefault("progress", {}).update(val)
                elif key == "timings" and isinstance(val, dict):
                    job.setdefault("timings", {}).update(val)
                else:
                    job[key] = val
            job["updated_at"] = time.time()


def register_upload_job(document_id: str, filename: str, req_id: str = "") -> dict:
    """Register a new asynchronous background upload job."""
    job = {
        "document_id": document_id,
        "req_id": req_id,
        "filename": filename,
        "status": "processing",
        "stage": "uploading",
        "message": "Upload received. Initializing processing...",
        "progress": {
            "pages_total": 0,
            "pages_extracted": 0,
            "chunks_total": 0,
            "chunks_indexed": 0,
            "current_batch": 0,
            "total_batches": 0,
        },
        "timings": {
            "received_at": time.time(),
        },
        "chunks_indexed": 0,
        "error": None,
        "created_at": time.time(),
        "updated_at": time.time(),
    }
    with _jobs_lock:
        # Prune jobs older than 1 hour to prevent unbounded memory growth
        cutoff = time.time() - 3600
        expired = [k for k, v in _upload_jobs.items() if v.get("created_at", 0) < cutoff]
        for k in expired:
            _upload_jobs.pop(k, None)
        _upload_jobs[document_id] = job
    return job

# Retrieval settings
RETRIEVAL_LIMIT = 8
MAX_SOURCE_PASSAGES = 4

# Calibrated threshold for Gemini gemini-embedding-001 (768-dim cosine similarity)
# Relevant clauses score 0.63–0.85; irrelevant/unrelated queries score 0.40–0.47.
MIN_SIMILARITY_SCORE = float(os.getenv("MIN_SIMILARITY_SCORE", "0.50"))


class QueryRequest(BaseModel):
    document_id: str
    question: str


# ---------------------------------------------------------
# TEXT EXTRACTION AND CHUNKING
# ---------------------------------------------------------

def _split_long_block(text: str, max_chars: int) -> list[str]:
    """Split oversized lines at sentence or word boundaries."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    pieces = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""

            words = sentence.split()
            word_block = ""

            for word in words:
                if len(word) > max_chars:
                    if word_block:
                        pieces.append(word_block)
                        word_block = ""

                    # Extremely long tokens are rare, but avoid infinite loops.
                    for start in range(0, len(word), max_chars):
                        pieces.append(word[start:start + max_chars])

                elif not word_block:
                    word_block = word

                elif len(word_block) + len(word) + 1 <= max_chars:
                    word_block += " " + word

                else:
                    pieces.append(word_block)
                    word_block = word

            if word_block:
                pieces.append(word_block)

        elif not current:
            current = sentence

        elif len(current) + len(sentence) + 1 <= max_chars:
            current += " " + sentence

        else:
            pieces.append(current)
            current = sentence

    if current:
        pieces.append(current)

    return pieces


def _overlap_tail(text: str, overlap: int) -> str:
    """Return a word-aligned trailing overlap from the preceding chunk."""
    if overlap <= 0 or not text:
        return ""

    tail = text[-overlap:]

    # Avoid starting the overlap halfway through a word.
    first_space = tail.find(" ")
    if first_space != -1:
        tail = tail[first_space + 1:]

    return tail.strip()


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 180,
) -> list[str]:
    """
    Create overlapping, paragraph/line-aware chunks.

    The chunker preserves headings and list lines where possible,
    avoids arbitrary character cuts, and joins hyphenated words
    split across PDF line breaks.
    """
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap.")

    if not text or not text.strip():
        return []

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Repair words split by PDF line wrapping, such as:
    # "authenti-\ncation" -> "authentication"
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)

    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.split("\n")
    ]

    units = []

    for line in lines:
        if not line:
            continue

        units.extend(_split_long_block(line, chunk_size))

    chunks = []
    current = ""

    for unit in units:
        if not current:
            current = unit
            continue

        if len(current) + len(unit) + 1 <= chunk_size:
            current += "\n" + unit
            continue

        chunks.append(current.strip())

        carry = _overlap_tail(current, overlap)

        # Keep the overlap and next unit within the chunk size.
        allowed_overlap = max(0, chunk_size - len(unit) - 1)

        if len(carry) > allowed_overlap:
            carry = _overlap_tail(current, allowed_overlap)

        current = f"{carry}\n{unit}" if carry else unit

    if current.strip():
        chunks.append(current.strip())

    return chunks


# ---------------------------------------------------------
# SEARCH RESULT NORMALIZATION
# ---------------------------------------------------------

def _result_text(result: dict) -> str:
    """Extract the text from common search-result structures."""
    metadata = result.get("metadata") or {}
    payload = result.get("payload") or {}

    return str(
        result.get("text")
        or result.get("content")
        or result.get("page_content")
        or result.get("chunk_text")
        or result.get("passage")
        or metadata.get("text")
        or metadata.get("content")
        or payload.get("text")
        or payload.get("content")
        or ""
    ).strip()


def _normalise_result(result: dict) -> dict | None:
    """Normalize a retriever result while preserving its original fields."""
    if not isinstance(result, dict):
        return None

    text = _result_text(result)

    if not text:
        return None

    metadata = result.get("metadata") or {}
    payload = result.get("payload") or {}

    raw_score = (
        result.get("score")
        if result.get("score") is not None
        else result.get("similarity")
    )

    if raw_score is None:
        raw_score = metadata.get(
            "score",
            payload.get("score"),
        )

    try:
        score = float(raw_score) if raw_score is not None else None
        if score is not None and not math.isfinite(score):
            score = None
    except (TypeError, ValueError):
        score = None

    page = (
        result.get("page")
        or result.get("page_number")
        or metadata.get("page")
        or metadata.get("page_number")
        or payload.get("page")
        or payload.get("page_number")
    )

    chunk = (
        result.get("chunk")
        or result.get("chunk_id")
        or metadata.get("chunk")
        or metadata.get("chunk_id")
        or payload.get("chunk")
        or payload.get("chunk_id")
    )

    normalized = dict(result)
    normalized["text"] = text
    normalized["page"] = page
    normalized["chunk"] = chunk
    normalized["score"] = score

    return normalized


# ---------------------------------------------------------
# QUERY EXPANSION
# ---------------------------------------------------------

def _query_variants(question: str) -> list[str]:
    """
    Create targeted search formulations based on user intent.

    These are additional retrieval queries, not generated answers.
    """
    lower = question.lower()
    variants = [question.strip()]

    purpose_question = bool(
        re.search(
            r"\b(purpose|objective|overview|about|main aim|main idea)\b",
            lower,
        )
    )

    summary_question = bool(
        re.search(
            r"\b(summar|summary|key points|main findings|conclusion)\b",
            lower,
        )
    )

    obligation_question = bool(
        re.search(
            r"\b(obligation|responsibilit|requirement|duties|must|shall)\b",
            lower,
        )
    )

    date_question = bool(
        re.search(
            r"\b(date|deadline|when|expires|expiration|time period)\b",
            lower,
        )
    )

    vulnerability_question = bool(
        re.search(
            r"\b(vulnerabilit|security|severity|attack|impact|root cause)\b",
            lower,
        )
    )

    if purpose_question:
        variants.extend([
            "executive summary purpose objective overview main aim",
            "report title primary finding core issue document overview",
        ])

    if summary_question:
        variants.extend([
            "executive summary key findings main points conclusion",
            "main issue root cause impact and recommendations",
        ])

    if obligation_question:
        variants.extend([
            "obligations responsibilities requirements duties actions required",
            "shall must should required actions commitments and conditions",
        ])

    if date_question:
        variants.extend([
            "dates deadlines effective date expiry and time periods",
        ])

    if vulnerability_question:
        variants.extend([
            "security finding vulnerability severity impact root cause",
            "proof of concept reproduction steps remediation recommendations",
        ])

    # Preserve ordering while removing duplicates.
    return list(dict.fromkeys(
        value.strip()
        for value in variants
        if value and value.strip()
    ))


# ---------------------------------------------------------
# MULTI-QUERY RETRIEVAL AND RE-RANKING
# ---------------------------------------------------------

def retrieve_reranked(
    question: str,
    document_id: str,
    limit: int = RETRIEVAL_LIMIT,
) -> list[dict]:
    """
    Retrieve candidates using several query formulations, merge duplicate
    passages, and rank them using Reciprocal Rank Fusion (RRF).

    This avoids relying entirely on the ranking from one semantic query.
    """
    lower_question = question.lower()

    purpose_question = bool(
        re.search(
            r"\b(purpose|objective|overview|about|main aim|main idea)\b",
            lower_question,
        )
    )

    summary_question = bool(
        re.search(
            r"\b(summar|summary|main findings|key points|conclusion)\b",
            lower_question,
        )
    )

    obligation_question = bool(
        re.search(
            r"\b(obligation|responsibilit|requirement|duties|must|shall)\b",
            lower_question,
        )
    )

    date_question = bool(
        re.search(
            r"\b(date|deadline|when|expires|expiration|time period)\b",
            lower_question,
        )
    )

    stopwords = {
        "the", "and", "for", "that", "this", "with", "from",
        "what", "which", "when", "where", "who", "how", "does",
        "can", "are", "was", "were", "you", "your", "into",
        "about", "have", "has", "its", "document", "please",
        "summarise", "summarize",
    }

    question_words = {
        word
        for word in re.findall(r"[a-z0-9]+", lower_question)
        if len(word) > 2 and word not in stopwords
    }

    candidates = {}

    for query_index, query in enumerate(_query_variants(question)):
        matches = search_chunks(
            question=query,
            document_id=document_id,
            limit=limit,
        )

        seen_in_query = set()

        for rank, raw_result in enumerate(matches or [], start=1):
            result = _normalise_result(raw_result)

            if not result:
                continue

            text = result["text"]
            page = result.get("page")

            normalized_text = re.sub(
                r"\s+",
                " ",
                text,
            ).strip().casefold()

            # Deduplicate overlapping/duplicate retrievals while keeping
            # repeated identical passages on different pages distinct.
            key = f"{page}:{normalized_text}"

            if key in seen_in_query:
                continue

            seen_in_query.add(key)

            if key not in candidates:
                candidates[key] = dict(result)
                candidates[key]["_rrf_score"] = 0.0
                candidates[key]["_best_raw_score"] = result.get("score")

            candidate = candidates[key]

            # Give the original question slightly more influence than
            # its expanded formulations.
            weight = 1.5 if query_index == 0 else 1.0

            candidate["_rrf_score"] += weight / (60 + rank)

            # Keep the best observed raw similarity score for the passage.
            score = result.get("score")
            previous_score = candidate.get("_best_raw_score")

            if score is not None and (
                previous_score is None or score > previous_score
            ):
                candidate["_best_raw_score"] = score
                candidate["score"] = score

    ranked = []

    for result in candidates.values():
        text = result["text"]
        lower_text = text.lower()

        text_words = set(
            re.findall(r"[a-z0-9]+", lower_text)
        )

        lexical_overlap = (
            len(question_words & text_words) / len(question_words)
            if question_words
            else 0.0
        )

        # RRF provides the main ranking signal. Lexical overlap is a
        # small additional signal, not a replacement for semantic search.
        final_score = (
            result["_rrf_score"]
            + 0.02 * lexical_overlap
        )

        # Prefer sections likely to directly answer the specific question.
        if purpose_question and re.search(
            r"executive summary|overview|purpose|objective|"
            r"introduction|report title|security finding|"
            r"primary finding",
            lower_text,
        ):
            final_score += 0.06

        if summary_question and re.search(
            r"executive summary|key findings|main findings|"
            r"conclusion|overview|summary",
            lower_text,
        ):
            final_score += 0.025

        if obligation_question and re.search(
            r"obligation|responsibilit|requirement|must|shall|"
            r"remediation|recommendation|mitigation|action required",
            lower_text,
        ):
            final_score += 0.025

        if date_question and re.search(
            r"\b(20\d{2}|deadline|expires|expiration|effective date|"
            r"within|days|months|years)\b",
            lower_text,
        ):
            final_score += 0.025

        result["retrieval_score"] = final_score
        ranked.append(result)

    ranked.sort(
        key=lambda item: item["retrieval_score"],
        reverse=True,
    )

    # Remove private ranking fields before passing results to other layers.
    cleaned = []

    for result in ranked:
        result = dict(result)
        result.pop("_rrf_score", None)
        result.pop("_best_raw_score", None)
        cleaned.append(result)

    return cleaned[:limit]


# ---------------------------------------------------------
# INCREMENTAL EXTRACTION AND STREAM INDEXING
# ---------------------------------------------------------

def _stream_and_index_pdf(
    document: pymupdf.Document,
    document_id: str,
    batch_size: int = BATCH_SIZE,
    max_chunks: int = MAX_CHUNKS,
    start_time: float | None = None,
    timeout_seconds: float = UPLOAD_TIMEOUT_SECONDS,
    req_id: str = "",
    timings_out: dict | None = None,
) -> int:
    """
    Incrementally extract text and index chunks page-by-page in small batches.
    Releases memory after each batch to prevent memory spikes on constrained instances.
    Enforces maximum chunk limits and request timeouts.
    """
    total_indexed = 0
    batch = []
    page_count = len(document)
    extract_time_acc = 0.0

    update_upload_job(
        document_id,
        stage="extracting",
        message=f"Extracting text from {page_count} pages...",
        progress={"pages_total": page_count, "pages_extracted": 0, "chunks_indexed": 0},
    )

    for page_number in range(page_count):
        if start_time is not None and (time.time() - start_time) > timeout_seconds:
            raise HTTPException(
                status_code=504,
                detail="PDF processing timed out. Please try uploading a smaller document.",
            )

        t0_page = time.perf_counter()
        page = document[page_number]
        # sort=True requests text in a more natural reading order.
        page_text = page.get_text("text", sort=True).strip()
        dur_page = (time.perf_counter() - t0_page) * 1000.0
        extract_time_acc += dur_page

        log_stage(5, "Page extraction completed", req_id, document_id, dur_page, f"Page {page_number + 1}/{page_count} ({len(page_text)} chars)")
        update_upload_job(
            document_id,
            stage="extracting",
            message=f"Extracted page {page_number + 1} of {page_count}...",
            progress={"pages_total": page_count, "pages_extracted": page_number + 1, "chunks_indexed": total_indexed},
        )

        if not page_text:
            continue

        t0_chunk = time.perf_counter()
        page_chunks = chunk_text(page_text)
        dur_chunk = (time.perf_counter() - t0_chunk) * 1000.0
        log_stage(6, "Text chunking completed", req_id, document_id, dur_chunk, f"Page {page_number + 1}: {len(page_chunks)} chunks")

        for chunk_number, chunk in enumerate(page_chunks, start=1):
            batch.append({
                "page": page_number + 1,
                "chunk": chunk_number,
                "text": chunk,
            })

            if len(batch) >= batch_size:
                if total_indexed + len(batch) > max_chunks:
                    raise HTTPException(
                        status_code=413,
                        detail=f"PDF exceeds the maximum chunk limit of {max_chunks} chunks. Please upload a smaller document.",
                    )
                batch_num = (total_indexed // batch_size) + 1
                update_upload_job(
                    document_id,
                    stage="embedding",
                    message=f"Generating embeddings & indexing batch {batch_num}...",
                    progress={"pages_total": page_count, "pages_extracted": page_number + 1, "chunks_indexed": total_indexed, "current_batch": batch_num},
                )
                try:
                    index_chunk_batch(
                        batch,
                        document_id,
                        req_id=req_id,
                        batch_idx=batch_num,
                        timings_out=timings_out,
                    )
                except TypeError:
                    index_chunk_batch(batch, document_id)
                total_indexed += len(batch)
                batch.clear()

    if batch:
        if total_indexed + len(batch) > max_chunks:
            raise HTTPException(
                status_code=413,
                detail=f"PDF exceeds the maximum chunk limit of {max_chunks} chunks. Please upload a smaller document.",
            )
        batch_num = (total_indexed // batch_size) + 1
        update_upload_job(
            document_id,
            stage="embedding",
            message=f"Generating embeddings & indexing final batch ({len(batch)} chunks)...",
            progress={"pages_total": page_count, "pages_extracted": page_count, "chunks_indexed": total_indexed, "current_batch": batch_num},
        )
        try:
            index_chunk_batch(
                batch,
                document_id,
                req_id=req_id,
                batch_idx=batch_num,
                timings_out=timings_out,
            )
        except TypeError:
            index_chunk_batch(batch, document_id)
        total_indexed += len(batch)
        batch.clear()

    if timings_out is not None:
        timings_out["extraction_ms"] = round(extract_time_acc, 2)

    return total_indexed


def process_pdf_upload(
    content: bytes,
    filename: str,
    document_id: str | None = None,
    req_id: str = "",
) -> dict:
    """
    Validate, stream, and index an uploaded PDF document.
    Releases raw bytes and PDF document resources promptly to stay within memory limits.
    Prevents stale chunks on re-upload and marks document completed via manifest.
    """
    if not req_id:
        req_id = str(uuid.uuid4())[:8]

    t0_req = time.perf_counter()
    log_stage(1, "Request received", req_id, document_id or "", None, f"File: {filename} ({len(content)} bytes)")

    t0_val = time.perf_counter()
    if not filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file.",
        )

    if len(content) > MAX_PDF_SIZE:
        raise HTTPException(
            status_code=413,
            detail="PDF must be 10 MB or smaller.",
        )

    if len(content) < 4 or b"%PDF-" not in content[:1024]:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid PDF.",
        )
    dur_val = (time.perf_counter() - t0_val) * 1000.0

    document = None
    if not document_id:
        document_id = str(uuid.uuid4())
    else:
        # Re-upload: purge any existing chunks and manifest to prevent stale chunks
        delete_document_chunks(document_id)

    log_stage(3, "File validation completed", req_id, document_id, dur_val, f"Validation passed ({len(content)} bytes)")

    indexed_count = 0
    start_time = time.time()
    t0_open = time.perf_counter()

    try:
        try:
            document = pymupdf.open(
                stream=content,
                filetype="pdf",
            )
        except Exception as exc:
            print("[DocuTrace] PDF opening failed:", repr(exc))
            raise HTTPException(
                status_code=400,
                detail="Could not read this PDF.",
            ) from exc
        finally:
            del content  # Immediately free raw bytes buffer

        dur_open = (time.perf_counter() - t0_open) * 1000.0
        log_stage(4, "PDF opened", req_id, document_id, dur_open, f"{len(document)} pages detected")

        if document.is_encrypted:
            raise HTTPException(
                status_code=400,
                detail="Password-protected or encrypted PDFs are not supported.",
            )

        page_count = len(document)
        if page_count == 0:
            raise HTTPException(
                status_code=422,
                detail="The PDF contains no pages.",
            )

        if page_count > MAX_PDF_PAGES:
            raise HTTPException(
                status_code=413,
                detail=f"PDF exceeds the maximum limit of {MAX_PDF_PAGES} pages (uploaded file has {page_count} pages).",
            )

        timings = {
            "validation_ms": round(dur_val, 2),
            "pdf_opened_ms": round(dur_open, 2),
            "extraction_ms": 0.0,
            "embedding_ms": 0.0,
            "upsert_ms": 0.0,
            "manifest_ms": 0.0,
            "total_duration_ms": 0.0,
        }

        # Process incrementally in batches of 8 with deadline checking
        indexed_count = _stream_and_index_pdf(
            document,
            document_id,
            BATCH_SIZE,
            MAX_CHUNKS,
            start_time=start_time,
            timeout_seconds=UPLOAD_TIMEOUT_SECONDS,
            req_id=req_id,
            timings_out=timings,
        )

        if indexed_count == 0:
            raise HTTPException(
                status_code=422,
                detail="No extractable text found. Scanned PDFs need OCR.",
            )

        # Commit document manifest: marks document as complete and ready for querying
        update_upload_job(
            document_id,
            stage="finalizing",
            message="Writing completion manifest...",
            progress={"chunks_indexed": indexed_count},
        )
        try:
            dur_manifest = mark_document_completed(document_id, total_chunks=indexed_count, req_id=req_id)
        except TypeError:
            dur_manifest = mark_document_completed(document_id, total_chunks=indexed_count)
        timings["manifest_ms"] = round(dur_manifest, 2)

        total_dur = (time.perf_counter() - t0_req) * 1000.0
        timings["total_duration_ms"] = round(total_dur, 2)
        log_stage(11, "Upload response returned", req_id, document_id, total_dur, f"Successfully indexed {indexed_count} chunks")

        update_upload_job(
            document_id,
            status="completed",
            stage="completed",
            message="Upload successful!",
            chunks_indexed=indexed_count,
            timings=timings,
        )

    except HTTPException as exc:
        update_upload_job(
            document_id,
            status="failed",
            stage="failed",
            error=exc.detail,
            message=exc.detail,
        )
        try:
            delete_document_chunks(document_id)
        except Exception:
            pass
        raise
    except Exception as exc:
        print("[DocuTrace] Upload failed:", repr(exc))
        update_upload_job(
            document_id,
            status="failed",
            stage="failed",
            error=str(exc),
            message="Could not index the PDF.",
        )
        try:
            delete_document_chunks(document_id)
        except Exception:
            pass
        raise HTTPException(
            status_code=500,
            detail="Could not index the PDF.",
        ) from exc
    finally:
        if document is not None:
            try:
                document.close()
            except Exception:
                pass
            del document
        gc.collect()

    print(
        f"[DocuTrace] Indexed {indexed_count} chunks "
        f"for document {document_id}"
    )

    return {
        "message": "PDF uploaded and indexed successfully",
        "filename": filename,
        "document_id": document_id,
        "chunks_indexed": indexed_count,
        "timings": timings,
    }


# ---------------------------------------------------------
# API ROUTES
# ---------------------------------------------------------

@app.get("/")
def home():
    return {"message": "DocuTrace API is running"}


@app.get("/health/live")
@app.get("/livez")
async def liveness():
    """
    Liveness probe: returns HTTP 200 immediately on the main asyncio event loop.
    Never touches the threadpool or database; stays responsive during heavy operations.
    """
    return {"status": "alive"}


@app.get("/health/ready")
@app.get("/readyz")
def readiness():
    """
    Readiness probe: actively verifies communication with Qdrant Cloud and Gemini configuration.
    FastAPI runs synchronous def routes in Starlette's threadpool worker threads (run_in_threadpool),
    guaranteeing that synchronous Qdrant connectivity checks never block the main asyncio event loop.
    Fails with HTTP 503 Service Unavailable if Qdrant is unreachable.
    """
    is_dev = is_explicit_development_mode()
    gemini_key = bool(os.getenv("GEMINI_API_KEY"))

    try:
        qdrant_status = verify_qdrant_connection()
        qdrant_ready = True
        qdrant_err = None
    except Exception as exc:
        qdrant_ready = False
        qdrant_status = {"mode": "unknown", "status": "disconnected"}
        qdrant_err = str(exc)

    ready = qdrant_ready and (gemini_key or is_dev)

    resp_body = {
        "status": "ready" if ready else "not_ready",
        "qdrant": {
            "connected": qdrant_ready,
            "mode": qdrant_status.get("mode"),
            "latency_ms": qdrant_status.get("latency_ms"),
            "error": qdrant_err,
        },
        "gemini": {
            "configured": gemini_key,
        },
        "environment": "development" if is_dev else "production",
    }

    if not ready:
        return JSONResponse(status_code=503, content=resp_body)
    return resp_body


@app.get("/health")
def health_check():
    """
    Comprehensive health check. Sanitized to never expose API keys or credentials.
    Runs in Starlette's worker threadpool so database checks never block the asyncio event loop.
    """
    is_dev = is_explicit_development_mode()
    qdrant_url = os.getenv("QDRANT_URL")
    gemini_configured = bool(os.getenv("GEMINI_API_KEY"))

    try:
        qdrant_status = verify_qdrant_connection()
        qdrant_connected = True
    except Exception:
        qdrant_status = {"mode": "cloud" if qdrant_url else "local_embedded"}
        qdrant_connected = False

    # Mask Qdrant URL (strip any credentials or query tokens)
    sanitized_url = None
    if qdrant_url:
        try:
            from urllib.parse import urlparse
            parsed = urlparse(qdrant_url)
            port_suffix = f":{parsed.port}" if parsed.port else ""
            sanitized_url = f"{parsed.scheme}://{parsed.hostname}{port_suffix}"
        except Exception:
            sanitized_url = "configured"
    else:
        sanitized_url = "local:./qdrant_data"

    return {
        "status": "healthy" if qdrant_connected else "degraded",
        "environment": "development" if is_dev else "production",
        "gemini_configured": gemini_configured,
        "qdrant": {
            "connected": qdrant_connected,
            "mode": qdrant_status.get("mode", "cloud" if qdrant_url else "local_embedded"),
            "endpoint": sanitized_url,
            "warning": (
                "Ephemeral storage: data lost on restart"
                if (not qdrant_url and not is_dev)
                else None
            ),
        },
        "limits": {
            "max_pdf_size_bytes": MAX_PDF_SIZE,
            "max_pdf_pages": MAX_PDF_PAGES,
            "max_chunks": MAX_CHUNKS,
            "batch_size": BATCH_SIZE,
            "upload_timeout_seconds": UPLOAD_TIMEOUT_SECONDS,
        },
    }


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...), background: bool = False):
    """
    Handle PDF upload.
    Supports both synchronous processing (default for testing/scripts)
    and asynchronous background processing (?background=true for UI with status polling).
    """
    req_id = str(uuid.uuid4())[:8]
    log_stage(1, "Request received", req_id, "", None, f"File: {file.filename or 'unnamed'} (background={background})")

    # Read the raw bytes safely from underlying file handle
    try:
        if hasattr(file, "file") and hasattr(file.file, "read"):
            content = file.file.read(MAX_PDF_SIZE + 1)
        else:
            content = file.file.read()
    finally:
        try:
            if hasattr(file, "file") and hasattr(file.file, "close"):
                file.file.close()
            else:
                file.close()
        except Exception:
            pass

    filename = file.filename or ""

    # Fast validation before dispatching to background or lock
    if not filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file.",
        )

    if len(content) > MAX_PDF_SIZE:
        raise HTTPException(
            status_code=413,
            detail="PDF must be 10 MB or smaller.",
        )

    if len(content) < 4 or b"%PDF-" not in content[:1024]:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid PDF.",
        )

    document_id = str(uuid.uuid4())

    if background:
        # Register the upload job
        register_upload_job(document_id, filename, req_id)

        def _run_bg_upload():
            t0_lock = time.perf_counter()
            if not _upload_lock.acquire(blocking=True, timeout=UPLOAD_TIMEOUT_SECONDS):
                update_upload_job(
                    document_id,
                    status="failed",
                    stage="failed",
                    error="Server busy: upload lock could not be acquired within deadline.",
                    message="Server busy. Please try uploading again shortly.",
                )
                return

            dur_lock = (time.perf_counter() - t0_lock) * 1000.0
            log_stage(2, "Upload lock acquired", req_id, document_id, dur_lock, "Background worker acquired upload lock")
            try:
                process_pdf_upload(content, filename, document_id=document_id, req_id=req_id)
            except Exception as exc:
                print(f"[DocuTrace] Background upload job {document_id} failed: {exc}")
                err_detail = getattr(exc, "detail", None) or str(exc) or "PDF processing failed."
                current_job = get_upload_job(document_id)
                if current_job and current_job.get("status") != "failed":
                    update_upload_job(
                        document_id,
                        status="failed",
                        stage="failed",
                        error=err_detail,
                        message=err_detail,
                    )
            finally:
                _upload_lock.release()

        bg_thread = threading.Thread(target=_run_bg_upload, daemon=True)
        bg_thread.start()

        return JSONResponse(
            status_code=202,
            content={
                "message": "PDF upload accepted. Processing started.",
                "document_id": document_id,
                "status": "processing",
                "stage": "uploading",
                "filename": filename,
            },
        )

    # Synchronous processing path
    t0_lock = time.perf_counter()
    if not _upload_lock.acquire(blocking=True, timeout=30.0):
        raise HTTPException(
            status_code=429,
            detail="The server is busy processing another document upload. Please try again shortly.",
        )

    dur_lock = (time.perf_counter() - t0_lock) * 1000.0
    log_stage(2, "Upload lock acquired", req_id, document_id, dur_lock, "Synchronous request acquired upload lock")
    try:
        return process_pdf_upload(content, filename, document_id=document_id, req_id=req_id)
    finally:
        _upload_lock.release()


@app.get("/upload/status/{document_id}")
def get_upload_status(document_id: str):
    """Query live stage-by-stage processing progress and metrics for an uploaded document."""
    job = get_upload_job(document_id)
    if not job:
        # Check if document was completed previously and exists in Qdrant
        if is_document_ready(document_id):
            return {
                "document_id": document_id,
                "status": "completed",
                "stage": "completed",
                "message": "Document is indexed and ready for querying.",
                "chunks_indexed": None,
            }
        raise HTTPException(status_code=404, detail="Upload job not found.")
    return job


@app.post("/query")
def query_document(request: QueryRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    if not request.document_id or not request.document_id.strip():
        raise HTTPException(
            status_code=400,
            detail="Document ID cannot be empty.",
        )

    if not _query_semaphore.acquire(blocking=True, timeout=15.0):
        raise HTTPException(
            status_code=429,
            detail="The server is busy processing other queries. Please try again in a few moments.",
        )

    try:
        try:
            results = retrieve_reranked(
                question=question,
                document_id=request.document_id.strip(),
                limit=RETRIEVAL_LIMIT,
            )
        except UnexpectedResponse as exc:
            status_code = getattr(exc, "status_code", None)
            reason_phrase = getattr(exc, "reason_phrase", "")
            raw_content = getattr(exc, "content", b"")
            content_str = (
                raw_content.decode("utf-8", errors="replace")
                if isinstance(raw_content, bytes)
                else str(raw_content)
            )
            logger.exception(
                f"[DocuTrace Qdrant Error] Class: {exc.__class__.__name__} | Status: {status_code} ({reason_phrase})\n"
                f"  Response Body: {content_str}\n"
                f"  Context: document_id={request.document_id}, collection={COLLECTION_NAME}"
            )
            print(
                f"[DocuTrace Qdrant Error] Class: {exc.__class__.__name__} | Status: {status_code} ({reason_phrase})\n"
                f"  Response Body: {content_str}\n"
                f"  Context: document_id={request.document_id}",
                flush=True,
            )
            raise HTTPException(
                status_code=500,
                detail=f"Document search failed: Qdrant [{status_code}] {reason_phrase} - {content_str}",
            ) from exc
        except Exception as exc:
            logger.exception(f"[DocuTrace Document search failed]: {exc}")
            print(f"[DocuTrace] Document search failed: {type(exc).__name__}: {exc}", flush=True)
            raise HTTPException(
                status_code=500,
                detail=f"Document search failed: {type(exc).__name__}: {exc}",
            ) from exc

        clean_q = question.encode("ascii", errors="replace").decode("ascii")
        print(f"\n[DocuTrace] Question: {clean_q}")
        print(f"[DocuTrace] Reranked candidates: {len(results)}")

        for result in results[:5]:
            raw_preview = result.get("text", "")[:180]
            safe_preview = raw_preview.encode("ascii", errors="replace").decode("ascii")
            try:
                print({
                    "page": result.get("page"),
                    "chunk": result.get("chunk"),
                    "similarity_score": result.get("score"),
                    "retrieval_score": round(
                        result.get("retrieval_score", 0.0),
                        6,
                    ),
                    "preview": safe_preview,
                })
            except Exception:
                pass

        if not results:
            gc.collect()
            return {
                "question": question,
                "message": "No matching passages found for this document.",
                "sources": [],
            }

        # Apply the provisional raw-score gate after ranking.
        relevant_results = [
            result
            for result in results
            if (
                result.get("score") is None
                or result["score"] >= MIN_SIMILARITY_SCORE
            )
        ][:MAX_SOURCE_PASSAGES]

        if not relevant_results:
            gc.collect()
            return {
                "question": question,
                "message": (
                    "I couldn't find sufficiently relevant information "
                    "in this document to answer confidently."
                ),
                "sources": [],
            }

        # Remove internal ranking data and send only the selected passages
        # to the answer generator.
        answer_sources = [
            {
                "page": result.get("page"),
                "chunk": result.get("chunk"),
                "score": result.get("score"),
                "text": result["text"],
            }
            for result in relevant_results
        ]

        try:
            answer = generate_answer(
                question=question,
                sources=answer_sources,
            )

        except Exception as exc:
            print("[DocuTrace] Gemini error:", repr(exc))
            raise HTTPException(
                status_code=502,
                detail=(
                    "Answer generation failed. "
                    "Check the VS Code terminal for details."
                ),
            ) from exc
        finally:
            gc.collect()

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "page": source["page"],
                    "chunk": source["chunk"],
                    "score": (
                        round(source["score"], 3)
                        if source["score"] is not None
                        else None
                    ),
                    "text": source["text"],
                }
                for source in answer_sources
            ],
        }
    finally:
        _query_semaphore.release()


@app.get("/debug/inspect-production-qdrant/{document_id}")
def inspect_production_qdrant(document_id: str):
    """
    Diagnostic endpoint fulfilling Phase 2 & Phase 4:
    Inspects collection schema, documents, chunks, manifests, and executes test query formulations.
    """
    cli = get_qdrant_client()
    report = {
        "document_id": document_id,
        "collection_name": COLLECTION_NAME,
        "collection_info": None,
        "document_points_found": 0,
        "manifest_found": False,
        "chunks_found": 0,
        "points_summary": [],
        "test_queries": {},
    }

    # 1. Collection metadata
    try:
        col_info = cli.get_collection(COLLECTION_NAME)
        params = col_info.config.params
        vectors_config = params.vectors
        report["collection_info"] = {
            "status": str(col_info.status),
            "points_count": col_info.points_count,
            "indexed_vectors_count": getattr(col_info, "indexed_vectors_count", None),
            "vectors_config": str(vectors_config),
        }
    except Exception as e:
        report["collection_info_error"] = f"{type(e).__name__}: {e}"

    # 2. Inspect points belonging to document_id
    try:
        points, _ = cli.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            ),
            limit=20,
            with_payload=True,
            with_vectors=False,
        )
        report["document_points_found"] = len(points)
        for p in points:
            payload = p.payload or {}
            is_manifest = payload.get("is_manifest", False)
            if is_manifest:
                report["manifest_found"] = True
            else:
                report["chunks_found"] += 1
            report["points_summary"].append({
                "id": str(p.id),
                "is_manifest": is_manifest,
                "page": payload.get("page"),
                "chunk": payload.get("chunk"),
                "text_snippet": payload.get("text", "")[:80],
                "status": payload.get("status"),
                "total_chunks": payload.get("total_chunks"),
            })
    except Exception as e:
        report["scroll_error"] = f"{type(e).__name__}: {e}"

    # 3. Test Phase 4 retrieval variations
    dummy_vec = [0.01] * VECTOR_SIZE
    try:
        res = cli.query_points(
            collection_name=COLLECTION_NAME,
            query=dummy_vec,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ],
                must_not=[
                    models.FieldCondition(
                        key="is_manifest",
                        match=models.MatchValue(value=True),
                    )
                ],
            ),
            limit=3,
            with_payload=True,
        )
        report["test_queries"]["query_points_dummy"] = {
            "status": "success",
            "hits": len(res.points),
        }
    except Exception as e:
        err_info = {
            "class": type(e).__name__,
            "message": str(e),
        }
        if hasattr(e, "status_code"):
            err_info["status_code"] = getattr(e, "status_code")
            err_info["reason_phrase"] = getattr(e, "reason_phrase")
            raw = getattr(e, "content", b"")
            err_info["content"] = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        report["test_queries"]["query_points_dummy"] = err_info

    # Test B: Real query vector
    try:
        real_vec = embed_query("What is the contract value?")
        res = cli.query_points(
            collection_name=COLLECTION_NAME,
            query=real_vec,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ],
                must_not=[
                    models.FieldCondition(
                        key="is_manifest",
                        match=models.MatchValue(value=True),
                    )
                ],
            ),
            limit=3,
            with_payload=True,
        )
        report["test_queries"]["query_points_real_gemini"] = {
            "status": "success",
            "hits": len(res.points),
            "top_score": res.points[0].score if res.points else None,
            "top_snippet": res.points[0].payload.get("text", "")[:100] if res.points else None,
        }
    except Exception as e:
        err_info = {
            "class": type(e).__name__,
            "message": str(e),
        }
        if hasattr(e, "status_code"):
            err_info["status_code"] = getattr(e, "status_code")
            err_info["reason_phrase"] = getattr(e, "reason_phrase")
            raw = getattr(e, "content", b"")
            err_info["content"] = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        report["test_queries"]["query_points_real_gemini"] = err_info

    return report
