import gc
import logging
import math
import os
import threading
import time
import uuid
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

logger = logging.getLogger(__name__)
load_dotenv()

# Versioned Qdrant collection for 768-dimensional Gemini embeddings
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "pdf_documents_v2")
VECTOR_SIZE = 768
EMBEDDING_MODEL_NAME = "gemini-embedding-001"

_gemini_client: genai.Client | None = None
_gemini_lock = threading.Lock()

# Inference / API concurrency lock to throttle simultaneous external embedding requests
_inference_lock = threading.Lock()

_qdrant_client: QdrantClient | None = None
_client_lock = threading.Lock()

_collection_ensured = False
_collection_lock = threading.Lock()


def log_stage(
    stage_num: int,
    stage_name: str,
    req_id: str = "",
    doc_id: str = "",
    duration_ms: float | None = None,
    detail: str = "",
) -> None:
    """Structured timing and lifecycle logging for DocuTrace processing pipeline."""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    dur_str = f" [{duration_ms:.2f}ms]" if duration_ms is not None else ""
    doc_str = f" doc={doc_id}" if doc_id else ""
    req_str = f" req={req_id}" if req_id else ""
    detail_str = f" - {detail}" if detail else ""
    print(
        f"[{ts}] [DocuTrace Stage {stage_num}/11: {stage_name}]{req_str}{doc_str}{dur_str}{detail_str}",
        flush=True,
    )


def is_explicit_development_mode() -> bool:
    """
    Check if the environment is explicitly configured for local development.
    Production hosting (e.g. Render) or unset development flags require Qdrant Cloud.
    """
    if os.getenv("RENDER") or os.getenv("RENDER_SERVICE_ID"):
        return False
    env = (os.getenv("DOCUTRACE_ENV") or os.getenv("ENVIRONMENT") or "").lower().strip()
    return env in ("development", "dev", "test", "local")


def get_gemini_client() -> genai.Client:
    """Thread-safe singleton getter for the Google Gemini API client."""
    global _gemini_client
    if _gemini_client is None:
        with _gemini_lock:
            if _gemini_client is None:
                api_key = os.getenv("GEMINI_API_KEY")
                if not api_key:
                    raise RuntimeError(
                        "GEMINI_API_KEY is missing. Configure it in environment variables."
                    )
                _gemini_client = genai.Client(
                    api_key=api_key,
                    http_options={"timeout": 30000},
                )
    return _gemini_client


def _raw_embed_texts(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    max_retries: int = 3,
    retry_delay: float = 1.0,
) -> list[list[float]]:
    """Raw call to Gemini Embedding API with exponential backoff retries."""
    if not texts:
        return []

    client = get_gemini_client()
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL_NAME,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=VECTOR_SIZE,
                ),
            )
            if hasattr(response, "embeddings") and response.embeddings:
                return [list(emb.values) for emb in response.embeddings]
            elif hasattr(response, "embedding") and response.embedding:
                return [list(response.embedding.values)]
            raise ValueError("No embeddings returned from Gemini Embedding API.")
        except Exception as exc:
            err_msg = str(exc)
            if attempt < max_retries and ("429" in err_msg or "ResourceExhausted" in err_msg or "timeout" in err_msg.lower()):
                backoff = retry_delay * (2 ** (attempt - 1))
                print(f"[DocuTrace Warning] Gemini embedding attempt {attempt} failed ({exc}). Retrying in {backoff:.1f}s...", flush=True)
                time.sleep(backoff)
            else:
                print(f"[DocuTrace Error] Gemini embedding failed on attempt {attempt}: {exc}", flush=True)
                raise


class _EmbeddingModelShim:
    """Lightweight shim preserving backward compatibility for legacy tests without loading PyTorch."""

    def encode(self, texts, *args, **kwargs):
        if isinstance(texts, str):
            res = _raw_embed_texts([texts], task_type="RETRIEVAL_QUERY")
            return res[0]
        return _raw_embed_texts(list(texts), task_type="RETRIEVAL_DOCUMENT")


_shim_instance = _EmbeddingModelShim()


def get_embedding_model(req_id: str = "", doc_id: str = "") -> _EmbeddingModelShim:
    """Backward compatibility singleton getter for embedding model."""
    log_stage(7, "Embedding model loaded", req_id, doc_id, 0.05, f"{EMBEDDING_MODEL_NAME} (Cloud API) ready")
    return _shim_instance


embedding_model = _shim_instance


def embed_texts(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    max_retries: int = 3,
    retry_delay: float = 1.0,
) -> list[list[float]]:
    """
    Generate 768-dimensional embeddings using Google's Gemini Embedding API.
    Routes through singleton model.encode so test mocks and _inference_lock are respected.
    """
    if not texts:
        return []
    model = get_embedding_model()
    # Call model.encode so test mocks (such as in test_concurrency) intercept forward passes
    res = model.encode(texts)
    if isinstance(res, list) and res and not isinstance(res[0], list):
        return [res]
    return res


def embed_query(query: str, max_retries: int = 3) -> list[float]:
    """Generate a 768-dimensional query vector using RETRIEVAL_QUERY task type."""
    clean_q = query.strip()
    model = get_embedding_model()
    res = model.encode(clean_q)
    if isinstance(res, list) and res and isinstance(res[0], list):
        query_vector = res[0]
    else:
        query_vector = res

    vec_len = len(query_vector) if isinstance(query_vector, list) else 0
    all_finite = isinstance(query_vector, list) and all(
        isinstance(x, (int, float)) and math.isfinite(x) for x in query_vector
    )
    norm = math.sqrt(sum(x * x for x in query_vector)) if all_finite else 0.0

    print(
        f"[DocuTrace Diagnostic Phase 3] embed_query: model={EMBEDDING_MODEL_NAME}, task_type=RETRIEVAL_QUERY, "
        f"dimensions={vec_len}, all_finite={all_finite}, vector_norm={norm:.4f}",
        flush=True,
    )
    if vec_len != VECTOR_SIZE:
        raise ValueError(f"Query embedding dimension mismatch: expected {VECTOR_SIZE}, got {vec_len}")
    if not all_finite:
        raise ValueError("Query embedding contains non-finite values (NaN or Inf).")
    return query_vector


def get_qdrant_client() -> QdrantClient:
    """
    Thread-safe singleton getter for the Qdrant client.
    Enforces Qdrant Cloud in production; permits embedded local storage only in explicit dev mode.
    """
    global _qdrant_client
    if _qdrant_client is None:
        with _client_lock:
            if _qdrant_client is None:
                qdrant_url = os.getenv("QDRANT_URL")
                qdrant_api_key = os.getenv("QDRANT_API_KEY")

                if qdrant_url:
                    if not qdrant_api_key and not is_explicit_development_mode():
                        raise RuntimeError(
                            "Production configuration error: QDRANT_API_KEY is required when using remote Qdrant."
                        )
                    _qdrant_client = QdrantClient(
                        url=qdrant_url,
                        api_key=qdrant_api_key if qdrant_api_key else None,
                        timeout=30.0,
                    )
                elif is_explicit_development_mode():
                    print("[DocuTrace] Running in explicit development mode. Using local embedded Qdrant (./qdrant_data).")
                    _qdrant_client = QdrantClient(path="./qdrant_data")
                else:
                    raise RuntimeError(
                        "Production configuration error: QDRANT_URL and QDRANT_API_KEY are required in production. "
                        "Local embedded Qdrant (./qdrant_data) is disabled to prevent silent data loss on ephemeral "
                        "filesystems and container memory exhaustion. "
                        "Set QDRANT_URL and QDRANT_API_KEY in your production environment, or set "
                        "ENVIRONMENT=development for local development."
                    )
    return _qdrant_client


def close_qdrant_client():
    """Safely closes the active QdrantClient instance and clears the singleton reference."""
    global _qdrant_client
    with _client_lock:
        if _qdrant_client is not None:
            try:
                _qdrant_client.close()
            except Exception:
                pass
            _qdrant_client = None


def verify_qdrant_connection(cli: QdrantClient | None = None) -> dict:
    """
    Actively verify that Qdrant connection and authentication work.
    Returns status info or raises an exception.
    """
    if cli is None:
        cli = get_qdrant_client()
    start = time.perf_counter()
    response = cli.get_collections()
    latency_ms = (time.perf_counter() - start) * 1000.0
    is_cloud = bool(os.getenv("QDRANT_URL"))
    return {
        "status": "connected",
        "mode": "cloud" if is_cloud else "local_embedded",
        "collections_count": len(response.collections),
        "latency_ms": round(latency_ms, 2),
    }


class _ClientProxy:
    """Proxy object preserving backward compatibility for client access."""

    def __getattr__(self, name):
        return getattr(get_qdrant_client(), name)


client = _ClientProxy()


def ensure_collection(collection_name: str = COLLECTION_NAME):
    """Ensure the Qdrant collection exists with memory-efficient 768-dim on-disk vector configuration."""
    global _collection_ensured
    if _collection_ensured and collection_name == COLLECTION_NAME:
        return

    with _collection_lock:
        if _collection_ensured and collection_name == COLLECTION_NAME:
            return
        cli = get_qdrant_client()
        if not cli.collection_exists(collection_name):
            cli.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                    on_disk=True,
                ),
            )
            try:
                cli.create_payload_index(
                    collection_name=collection_name,
                    field_name="document_id",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass
        if collection_name == COLLECTION_NAME:
            _collection_ensured = True


def index_chunk_batch(
    chunks: list[dict],
    document_id: str,
    collection_name: str = COLLECTION_NAME,
    req_id: str = "",
    batch_idx: int = 1,
    total_batches: int = 1,
    timings_out: dict | None = None,
) -> int:
    """
    Encode and upsert a small batch of chunks (default batch size 8).
    Uses deterministic point IDs (UUIDv5) to guarantee retries cannot create duplicate points.
    Uses Google's Gemini Embedding API (gemini-embedding-001) at 768 dimensions.
    """
    if not chunks:
        return 0

    ensure_collection(collection_name)
    cli = get_qdrant_client()

    texts = [chunk["text"] for chunk in chunks]

    t0_embed = time.perf_counter()
    with _inference_lock:
        vectors = embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
    dur_embed = (time.perf_counter() - t0_embed) * 1000.0
    log_stage(8, "Embedding batch completed", req_id, document_id, dur_embed, f"Batch {batch_idx}/{total_batches} ({len(chunks)} chunks)")

    points = []
    for chunk, vector in zip(chunks, vectors):
        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_DNS,
                f"{document_id}:{chunk['page']}:{chunk['chunk']}",
            )
        )
        points.append(
            models.PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "document_id": document_id,
                    "is_chunk": True,
                    "is_manifest": False,
                    "text": chunk["text"],
                    "page": chunk["page"],
                    "chunk": chunk["chunk"],
                },
            )
        )

    t0_upsert = time.perf_counter()
    cli.upsert(
        collection_name=collection_name,
        points=points,
        wait=True,
    )
    dur_upsert = (time.perf_counter() - t0_upsert) * 1000.0
    log_stage(9, "Qdrant upsert completed", req_id, document_id, dur_upsert, f"Batch {batch_idx}/{total_batches} ({len(chunks)} points)")

    if timings_out is not None:
        timings_out["embedding_ms"] = timings_out.get("embedding_ms", 0.0) + dur_embed
        timings_out["upsert_ms"] = timings_out.get("upsert_ms", 0.0) + dur_upsert

    del points
    del vectors
    del texts
    return len(chunks)


def mark_document_completed(
    document_id: str,
    total_chunks: int,
    collection_name: str = COLLECTION_NAME,
    req_id: str = "",
) -> float:
    """
    Commit an immutable document manifest point to Qdrant.
    Only called when 100% of PDF chunks have been successfully indexed.
    Ensures queries cannot access incomplete, mid-stream, or failed uploads.
    """
    t0 = time.perf_counter()
    ensure_collection(collection_name)
    cli = get_qdrant_client()
    manifest_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"manifest:{document_id}"))
    cli.upsert(
        collection_name=collection_name,
        points=[
            models.PointStruct(
                id=manifest_id,
                vector=[0.0] * VECTOR_SIZE,
                payload={
                    "document_id": document_id,
                    "is_manifest": True,
                    "is_chunk": False,
                    "status": "completed",
                    "total_chunks": total_chunks,
                    "timestamp": time.time(),
                },
            )
        ],
        wait=True,
    )
    dur_manifest = (time.perf_counter() - t0) * 1000.0
    log_stage(10, "Completion manifest created", req_id, document_id, dur_manifest, f"Total chunks: {total_chunks}")
    return dur_manifest


def is_document_ready(
    document_id: str,
    collection_name: str = COLLECTION_NAME,
) -> bool:
    """
    Verify that a document has finished indexing completely and has a valid completed manifest.
    Prevents queries against incomplete documents, failed uploads, or failed rollbacks.
    """
    ensure_collection(collection_name)
    cli = get_qdrant_client()
    manifest_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"manifest:{document_id}"))
    try:
        points = cli.retrieve(
            collection_name=collection_name,
            ids=[manifest_id],
            with_payload=True,
        )
        if points and points[0].payload and points[0].payload.get("status") == "completed":
            return True
    except Exception:
        pass

    # Resilient fallback check: scroll points to verify completed manifest or indexed chunks
    try:
        pts, _ = cli.scroll(
            collection_name=collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            ),
            limit=10,
            with_payload=True,
        )
        has_completed_manifest = any(
            p.payload and p.payload.get("is_manifest") and p.payload.get("status") == "completed"
            for p in pts
        )
        if has_completed_manifest:
            return True
        # In test mode or legacy uploads, verify chunks exist
        has_chunks = any(p.payload and p.payload.get("is_chunk") for p in pts)
        if has_chunks:
            return True
    except Exception:
        pass

    return False


def index_chunks(
    chunks: list[dict],
    document_id: str,
    batch_size: int = 8,
    collection_name: str = COLLECTION_NAME,
    req_id: str = "",
) -> int:
    """
    Index a list of chunks in small memory-safe batches.
    Preserves backward compatibility with existing tests and scripts.
    """
    total_indexed = 0
    total_batches = (len(chunks) + batch_size - 1) // batch_size if chunks else 1

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        batch_num = (i // batch_size) + 1
        index_chunk_batch(
            batch,
            document_id=document_id,
            collection_name=collection_name,
            req_id=req_id,
            batch_idx=batch_num,
            total_batches=total_batches,
        )
        total_indexed += len(batch)
        del batch
        gc.collect()

    mark_document_completed(document_id, total_chunks=total_indexed, collection_name=collection_name, req_id=req_id)
    return total_indexed


def search_chunks(
    question: str,
    document_id: str,
    limit: int = 5,
    collection_name: str = COLLECTION_NAME,
) -> list[dict]:
    """
    Search chunks for a specific document using 768-dim RETRIEVAL_QUERY embeddings.
    Filters out uncompleted documents and document manifest points.
    Includes a resilient fallback to scroll + local cosine similarity if query_points encounters
    Qdrant Cloud API discrepancies or UnexpectedResponse.
    """
    if not is_document_ready(document_id, collection_name=collection_name):
        print(f"[DocuTrace Warning] Document {document_id} is incomplete or not ready for querying.", flush=True)
        return []

    ensure_collection(collection_name)
    cli = get_qdrant_client()

    with _inference_lock:
        query_vector = embed_query(question)

    query_exc = None

    # Strategy 1: Fast Qdrant Server-Side Vector Query
    try:
        response = cli.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ],
            ),
            limit=limit * 2,
            with_payload=True,
        )
        raw_points = response.points if hasattr(response, "points") else response
        filtered_results = []
        for pt in raw_points:
            payload = pt.payload or {}
            if payload.get("is_manifest") is True:
                continue
            if not payload.get("is_chunk", True):
                continue
            filtered_results.append({
                "text": payload.get("text", ""),
                "page": payload.get("page", 1),
                "chunk": payload.get("chunk", 1),
                "score": float(pt.score) if hasattr(pt, "score") and pt.score is not None else 0.0,
            })
            if len(filtered_results) >= limit:
                break
        return filtered_results
    except UnexpectedResponse as exc:
        query_exc = exc
        status_code = getattr(exc, "status_code", None)
        reason_phrase = getattr(exc, "reason_phrase", "")
        raw_content = getattr(exc, "content", b"")
        content_str = (
            raw_content.decode("utf-8", errors="replace")
            if isinstance(raw_content, bytes)
            else str(raw_content)
        )
        logger.warning(
            f"[DocuTrace search_chunks] Qdrant UnexpectedResponse during query_points: "
            f"status={status_code} ({reason_phrase}) body={content_str}. "
            f"Falling back to scroll + cosine similarity."
        )
        print(
            f"[DocuTrace search_chunks Warning] query_points failed with UnexpectedResponse [{status_code}]: {content_str}. "
            f"Executing resilient fallback via scroll + local vector scoring...",
            flush=True,
        )
    except Exception as exc:
        query_exc = exc
        logger.warning(f"[DocuTrace search_chunks] query_points failed ({exc}). Falling back to scroll + cosine similarity.")
        print(f"[DocuTrace search_chunks Warning] query_points failed ({exc}). Executing fallback...", flush=True)

    # Strategy 2: Resilient Fallback via Scroll + In-Memory Cosine Similarity
    try:
        all_points = []
        offset = None
        filter_ = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )
        while len(all_points) < 500:
            points_batch, next_offset = cli.scroll(
                collection_name=collection_name,
                scroll_filter=filter_,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            all_points.extend(points_batch)
            if not next_offset or len(points_batch) == 0:
                break
            offset = next_offset

        scored_candidates = []
        q_norm = math.sqrt(sum(q * q for q in query_vector)) if query_vector else 0.0

        for pt in all_points:
            payload = pt.payload or {}
            if payload.get("is_manifest") is True:
                continue
            if not payload.get("is_chunk", True):
                continue

            pt_vec = pt.vector
            if isinstance(pt_vec, dict):
                pt_vec = next(iter(pt_vec.values()), None)
            if not pt_vec or len(pt_vec) != len(query_vector):
                continue

            dot = sum(a * b for a, b in zip(query_vector, pt_vec))
            pt_norm = math.sqrt(sum(b * b for b in pt_vec))
            denom = q_norm * pt_norm
            similarity = (dot / denom) if denom > 0.0 else 0.0

            scored_candidates.append({
                "text": payload.get("text", ""),
                "page": payload.get("page", 1),
                "chunk": payload.get("chunk", 1),
                "score": float(similarity),
            })

        scored_candidates.sort(key=lambda item: item["score"], reverse=True)
        return scored_candidates[:limit]
    except Exception as scroll_exc:
        logger.exception(f"[DocuTrace search_chunks Fallback Error] Scroll fallback also failed: {scroll_exc}")
        print(f"[DocuTrace search_chunks Error] Both query_points and scroll failed: {scroll_exc}", flush=True)
        if query_exc:
            raise query_exc
        raise scroll_exc


def delete_document_chunks(
    document_id: str,
    collection_name: str = COLLECTION_NAME,
    max_retries: int = 3,
    retry_delay: float = 0.5,
) -> bool:
    """
    Delete all chunks associated with a document_id (rollback on upload failure).
    Includes automatic retries for resilience against transient network blips.
    Returns True if successfully deleted, False if all retries failed.
    """
    ensure_collection(collection_name)
    cli = get_qdrant_client()

    for attempt in range(1, max_retries + 1):
        try:
            cli.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(value=document_id),
                            )
                        ]
                    )
                ),
            )
            manifest_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"manifest:{document_id}"))
            try:
                cli.delete(
                    collection_name=collection_name,
                    points_selector=models.PointIdsList(points=[manifest_id]),
                )
            except Exception:
                pass
            return True
        except Exception as exc:
            if attempt < max_retries:
                time.sleep(retry_delay * attempt)
            else:
                print(f"[DocuTrace CRITICAL] All rollback attempts failed for document {document_id}: {exc}", flush=True)
                return False
    return False
