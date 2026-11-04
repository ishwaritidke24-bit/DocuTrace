import gc
import os
import threading
import time
import uuid
from dotenv import load_dotenv
import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

# Restrict PyTorch thread pools to prevent memory bloat and CPU thrashing
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

load_dotenv()

COLLECTION_NAME = "doctrace_chunks"
VECTOR_SIZE = 384

_embedding_model: SentenceTransformer | None = None
_model_lock = threading.Lock()

# Inference concurrency lock to serialize PyTorch forward passes and cap tensor memory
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


def get_embedding_model(req_id: str = "", doc_id: str = "") -> SentenceTransformer:
    """Thread-safe singleton getter for the SentenceTransformer model."""
    global _embedding_model
    if _embedding_model is None:
        with _model_lock:
            if _embedding_model is None:
                t0 = time.perf_counter()
                # Try loading from local cache first to avoid outbound network overhead
                try:
                    model = SentenceTransformer(
                        "sentence-transformers/all-MiniLM-L6-v2",
                        local_files_only=True,
                    )
                except Exception:
                    model = SentenceTransformer(
                        "sentence-transformers/all-MiniLM-L6-v2"
                    )
                model.eval()
                _embedding_model = model
                dur = (time.perf_counter() - t0) * 1000.0
                log_stage(7, "Embedding model loaded", req_id, doc_id, dur, "all-MiniLM-L6-v2 initialized")
    return _embedding_model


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


class _ModelProxy:
    """Proxy object preserving backward compatibility for embedding_model access."""

    def __getattr__(self, name):
        return getattr(get_embedding_model(), name)

    def encode(self, *args, **kwargs):
        with _inference_lock:
            return get_embedding_model().encode(*args, **kwargs)


class _ClientProxy:
    """Proxy object preserving backward compatibility for client access."""

    def __getattr__(self, name):
        return getattr(get_qdrant_client(), name)


embedding_model = _ModelProxy()
client = _ClientProxy()


def ensure_collection(collection_name: str = COLLECTION_NAME):
    """Ensure the Qdrant collection exists with memory-efficient on-disk vector configuration."""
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
    Uses _inference_lock to protect against concurrent memory spikes during forward passes.
    """
    if not chunks:
        return 0

    ensure_collection(collection_name)
    model = get_embedding_model(req_id=req_id, doc_id=document_id)
    cli = get_qdrant_client()

    texts = [chunk["text"] for chunk in chunks]

    # Acquire inference lock so PyTorch forward passes are strictly serialized
    t0_embed = time.perf_counter()
    with _inference_lock:
        with torch.inference_mode():
            vectors = model.encode(
                texts,
                batch_size=len(texts),
                show_progress_bar=False,
                convert_to_numpy=True,
            )
    dur_embed = (time.perf_counter() - t0_embed) * 1000.0
    log_stage(8, "Embedding batch completed", req_id, document_id, dur_embed, f"Batch {batch_idx}/{total_batches} ({len(chunks)} chunks)")

    points = []
    for chunk, vector in zip(chunks, vectors):
        # Deterministic UUIDv5 prevents duplicate points on upload retries
        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_DNS,
                f"{document_id}:{chunk['page']}:{chunk['chunk']}",
            )
        )
        points.append(
            models.PointStruct(
                id=point_id,
                vector=vector.tolist() if hasattr(vector, "tolist") else list(vector),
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

    # In local development/test mode only: allow legacy chunks without manifests for test compatibility
    if is_explicit_development_mode():
        try:
            res = cli.scroll(
                collection_name=collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                ),
                limit=1,
            )[0]
            return len(res) > 0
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
    ensure_collection(collection_name)
    total_indexed = 0
    total_batches = (len(chunks) + batch_size - 1) // batch_size if chunks else 1

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        batch_idx = (i // batch_size) + 1
        index_chunk_batch(
            batch,
            document_id,
            collection_name=collection_name,
            req_id=req_id,
            batch_idx=batch_idx,
            total_batches=total_batches,
        )
        total_indexed += len(batch)

    mark_document_completed(document_id, total_chunks=total_indexed, collection_name=collection_name, req_id=req_id)
    return total_indexed


def search_chunks(
    question: str,
    document_id: str,
    limit: int = 3,
    collection_name: str = COLLECTION_NAME,
):
    """
    Perform semantic search using the singleton model and Qdrant client.
    Uses _inference_lock to prevent simultaneous inference spikes during query.
    Enforces document completion check: incomplete or failed documents return empty results.
    """
    ensure_collection(collection_name)
    if not is_document_ready(document_id, collection_name=collection_name):
        return []

    model = get_embedding_model()
    cli = get_qdrant_client()

    with _inference_lock:
        with torch.inference_mode():
            vector = model.encode(
                question,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            query_vector = vector.tolist() if hasattr(vector, "tolist") else list(vector)

    results = cli.query_points(
        collection_name=collection_name,
        query=query_vector,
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
        limit=limit,
        with_payload=True,
    ).points

    return [
        {
            "text": result.payload["text"],
            "page": result.payload["page"],
            "chunk": result.payload["chunk"],
            "score": result.score,
        }
        for result in results
    ]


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
            print(f"[DocuTrace] Rollback attempt {attempt}/{max_retries} failed for {document_id}: {exc}")
            if attempt < max_retries:
                time.sleep(retry_delay * attempt)
            else:
                print(f"[DocuTrace CRITICAL] All rollback attempts failed for document {document_id}. Vectors may be orphaned.")
                return False
    return False
