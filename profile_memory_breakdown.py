import ctypes
from ctypes import wintypes
import gc
import os
import sys
import time

class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ('cb', wintypes.DWORD),
        ('PageFaultCount', wintypes.DWORD),
        ('PeakWorkingSetSize', ctypes.c_size_t),
        ('WorkingSetSize', ctypes.c_size_t),
        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
        ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
        ('PagefileUsage', ctypes.c_size_t),
        ('PeakPagefileUsage', ctypes.c_size_t),
        ('PrivateUsage', ctypes.c_size_t),
    ]

GetProcessMemoryInfo = ctypes.windll.psapi.GetProcessMemoryInfo
GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
GetProcessMemoryInfo.restype = wintypes.BOOL

GetCurrentProcess = ctypes.windll.kernel32.GetCurrentProcess
GetCurrentProcess.restype = wintypes.HANDLE

def get_mem():
    """Returns (WorkingSetSize_MB, PrivateUsage_MB, PeakWorkingSet_MB)."""
    p = GetCurrentProcess()
    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
    GetProcessMemoryInfo(p, ctypes.byref(counters), counters.cb)
    return (
        counters.WorkingSetSize / (1024 * 1024),
        counters.PrivateUsage / (1024 * 1024),
        counters.PeakWorkingSetSize / (1024 * 1024)
    )

print("=" * 60)
print("DOCUTRACE DETAILED MEMORY BREAKDOWN AUDIT")
print("=" * 60)

# Step 0: Raw Python process
ws0, priv0, peak0 = get_mem()
print(f"[Step 0] Base Python 3.12 Process:            WS={ws0:.2f} MB | Private={priv0:.2f} MB")

# Step 1: Base framework imports (FastAPI, PyMuPDF, etc.)
import fastapi
import pymupdf
import uvicorn
ws1, priv1, peak1 = get_mem()
print(f"[Step 1] After FastAPI + PyMuPDF import:       WS={ws1:.2f} MB | Private={priv1:.2f} MB (Delta WS: +{ws1-ws0:.2f} MB)")

# Step 2: PyTorch import and thread limiting
import torch
torch.set_num_threads(1)
ws2, priv2, peak2 = get_mem()
print(f"[Step 2] After PyTorch import (single-thread): WS={ws2:.2f} MB | Private={priv2:.2f} MB (Delta WS: +{ws2-ws1:.2f} MB)")

# Step 3: SentenceTransformers import
from sentence_transformers import SentenceTransformer
ws3, priv3, peak3 = get_mem()
print(f"[Step 3] After SentenceTransformers import:   WS={ws3:.2f} MB | Private={priv3:.2f} MB (Delta WS: +{ws3-ws2:.2f} MB)")

# Step 4: Load model into memory (all-MiniLM-L6-v2)
from search_engine import get_embedding_model, get_qdrant_client, index_chunk_batch
model = get_embedding_model()
ws4, priv4, peak4 = get_mem()
print(f"[Step 4] Model Loaded (all-MiniLM-L6-v2):      WS={ws4:.2f} MB | Private={priv4:.2f} MB (Delta WS: +{ws4-ws3:.2f} MB)")

# Step 5: Initialize Qdrant Client (Embedded)
cli = get_qdrant_client()
ws5, priv5, peak5 = get_mem()
print(f"[Step 5] Qdrant Client Initialized:           WS={ws5:.2f} MB | Private={priv5:.2f} MB (Delta WS: +{ws5-ws4:.2f} MB)")

# Step 6: Create synthetic PDF (30 pages of realistic text, ~200 paragraphs)
sample_text = (
    "DocuTrace is an AI-powered document intelligence system designed for accurate information retrieval "
    "from contracts, technical manuals, and financial reports. Each chunk contains contextual information "
    "and references the exact page number of origin. " * 8
)
doc = pymupdf.open()
for p in range(30):
    page = doc.new_page()
    page.insert_text((50, 50), f"Page {p+1} Header\n" + sample_text * 3)
pdf_bytes = doc.tobytes()
doc.close()

ws6, priv6, peak6 = get_mem()
print(f"[Step 6] Synthetic PDF Generated ({len(pdf_bytes)/1024:.1f} KB): WS={ws6:.2f} MB | Private={priv6:.2f} MB")

# Step 7: Parse PDF with PyMuPDF
doc_parsed = pymupdf.open(stream=pdf_bytes, filetype="pdf")
ws7, priv7, peak7 = get_mem()
print(f"[Step 7] PyMuPDF Stream Opened:                WS={ws7:.2f} MB | Private={priv7:.2f} MB (Delta WS: +{ws7-ws6:.2f} MB)")

# Step 8: Incremental chunking and batch indexing (batch size = 8)
from main import chunk_text
test_doc_id = "mem-audit-test-1234"
batches = []
current_batch = []

for page_idx in range(len(doc_parsed)):
    p_text = doc_parsed[page_idx].get_text("text")
    chunks = chunk_text(p_text)
    for c_idx, c in enumerate(chunks):
        current_batch.append({"page": page_idx + 1, "chunk": c_idx + 1, "text": c})
        if len(current_batch) >= 8:
            batches.append(list(current_batch))
            current_batch.clear()
if current_batch:
    batches.append(list(current_batch))

print(f"\nTotal batches prepared: {len(batches)} batches (Total chunks: {sum(len(b) for b in batches)})")

batch_deltas_ws = []
batch_deltas_priv = []

for i, batch in enumerate(batches[:5]):
    before_ws, before_priv, _ = get_mem()
    index_chunk_batch(batch, test_doc_id)
    after_ws, after_priv, _ = get_mem()
    delta_ws = after_ws - before_ws
    delta_priv = after_priv - before_priv
    batch_deltas_ws.append(delta_ws)
    batch_deltas_priv.append(delta_priv)
    print(f"  Batch {i+1} (8 chunks): WS={after_ws:.2f} MB (delta: {delta_ws:+.3f} MB) | Private={after_priv:.2f} MB (delta: {delta_priv:+.3f} MB)")

# Index remaining batches
for batch in batches[5:]:
    index_chunk_batch(batch, test_doc_id)

ws8, priv8, peak8 = get_mem()
print(f"[Step 8] All {len(batches)} batches indexed:        WS={ws8:.2f} MB | Private={priv8:.2f} MB | Peak WS={peak8:.2f} MB")

# Step 9: Cleanup
doc_parsed.close()
del doc_parsed
del pdf_bytes
del batches
gc.collect()

ws9, priv9, peak9 = get_mem()
print(f"[Step 9] After GC and PDF release:            WS={ws9:.2f} MB | Private={priv9:.2f} MB | Peak WS={peak9:.2f} MB")

print("\n" + "=" * 60)
print("AUDIT SUMMARY:")
print(f"1. Base Runtime (Python + FastAPI + PyMuPDF): {ws1:.2f} MB WS ({priv1:.2f} MB Private)")
print(f"2. PyTorch + Transformers Library:            {ws3 - ws1:.2f} MB WS ({priv3 - priv1:.2f} MB Private)")
print(f"3. Model Weights in RAM (all-MiniLM-L6-v2):   {ws4 - ws3:.2f} MB WS ({priv4 - priv3:.2f} MB Private)")
print(f"4. Embedded Qdrant Client Overhead:           {ws5 - ws4:.2f} MB WS ({priv5 - priv4:.2f} MB Private)")
print(f"5. Total Idle Baseline Memory:                {ws5:.2f} MB WS ({priv5:.2f} MB Private)")
print(f"6. Average Incremental Delta per 8-chunk batch: WS={sum(batch_deltas_ws)/len(batch_deltas_ws):+.4f} MB | Private={sum(batch_deltas_priv)/len(batch_deltas_priv):+.4f} MB")
print(f"7. Peak Memory during 30-Page Upload:         {peak8:.2f} MB WS")
print(f"8. Memory Settled after GC:                   {ws9:.2f} MB WS ({priv9:.2f} MB Private)")
print("=" * 60)
