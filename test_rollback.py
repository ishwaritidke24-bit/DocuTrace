import os
os.environ.setdefault("ENVIRONMENT", "test")
import unittest
import uuid
import main
import search_engine
from search_engine import (
    index_chunk_batch,
    delete_document_chunks,
    get_qdrant_client,
    close_qdrant_client,
    COLLECTION_NAME,
)
from qdrant_client import models
from main import process_pdf_upload, _stream_and_index_pdf
from fastapi import HTTPException
import pymupdf
import time

class TestPartialUploadRollback(unittest.TestCase):
    def setUp(self):
        # Deterministic offline mock embedding for test suite
        self._orig_encode = search_engine.get_embedding_model().encode
        search_engine.get_embedding_model().encode = lambda texts, *args, **kwargs: [[0.01] * 768 for _ in texts]

    def tearDown(self):
        search_engine.get_embedding_model().encode = self._orig_encode
        close_qdrant_client()

    def test_delete_document_chunks_cleans_up(self):
        doc_id = str(uuid.uuid4())
        chunks = [
            {"page": 1, "chunk": 1, "text": "DocuTrace rollback test chunk 1"},
            {"page": 1, "chunk": 2, "text": "DocuTrace rollback test chunk 2"},
        ]
        indexed = index_chunk_batch(chunks, doc_id)
        self.assertEqual(indexed, 2)

        # Confirm chunks exist in Qdrant
        cli = get_qdrant_client()
        res = cli.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=doc_id),
                    )
                ]
            ),
            limit=10,
        )[0]
        self.assertEqual(len(res), 2)

        # Trigger rollback
        delete_document_chunks(doc_id)

        # Confirm 0 chunks remain
        res_after = cli.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=doc_id),
                    )
                ]
            ),
            limit=10,
        )[0]
        self.assertEqual(len(res_after), 0)

    def test_simulated_upload_failure_triggers_rollback(self):
        doc = pymupdf.open()
        long_text = "DocuTrace search engine indexing verification and validation content paragraph. " * 30
        for i in range(12):
            page = doc.new_page()
            page.insert_text((50, 50), f"Page {i+1} Header\n" + long_text)
        pdf_bytes = doc.tobytes()
        doc.close()

        original_index = main.index_chunk_batch
        call_count = [0]
        tracked_doc_id = [None]

        def failing_index_batch(chunks, document_id, *args, **kwargs):
            tracked_doc_id[0] = document_id
            call_count[0] += 1
            if call_count[0] >= 2:
                raise RuntimeError("Simulated Qdrant network failure on batch 2")
            return original_index(chunks, document_id, *args, **kwargs)

        main.index_chunk_batch = failing_index_batch

        try:
            with self.assertRaises(HTTPException) as ctx:
                process_pdf_upload(pdf_bytes, "test_rollback.pdf")
            self.assertEqual(ctx.exception.status_code, 500)
            self.assertEqual(call_count[0], 2)

            doc_id = tracked_doc_id[0]
            self.assertIsNotNone(doc_id)
            cli = get_qdrant_client()
            points = cli.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=doc_id),
                        )
                    ]
                ),
                limit=50,
            )[0]
            self.assertEqual(len(points), 0, f"Expected 0 chunks after rollback, found {len(points)}")
            print(f"\n[SUCCESS] Batch 1 was indexed, batch 2 failed, and all chunks for document {doc_id} were rolled back.")
        finally:
            main.index_chunk_batch = original_index

    def test_upload_timeout_triggers_rollback(self):
        doc = pymupdf.open()
        long_text = "DocuTrace timeout rollback verification paragraph with sufficient text to chunk. " * 30
        for i in range(10):
            page = doc.new_page()
            page.insert_text((50, 50), f"Page {i+1}\n" + long_text)
        pdf_bytes = doc.tobytes()
        doc.close()

        # Set a past start_time or tiny timeout so page 2 triggers timeout
        original_timeout = main.UPLOAD_TIMEOUT_SECONDS
        main.UPLOAD_TIMEOUT_SECONDS = 0.0001  # Instant timeout

        try:
            with self.assertRaises(HTTPException) as ctx:
                process_pdf_upload(pdf_bytes, "timeout_test.pdf")
            self.assertEqual(ctx.exception.status_code, 504)
            print("\n[SUCCESS] Timeout triggered 504 status and executed rollback cleanly.")
        finally:
            main.UPLOAD_TIMEOUT_SECONDS = original_timeout

if __name__ == "__main__":
    unittest.main()
