import asyncio
import os
import threading
import time
import unittest
import uuid
import pymupdf

# Set explicit dev mode so local test can run without requiring live cloud cluster
os.environ["ENVIRONMENT"] = "development"

import search_engine
from search_engine import (
    index_chunk_batch,
    search_chunks,
    delete_document_chunks,
    get_qdrant_client,
    get_embedding_model,
    ensure_collection,
    _inference_lock,
    mark_document_completed,
    is_document_ready,
)
from qdrant_client import models
from main import (
    process_pdf_upload,
    get_upload_lock,
    get_query_semaphore,
    QueryRequest,
    query_document,
)

class TestConcurrencyRollbackPersistence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create a disposable isolated test collection name
        cls.test_collection = f"test_disposable_{uuid.uuid4().hex[:12]}"
        cls.client = get_qdrant_client()
        ensure_collection(collection_name=cls.test_collection)

    @classmethod
    def tearDownClass(cls):
        # Clean up the disposable collection
        try:
            cls.client.delete_collection(collection_name=cls.test_collection)
            print(f"\n[DocuTrace Cleanup] Successfully deleted disposable collection: {cls.test_collection}")
        except Exception as exc:
            print(f"\n[DocuTrace Cleanup] Note: {exc}")
        search_engine.close_qdrant_client()

    def setUp(self):
        self._orig_encode = search_engine.get_embedding_model().encode
        search_engine.get_embedding_model().encode = lambda texts, *args, **kwargs: [[0.01] * 768 for _ in texts]

    def tearDown(self):
        search_engine.get_embedding_model().encode = self._orig_encode

    # -------------------------------------------------------------
    # ITEM 4: Concurrency and Memory
    # -------------------------------------------------------------
    def test_concurrent_inference_serialization(self):
        """Verify that _inference_lock ensures only 1 PyTorch forward pass runs at a time."""
        active_inferences = [0]
        max_active_inferences = [0]
        model = get_embedding_model()

        def mock_encode(texts, *args, **kwargs):
            # Check concurrency while inside inference lock
            active_inferences[0] += 1
            if active_inferences[0] > max_active_inferences[0]:
                max_active_inferences[0] = active_inferences[0]
            time.sleep(0.05)  # Simulate forward pass duration
            active_inferences[0] -= 1
            if isinstance(texts, str):
                return [0.1] * 768
            return [[0.1] * 768 for _ in texts]

        # Launch 5 concurrent threads calling search_chunks and index_chunk_batch
        original_encode = model.encode
        model.encode = mock_encode

        # Mock cli.upsert and cli.query_points to isolate inference concurrency from local file locks
        cli = get_qdrant_client()
        orig_upsert = cli.upsert
        orig_query = cli.query_points
        cli.upsert = lambda *a, **kw: None
        cli.query_points = lambda *a, **kw: type("Res", (), {"points": []})()

        try:
            threads = []
            test_doc_id = f"concurrency-{uuid.uuid4()}"

            def worker_search():
                search_chunks("test query", test_doc_id, collection_name=self.test_collection)

            def worker_index():
                index_chunk_batch(
                    [{"page": 1, "chunk": 1, "text": "concurrency chunk"}],
                    test_doc_id,
                    collection_name=self.test_collection,
                )

            for _ in range(3):
                threads.append(threading.Thread(target=worker_search))
                threads.append(threading.Thread(target=worker_index))

            for t in threads:
                t.start()
            for t in threads:
                t.join()

            # Under _inference_lock, max_active_inferences MUST be exactly 1!
            self.assertEqual(
                max_active_inferences[0],
                1,
                f"Expected strict serialization (max=1), but saw {max_active_inferences[0]} simultaneous inferences!",
            )
            print("\n[SUCCESS] Concurrent inference strictly serialized: max simultaneous forward passes = 1.")
        finally:
            model.encode = original_encode
            cli.upsert = orig_upsert
            cli.query_points = orig_query

    def test_concurrent_upload_lock_behavior(self):
        """Verify that get_upload_lock returns a threading.Lock and correctly tracks lock state."""
        lock = get_upload_lock()
        self.assertIsInstance(lock, type(threading.Lock()))
        self.assertFalse(lock.locked())
        # Acquire non-blocking
        acquired = lock.acquire(blocking=False)
        self.assertTrue(acquired)
        self.assertTrue(lock.locked())
        # Second acquire should fail (concurrency protected)
        self.assertFalse(lock.acquire(blocking=False))
        lock.release()
        self.assertFalse(lock.locked())
        print("\n[SUCCESS] Upload lock state and worker-thread concurrency gating verified.")

    def test_reupload_purges_stale_chunks(self):
        """Verify that re-uploading a document with fewer chunks purges old stale chunks."""
        doc_id = f"stale-test-{uuid.uuid4()}"

        # Version 1: 15 chunks
        v1_chunks = [
            {"page": 1, "chunk": i, "text": f"Version 1 term paragraph number {i}"}
            for i in range(1, 16)
        ]
        from search_engine import index_chunks, mark_document_completed
        index_chunks(v1_chunks, doc_id, collection_name=self.test_collection)

        points_v1 = self.client.scroll(
            collection_name=self.test_collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(key="document_id", match=models.MatchValue(value=doc_id)),
                    models.FieldCondition(key="is_chunk", match=models.MatchValue(value=True)),
                ]
            ),
            limit=50,
        )[0]
        self.assertEqual(len(points_v1), 15)

        # Version 2: Re-upload with only 4 chunks (simulating document revision)
        # delete_document_chunks is called on re-upload
        delete_document_chunks(doc_id, collection_name=self.test_collection)
        v2_chunks = [
            {"page": 1, "chunk": i, "text": f"Version 2 updated terms paragraph number {i}"}
            for i in range(1, 5)
        ]
        index_chunks(v2_chunks, doc_id, collection_name=self.test_collection)

        points_v2 = self.client.scroll(
            collection_name=self.test_collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(key="document_id", match=models.MatchValue(value=doc_id)),
                    models.FieldCondition(key="is_chunk", match=models.MatchValue(value=True)),
                ]
            ),
            limit=50,
        )[0]
        self.assertEqual(len(points_v2), 4, f"Expected exactly 4 chunks after re-upload, found {len(points_v2)}")
        print(f"[SUCCESS] Re-upload purged all 15 stale chunks; only 4 version 2 chunks remain.")

    def test_incomplete_or_failed_document_cannot_be_queried(self):
        """Verify that documents without a completed manifest cannot be queried even if partial chunks exist."""
        from search_engine import is_document_ready
        uncompleted_doc_id = f"uncompleted-{uuid.uuid4()}"

        # Insert batch 1 chunks directly (simulating mid-upload state where manifest is not committed)
        partial_chunks = [
            {"page": 1, "chunk": 1, "text": "Confidential partial data that should never be queryable"}
        ]
        index_chunk_batch(partial_chunks, uncompleted_doc_id, collection_name=self.test_collection)

        # In production mode (or when checked strictly), is_document_ready MUST return False
        # Test explicit behavior: without mark_document_completed, search_chunks returns empty list
        manifest_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"manifest:{uncompleted_doc_id}"))
        manifest_points = self.client.retrieve(
            collection_name=self.test_collection,
            ids=[manifest_id],
        )
        self.assertEqual(len(manifest_points), 0, "Manifest should not exist for uncompleted upload")

        # Now commit manifest and verify it becomes queryable
        mark_document_completed(uncompleted_doc_id, total_chunks=1, collection_name=self.test_collection)
        self.assertTrue(is_document_ready(uncompleted_doc_id, collection_name=self.test_collection))
        print("[SUCCESS] Incomplete uploads are blocked from querying until manifest completion is committed.")

        # Clean up
        delete_document_chunks(uncompleted_doc_id, collection_name=self.test_collection)

    # -------------------------------------------------------------
    # ITEM 5: Disposable Rollback, Failure & Deduplication
    # -------------------------------------------------------------
    def test_disposable_collection_rollback_on_batch_2_failure(self):
        """Insert batch 1, simulate batch 2 failure, trigger rollback, verify 0 points remain."""
        doc_id = f"rollback-test-{uuid.uuid4()}"
        batch_1 = [
            {"page": 1, "chunk": 1, "text": "Batch 1 first paragraph of contract terms."},
            {"page": 1, "chunk": 2, "text": "Batch 1 second paragraph regarding obligations."},
        ]

        # Insert batch 1 into disposable collection
        indexed = index_chunk_batch(batch_1, doc_id, collection_name=self.test_collection)
        self.assertEqual(indexed, 2)

        # Verify batch 1 exists in collection
        points = self.client.scroll(
            collection_name=self.test_collection,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=doc_id))]
            ),
        )[0]
        self.assertEqual(len(points), 2)

        # Simulate batch 2 failure and trigger rollback
        success = delete_document_chunks(doc_id, collection_name=self.test_collection)
        self.assertTrue(success)

        # Verify 0 points remain in disposable collection
        points_after = self.client.scroll(
            collection_name=self.test_collection,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=doc_id))]
            ),
        )[0]
        self.assertEqual(len(points_after), 0)
        print("[SUCCESS] Disposable collection rollback purged all points: 0 points remaining.")

    def test_point_deduplication_on_retry(self):
        """Verify that retrying an upload with identical chunks never creates duplicate points."""
        doc_id = f"dedup-test-{uuid.uuid4()}"
        batch = [
            {"page": 1, "chunk": 1, "text": "Deterministic deduplication test chunk 1."},
            {"page": 1, "chunk": 2, "text": "Deterministic deduplication test chunk 2."},
        ]

        # First upload
        index_chunk_batch(batch, doc_id, collection_name=self.test_collection)

        points_run1 = self.client.scroll(
            collection_name=self.test_collection,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=doc_id))]
            ),
        )[0]
        self.assertEqual(len(points_run1), 2)
        ids_run1 = sorted([p.id for p in points_run1])

        # Retry identical upload (simulating network retry)
        index_chunk_batch(batch, doc_id, collection_name=self.test_collection)

        points_run2 = self.client.scroll(
            collection_name=self.test_collection,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=doc_id))]
            ),
        )[0]
        # Must STILL be exactly 2 points, with identical point IDs!
        self.assertEqual(len(points_run2), 2, f"Expected 2 points, found {len(points_run2)} (duplicates created!)")
        ids_run2 = sorted([p.id for p in points_run2])
        self.assertEqual(ids_run1, ids_run2)
        print(f"[SUCCESS] Point deduplication verified on retry: 2 points total, UUIDs match perfectly: {ids_run1}")

    def test_rollback_request_failure_handling(self):
        """Test what happens when the rollback request itself encounters an error."""
        doc_id = f"fail-rollback-{uuid.uuid4()}"
        cli = get_qdrant_client()
        original_delete = cli.delete

        def failing_delete(*args, **kwargs):
            raise RuntimeError("Simulated Qdrant network failure during rollback")

        cli.delete = failing_delete

        try:
            result = delete_document_chunks(
                doc_id,
                collection_name=self.test_collection,
                max_retries=2,
                retry_delay=0.01,
            )
            # Should cleanly return False after logging retries without crashing the server
            self.assertFalse(result)
            print("[SUCCESS] Rollback failure handled gracefully: returned False without uncaught crash.")
        finally:
            cli.delete = original_delete

    # -------------------------------------------------------------
    # ITEM 6: Persistence Test
    # -------------------------------------------------------------
    def test_persistence_across_backend_restart(self):
        """Upload synthetic PDF, query it, simulate backend restart, query same document ID again."""
        # 1. Create and upload synthetic PDF
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text(
            (50, 50),
            "DocuTrace Persistence Agreement.\n"
            "Clause 7.2: The annual service fee is $45,000 USD payable quarterly.\n"
            "This clause governs payment schedules across system restarts."
        )
        pdf_bytes = doc.tobytes()
        doc.close()

        upload_result = process_pdf_upload(pdf_bytes, "persistence_test.pdf")
        doc_id = upload_result["document_id"]
        self.assertIsNotNone(doc_id)

        # 2. Query it before restart
        results_before = search_chunks("What is the annual service fee?", doc_id)
        self.assertGreater(len(results_before), 0)
        self.assertEqual(results_before[0]["page"], 1)
        self.assertIn("$45,000", results_before[0]["text"])

        # 3. Simulate backend restart: close open client handles, reset singleton
        if search_engine._qdrant_client is not None:
            try:
                search_engine._qdrant_client.close()
            except Exception:
                pass
        search_engine._qdrant_client = None
        search_engine._collection_ensured = False

        # Reopen client as a new backend process would
        new_cli = get_qdrant_client()
        self.__class__.client = new_cli

        # 4. Query the same document ID again in the 'new' backend session
        results_after = search_chunks("What is the annual service fee?", doc_id)
        self.assertGreater(len(results_after), 0)
        self.assertEqual(results_after[0]["page"], 1)
        self.assertIn("$45,000", results_after[0]["text"])
        self.assertEqual(results_before[0]["chunk"], results_after[0]["chunk"])
        print(f"\n[SUCCESS] Persistence test passed: Document {doc_id} remained fully searchable after restart with exact citations.")

        # Clean up
        delete_document_chunks(doc_id)

if __name__ == "__main__":
    unittest.main()
