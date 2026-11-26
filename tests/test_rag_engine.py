import unittest
from rag_engine import VectorStore


class TestVectorStoreQuickActionsAndScoping(unittest.TestCase):
    def setUp(self):
        self.store = VectorStore()
        self.store.add_documents(
            [
                {
                    "text": "Quantum computing uses qubits and superposition to solve optimization problems.",
                    "metadata": {"source": "quantum.txt", "page": 1},
                },
                {
                    "text": "Retrieval-Augmented Generation combines vector search with local language models like Llama 3.",
                    "metadata": {"source": "ai_guide.md", "page": 1},
                },
                {
                    "text": "Llama 3 and Mistral both use transformer architectures with grouped-query attention.",
                    "metadata": {"source": "ai_guide.md", "page": 2},
                },
            ],
            chunk_size=500,
            chunk_overlap=50,
        )

    def test_get_sources_preserves_unique_order(self):
        self.assertEqual(self.store.get_sources(), ["quantum.txt", "ai_guide.md"])

    def test_search_with_source_filter_restricts_results(self):
        results = self.store.search(
            query="Llama 3 quantum",
            top_k=2,
            source_filter=["quantum.txt"],
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0]["metadata"]["source"], "quantum.txt")

    def test_search_with_source_filter_unknown_source_returns_empty(self):
        results = self.store.search(
            query="Llama 3",
            top_k=4,
            source_filter=["nonexistent.pdf"],
        )
        self.assertEqual(results, [])

    def test_build_document_context_specific_source(self):
        ctx, meta = self.store.build_document_context(source_names=["ai_guide.md"])
        self.assertIn("ai_guide.md", ctx)
        self.assertNotIn("quantum.txt", ctx)
        self.assertEqual(len(meta), 2)
        self.assertTrue(all(m["source"] == "ai_guide.md" for m in meta))

    def test_build_document_context_respects_max_chars_with_sampling(self):
        large_store = VectorStore()
        docs = [
            {"text": f"Section {i}: " + ("word " * 80), "metadata": {"source": "big.txt", "page": i + 1}}
            for i in range(10)
        ]
        large_store.add_documents(docs, chunk_size=500, chunk_overlap=50)
        ctx, meta = large_store.build_document_context(source_names=["big.txt"], max_chars=1200)
        self.assertGreater(len(meta), 0)
        total_text_chars = sum(len(m["text"]) for m in meta)
        self.assertLessEqual(total_text_chars, 1200)
        self.assertIn("Section 0", ctx)


if __name__ == "__main__":
    unittest.main()
