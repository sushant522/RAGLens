
import unittest

from src.preprocessing.chunker import chunk_documents


class TestDocumentChunking(unittest.TestCase):

    def setUp(self):
        self.documents = [
            {
                "text": (
                    "Computer vision enables machines to interpret "
                    "visual information. " * 100
                ),
                "metadata": {
                    "source": "vision.pdf",
                    "page": 1,
                    "sha256": "abc123",
                },
            }
        ]

    def test_chunks_are_created(self):
        chunks = chunk_documents(
            self.documents,
            chunk_size=200,
            chunk_overlap=30,
        )

        self.assertGreater(len(chunks), 1)

    def test_chunk_size_is_respected(self):
        chunks = chunk_documents(
            self.documents,
            chunk_size=200,
            chunk_overlap=30,
        )

        for chunk in chunks:
            self.assertLessEqual(len(chunk["text"]), 200)

    def test_metadata_is_preserved(self):
        chunks = chunk_documents(self.documents)

        self.assertEqual(
            chunks[0]["metadata"]["source"],
            "vision.pdf",
        )
        self.assertEqual(
            chunks[0]["metadata"]["page"],
            1,
        )
        self.assertEqual(
            chunks[0]["metadata"]["sha256"],
            "abc123",
        )

    def test_chunk_ids_are_unique(self):
        chunks = chunk_documents(self.documents)

        chunk_ids = [
            chunk["metadata"]["chunk_id"]
            for chunk in chunks
        ]

        self.assertEqual(
            len(chunk_ids),
            len(set(chunk_ids)),
        )

    def test_empty_documents(self):
        self.assertEqual(chunk_documents([]), [])

    def test_blank_text_is_skipped(self):
        documents = [
            {
                "text": "   ",
                "metadata": {"source": "blank.pdf"},
            }
        ]

        self.assertEqual(chunk_documents(documents), [])

    def test_invalid_chunk_size(self):
        with self.assertRaises(ValueError):
            chunk_documents(self.documents, chunk_size=0)

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_documents(
                self.documents,
                chunk_size=100,
                chunk_overlap=100,
            )


if __name__ == "__main__":
    unittest.main()
