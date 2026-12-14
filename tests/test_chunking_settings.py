import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

# Allow running unit tests cleanly even if optional vector/PDF libs are mocked in CI
if "chromadb" not in sys.modules:
    sys.modules["chromadb"] = types.ModuleType("chromadb")
    sys.modules["chromadb"].PersistentClient = MagicMock()
if "pypdf" not in sys.modules:
    sys.modules["pypdf"] = types.ModuleType("pypdf")
    sys.modules["pypdf"].PdfReader = MagicMock()

import ingest
from settings import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MAX_CHUNK_SIZE,
    MIN_CHUNK_SIZE,
    ChunkingConfigError,
    load_settings,
    resolve_chunking_settings,
)


class TestChunkingSettings(unittest.TestCase):
    def test_defaults_when_env_missing(self):
        size, overlap, warnings = resolve_chunking_settings(env={})
        self.assertEqual(size, 900)
        self.assertEqual(overlap, 120)
        self.assertEqual(warnings, [])

        cfg = load_settings(env={})
        self.assertEqual(cfg.chunk_size, DEFAULT_CHUNK_SIZE)
        self.assertEqual(cfg.chunk_overlap, DEFAULT_CHUNK_OVERLAP)

    def test_valid_env_overrides(self):
        size, overlap, warnings = resolve_chunking_settings(
            env={"CHUNK_SIZE": "1200", "CHUNK_OVERLAP": "200"}
        )
        self.assertEqual((size, overlap), (1200, 200))
        self.assertEqual(warnings, [])

    def test_partial_override_only_chunk_size(self):
        size, overlap, warnings = resolve_chunking_settings(env={"CHUNK_SIZE": "1000"})
        self.assertEqual((size, overlap), (1000, 120))
        self.assertEqual(warnings, [])

    def test_partial_override_only_chunk_overlap(self):
        size, overlap, warnings = resolve_chunking_settings(env={"CHUNK_OVERLAP": "60"})
        self.assertEqual((size, overlap), (900, 60))
        self.assertEqual(warnings, [])

    def test_partial_override_small_size_clamps_omitted_default_overlap(self):
        # CHUNK_SIZE=100 is valid; CHUNK_OVERLAP is omitted so default 120 clamps to 99 with warning
        size, overlap, warnings = resolve_chunking_settings(env={"CHUNK_SIZE": "100"})
        self.assertEqual((size, overlap), (100, 99))
        self.assertEqual(len(warnings), 1)
        self.assertIn("clamped overlap to 99", warnings[0])

    def test_boundary_values_valid(self):
        self.assertEqual(resolve_chunking_settings(100, 0)[:2], (100, 0))
        self.assertEqual(resolve_chunking_settings(100, 99)[:2], (100, 99))
        self.assertEqual(resolve_chunking_settings(900, 899)[:2], (900, 899))
        self.assertEqual(resolve_chunking_settings(MAX_CHUNK_SIZE, MAX_CHUNK_SIZE - 1)[:2], (4000, 3999))

    def test_invalid_values_raise_error(self):
        invalid_cases = [
            (0, 0),
            (-100, 10),
            (MIN_CHUNK_SIZE - 1, 0),
            (MAX_CHUNK_SIZE + 1, 100),
            (900, -1),
            (900, 900),       # overlap == chunk_size (infinite loop hazard)
            (500, 600),       # overlap > chunk_size
            (100, 120),       # explicit overlap >= size
            ("abc", 120),     # non-numeric string
            (900, "xyz"),
            (True, 120),      # boolean rejected
            (900.5, 120),     # float rejected
        ]
        for bad_size, bad_overlap in invalid_cases:
            with self.subTest(chunk_size=bad_size, chunk_overlap=bad_overlap):
                with self.assertRaises(ChunkingConfigError):
                    resolve_chunking_settings(bad_size, bad_overlap, fallback_on_invalid=False)

    def test_resilient_fallback_on_invalid_env_never_crashes(self):
        cfg = load_settings(
            env={"CHUNK_SIZE": "not_a_number", "CHUNK_OVERLAP": "-5"},
            fallback_on_invalid=True,
        )
        self.assertEqual(cfg.chunk_size, 900)
        self.assertEqual(cfg.chunk_overlap, 120)
        self.assertTrue(len(cfg.config_warnings) >= 1)


class TestChunkTextAndIngest(unittest.TestCase):
    def test_chunk_text_uses_env_defaults_900_120(self):
        long_para = "A" * 1600
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CHUNK_SIZE", None)
            os.environ.pop("CHUNK_OVERLAP", None)
            chunks = ingest.chunk_text(long_para)
        # Step = 900 - 120 = 780 -> chunks: [0:900], [780:1600]
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]), 900)
        self.assertEqual(len(chunks[1]), 820)

    def test_chunk_text_respects_custom_settings_from_env(self):
        long_para = "".join(str(i % 10) for i in range(600))
        with patch.dict(os.environ, {"CHUNK_SIZE": "250", "CHUNK_OVERLAP": "50"}):
            chunks = ingest.chunk_text(long_para)
        # Step = 200 -> [0:250], [200:450], [400:600]
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0][-50:], chunks[1][:50])
        self.assertEqual(chunks[1][-50:], chunks[2][:50])

    def test_chunk_text_empty_and_boundary(self):
        self.assertEqual(ingest.chunk_text("   \n\n  "), [])
        self.assertEqual(ingest.chunk_text("Short policy rule.", chunk_size=100, overlap=0), ["Short policy rule."])
        with self.assertRaises(ChunkingConfigError):
            ingest.chunk_text("Valid text", chunk_size=200, overlap=200)

    def test_ingest_documents_mocked_stamps_chunk_metadata_and_fails_fast_on_invalid(self):
        mock_collection = MagicMock()
        mock_client = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection

        with tempfile.TemporaryDirectory() as tmpdir:
            policy_path = os.path.join(tmpdir, "leave_policy.txt")
            with open(policy_path, "w", encoding="utf-8") as f:
                f.write("Annual leave is 24 days per year.\n\n" + ("B" * 1200))

            with patch.object(ingest.chromadb, "PersistentClient", return_value=mock_client):
                # Invalid settings must fail BEFORE deleting existing collection
                with self.assertRaises(ChunkingConfigError):
                    ingest.ingest_documents(reset_db=True, data_dir=tmpdir, db_dir=tmpdir, chunk_size=500, chunk_overlap=500)
                mock_client.delete_collection.assert_not_called()

                # Valid settings (default 900/120) ingest cleanly with metadata
                count = ingest.ingest_documents(reset_db=True, data_dir=tmpdir, db_dir=tmpdir)
                self.assertEqual(count, 3)  # 1 short paragraph + 2 chunks of 1200-char paragraph
                mock_collection.upsert.assert_called_once()
                kwargs = mock_collection.upsert.call_args.kwargs
                for meta in kwargs["metadatas"]:
                    self.assertEqual(meta["chunk_size"], 900)
                    self.assertEqual(meta["chunk_overlap"], 120)


if __name__ == "__main__":
    unittest.main()
