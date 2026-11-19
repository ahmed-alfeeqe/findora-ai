"""Unit tests for the Findora AI pipeline and API endpoints."""
import os
import sys
import unittest
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image

sys.path.insert(0, r"D:\دراسه\مشروع تخرج\findora_ai")
from config import LFW_PATH, EMBEDDINGS_DB_FILE
from face_matcher import FindoraFaceMatcher

class TestFaceMatcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = FindoraFaceMatcher()

    def test_database_loaded(self):
        self.assertGreater(len(self.matcher.entries), 10000)
        self.assertEqual(self.matcher.embedding_dim, 512)

    def test_search_positive(self):
        img_path = str(LFW_PATH / "Colin_Powell" / "Colin_Powell_0001.jpg")
        res = self.matcher.search(img_path, top_k=5)
        self.assertNotIn("error", res)
        self.assertGreater(len(res["candidates"]), 0)
        top = res["candidates"][0]
        self.assertEqual(top["person_name"], "Colin_Powell")
        self.assertAlmostEqual(top["similarity_score"], 1.0, places=2)

    def test_verify_pair(self):
        p1 = str(LFW_PATH / "Colin_Powell" / "Colin_Powell_0001.jpg")
        p2 = str(LFW_PATH / "Colin_Powell" / "Colin_Powell_0002.jpg")
        p3 = str(LFW_PATH / "George_W_Bush" / "George_W_Bush_0001.jpg")

        res_same = self.matcher.verify(p1, p2)
        res_diff = self.matcher.verify(p1, p3)

        self.assertTrue(res_same["same_person"])
        self.assertFalse(res_diff["same_person"])
        self.assertGreater(res_same["similarity_score"], res_diff["similarity_score"])

if __name__ == "__main__":
    unittest.main()
