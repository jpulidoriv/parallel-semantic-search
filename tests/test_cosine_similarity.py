import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from helper_functions import (
    cosine_similarities,
    cosine_similarity_matrix,
    normalize_embeddings,
)


class CosineSimilarityTests(unittest.TestCase):
    def check_similarities(self, queries, corpus):
        original_queries = queries.copy()
        original_corpus = corpus.copy()
        normalized_queries = normalize_embeddings(queries)
        normalized_corpus = normalize_embeddings(corpus)
        self.assertEqual(normalized_queries.dtype, np.float32)
        self.assertEqual(normalized_corpus.dtype, np.float32)

        for query, normalized_query in zip(queries, normalized_queries):
            expected = cosine_similarities(query, corpus)
            actual = cosine_similarity_matrix(normalized_query, normalized_corpus)
            self.assertEqual(actual.dtype, np.float32)
            self.assertEqual(actual.shape, (len(corpus),))
            self.assertTrue(np.isfinite(actual).all())
            self.assertTrue(np.allclose(actual, expected, rtol=1e-5, atol=1e-6))

        self.assertTrue(np.array_equal(queries, original_queries))
        self.assertTrue(np.array_equal(corpus, original_corpus))

    def test_random_embeddings_with_zero_vectors(self):
        rng = np.random.default_rng(42)
        corpus = rng.normal(size=(257, 128)).astype(np.float32)
        queries = rng.normal(size=(9, 128)).astype(np.float32)
        corpus[0] = 0
        queries[0] = 0
        self.check_similarities(queries, corpus)

    def test_parallel_opposite_orthogonal_and_zero_vectors(self):
        corpus = np.array([[3, 0], [-2, 0], [0, 4], [0, 0]], dtype=np.float32)
        queries = np.array([[5, 0], [0, 0]], dtype=np.float32)
        with np.errstate(divide="raise", invalid="raise"):
            self.check_similarities(queries, corpus)
            scores = cosine_similarity_matrix(
                normalize_embeddings(queries)[0], normalize_embeddings(corpus)
            )
        self.assertTrue(np.allclose(scores, [1, -1, 0, 0]))

    def test_all_zero_embeddings(self):
        with np.errstate(divide="raise", invalid="raise"):
            self.check_similarities(
                np.zeros((2, 128), dtype=np.float32),
                np.zeros((4, 128), dtype=np.float32),
            )

    def test_normalization_dtype_and_row_lengths(self):
        embeddings = np.array([[3, 4], [0, 0], [1e-12, 0]], dtype=np.float64)
        normalized = normalize_embeddings(embeddings)
        self.assertEqual(normalized.dtype, np.float32)
        self.assertTrue(np.allclose(normalized, [[0.6, 0.8], [0, 0], [1, 0]]))
        self.assertTrue(np.allclose(np.linalg.norm(normalized, axis=1), [1, 0, 1]))


if __name__ == "__main__":
    unittest.main()
