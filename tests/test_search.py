import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from evaluate_model import cpp_search, evaluate, export_matrix
from helper_functions import normalize_embeddings, top_k_indices


class SearchTests(unittest.TestCase):
    def test_ties_at_cutoff(self):
        scores = np.array([3, 1, 3, 3, 0, 4])
        for k in [0, 1, 2, 4, 9]:
            expected = np.argsort(-scores, kind="stable")[:k]
            np.testing.assert_array_equal(top_k_indices(scores, k), expected)

    def test_metrics(self):
        rankings = [(np.arange(10), None), (np.arange(10), None)]
        ids = list(map(str, range(12)))
        metrics = evaluate(rankings, ["a", "b"], ids, {"a": {"1", "7"}, "b": {"11"}})
        np.testing.assert_allclose(list(metrics.values()), [0, 0.25, 0.5, 0.1, 0.5, 0.25])

    def test_binary_and_rankings(self):
        binary = os.environ.get("SEARCH_BINARY", ROOT / "build/search")
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as folder:
            docs_path = Path(folder) / "docs.bin"
            queries_path = Path(folder) / "queries.bin"
            for dimension in [3, 17, 128]:
                docs = normalize_embeddings(rng.normal(size=(23, dimension)))
                queries = normalize_embeddings(rng.normal(size=(4, dimension)))
                queries[0] = 0
                docs[2] = 0
                docs[1] = docs[0] = queries[1]
                doc_ids = [f"d{i}" for i in range(len(docs))]
                query_ids = [f"q{i}" for i in range(len(queries))]
                export_matrix(docs_path, docs, doc_ids)
                export_matrix(queries_path, queries, query_ids)
                for threads in [0, 1, 2, 4, 8]:
                    _, rankings = cpp_search(binary, docs_path, queries_path, doc_ids,
                                             query_ids, threads, 1)
                    for query, (indices, values) in zip(queries, rankings):
                        scores = docs @ query
                        expected = top_k_indices(scores, 10)
                        np.testing.assert_array_equal(indices, expected)
                        np.testing.assert_allclose(values, scores[expected], atol=2e-6, rtol=0)
