import csv
import json
import subprocess
import struct
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from helper_functions import cosine_similarities, cosine_similarity_matrix, top_k_indices

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "data/processed/best_model"
EXPORT = ROOT / "data/processed/export"
RESULTS = ROOT / "results"
K = 10
REPEATS = 3


def load_inputs():
    metadata = json.loads((MODEL / "metadata.json").read_text())
    if metadata["evaluation_splits"] != ["train", "dev"] or not metadata["normalized"]:
        raise ValueError("Expected normalized embeddings selected on train and dev")
    docs = np.load(MODEL / "doc_embeddings.npy")
    queries = np.load(MODEL / "query_embeddings.npy")
    doc_ids = json.loads((MODEL / "docs_id.json").read_text())
    query_ids = json.loads((MODEL / "queries_id.json").read_text())
    for matrix, ids in [(docs, doc_ids), (queries, query_ids)]:
        if matrix.shape != (len(ids), metadata["vector_size"]) or len(set(ids)) != len(ids):
            raise ValueError("Invalid ID alignment or dimensions")
        norms = np.linalg.norm(matrix, axis=1)
        if matrix.dtype != np.float32 or not np.all((norms == 0) | np.isclose(norms, 1)):
            raise ValueError("Expected normalized float32 rows")

    qrels = ROOT / "data/raw/fiqa/qrels"
    relevant = {}
    with (qrels / "test.tsv").open() as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if float(row["score"]) > 0:
                relevant.setdefault(row["query-id"], set()).add(row["corpus-id"])
    for split in ["train", "dev"]:
        with (qrels / f"{split}.tsv").open() as file:
            if any(row["query-id"] in relevant for row in csv.DictReader(file, delimiter="\t")):
                raise ValueError("Test query found in development data")
    rows = [i for i, query_id in enumerate(query_ids) if query_id in relevant]
    if len(rows) != len(relevant) or not set.union(*relevant.values()).issubset(doc_ids):
        raise ValueError("Missing test queries or documents")
    return docs, doc_ids, queries[rows], [query_ids[i] for i in rows], relevant


def export_matrix(path, matrix, ids):
    if len(matrix) != len(ids) or any(not id_ or "\n" in id_ or "\t" in id_ for id_ in ids):
        raise ValueError("Invalid matrix IDs")
    with path.open("wb") as file:
        file.write(struct.pack("<II", *matrix.shape))
        matrix.astype("<f4", copy=False).tofile(file)
        file.write(("\n".join(ids) + "\n").encode())


def python_search(docs, queries, original):
    times = []
    rankings = []
    for run in range(REPEATS + 1):
        for query in (queries[:3] if run == 0 else queries):
            start = perf_counter()
            if original:
                scores = np.asarray(cosine_similarities(query, docs))
                indices = np.argsort(-scores, kind="stable")[:K]
            else:
                scores = cosine_similarity_matrix(query, docs)
                indices = top_k_indices(scores, K)
            top_scores = scores[indices]
            elapsed = perf_counter() - start
            if run:
                times.append(elapsed)
            if run == 1:
                rankings.append((indices, top_scores))
    return times, rankings


def cpp_search(binary, docs_path, queries_path, doc_ids, query_ids, threads, repeats):
    command = [binary, docs_path, queries_path, str(K), str(threads), str(repeats)]
    output = subprocess.check_output(command, text=True)
    if threads == 0:
        for path in [docs_path, queries_path]:
            check = Path(str(path) + ".check")
            if check.read_bytes() != path.read_bytes()[8:]:
                raise ValueError("C++ loaded different vectors or IDs")
            check.unlink()
    times = []
    rankings = []
    for line in output.splitlines():
        run, query_id, seconds, *fields = line.split("\t")
        if query_id != query_ids[len(times) % len(query_ids)]:
            raise ValueError("Query order mismatch")
        times.append(float(seconds))
        if run == "1":
            indices = np.array(fields[::3], dtype=int)
            if [doc_ids[i] for i in indices] != fields[1::3]:
                raise ValueError("Document ID mismatch")
            rankings.append((indices, np.array(fields[2::3], dtype=np.float32)))
    if len(times) != repeats * len(query_ids) or len(rankings) != len(query_ids):
        raise ValueError("Incomplete benchmark output")
    return times, rankings


def evaluate(rankings, query_ids, doc_ids, relevant):
    rows = []
    for query_id, (indices, scores) in zip(query_ids, rankings):
        expected = relevant[query_id]
        hits = [doc_ids[i] in expected for i in indices]
        first = hits.index(True) + 1 if any(hits) else 0
        rows.append([sum(hits[:k]) / len(expected) for k in (1, 5, 10)] +
                    [sum(hits) / 10, float(any(hits)), 1 / first if first else 0])
    names = ["recall@1", "recall@5", "recall@10", "precision@10", "hit_rate@10", "mrr@10"]
    return dict(zip(names, np.mean(rows, axis=0)))


def compare(reference, rankings, queries, docs, query_ids, name):
    max_error = 0
    differences = []
    for i, ((expected, scores), (actual, values)) in enumerate(zip(reference, rankings)):
        if len(actual) != K or len(set(actual)) != K:
            raise ValueError("Invalid Top-K")
        max_error = max(max_error, float(np.max(np.abs(scores - values))))
        if not np.allclose(scores, values, rtol=0, atol=2e-6):
            raise ValueError(f"Score mismatch for {query_ids[i]} in {name}")
        if not np.array_equal(expected, actual):
            for rank in np.flatnonzero(expected != actual):
                a, b = expected[rank], actual[rank]
                query = queries[i].astype(np.float64)
                gap = abs(docs[a] @ query - docs[b] @ query)
                if gap > 2e-6 or name.startswith("threads"):
                    raise ValueError(f"Ranking mismatch in {name}, query {query_ids[i]}")
                differences.append([name, query_ids[i], rank + 1, a, b, gap])
    print(name, "max score error", max_error, "near-tie positions", len(differences), flush=True)
    return differences


def summarize(times, count):
    rows = []
    totals = {name: sum(values) / REPEATS for name, values in times.items()}
    for name, values in times.items():
        total = totals[name]
        row = dict(engine=name, queries=count, repeats=REPEATS, total_s=total,
                   mean_ms=1000 * total / count, median_ms=1000 * np.median(values),
                   p95_ms=1000 * np.percentile(values, 95), qps=count / total)
        for baseline in ["loop", "numpy", "sequential"]:
            if baseline in totals:
                row[f"speedup_vs_{baseline}"] = totals[baseline] / total
                row[f"reduction_vs_{baseline}_pct"] = 100 * (1 - total / totals[baseline])
        if name.startswith("threads"):
            row["efficiency_pct"] = 100 * row["speedup_vs_sequential"] / int(name[-1])
        rows.append(row)
    return pd.DataFrame(rows)


def benchmark(label, docs, doc_ids, queries, query_ids, relevant):
    docs_path = EXPORT / "docs.bin"
    queries_path = EXPORT / f"{label}.bin"
    export_matrix(queries_path, queries, query_ids)
    times = {}
    times["numpy"], reference = python_search(docs, queries, False)
    quality = {"numpy": evaluate(reference, query_ids, doc_ids, relevant)}
    differences = []
    if label == "subset":
        times["loop"], rankings = python_search(docs, queries, True)
        differences += compare(reference, rankings, queries, docs, query_ids, "loop")
    for threads in [0, 1, 2, 4, 8]:
        name = "sequential" if threads == 0 else f"threads_{threads}"
        times[name], rankings = cpp_search(ROOT / "build/search", docs_path, queries_path,
                                          doc_ids, query_ids, threads, REPEATS)
        if threads == 0:
            sequential = rankings
            differences += compare(reference, rankings, queries, docs, query_ids, name)
        else:
            compare(sequential, rankings, queries, docs, query_ids, name)
        quality[name] = evaluate(rankings, query_ids, doc_ids, relevant)

    summary = summarize(times, len(queries))
    summary.to_csv(RESULTS / f"{label}.csv", index=False, float_format="%.9g")
    pd.DataFrame(times, index=pd.MultiIndex.from_product(
        [range(1, REPEATS + 1), query_ids], names=["run", "query_id"]
    )).to_csv(RESULTS / f"{label}_seconds.csv")
    pd.DataFrame(differences, columns=["engine", "query", "rank", "numpy_row", "other_row",
                                       "float64_gap"]).to_csv(RESULTS / f"{label}_ties.csv", index=False)
    if label == "test":
        pd.DataFrame(quality).T.to_csv(RESULTS / "quality.csv", index_label="engine")
        with (RESULTS / "top10.csv").open("w") as file:
            writer = csv.writer(file)
            writer.writerow(["query_id", "rank", "row", "doc_id", "score"])
            for query_id, (indices, scores) in zip(query_ids, reference):
                for rank, index in enumerate(indices):
                    writer.writerow([query_id, rank + 1, index, doc_ids[index], scores[rank]])


def main():
    EXPORT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    docs, doc_ids, queries, query_ids, relevant = load_inputs()
    export_matrix(EXPORT / "docs.bin", docs, doc_ids)
    sample = np.random.default_rng(42).choice(len(queries), size=32, replace=False)
    benchmark("subset", docs, doc_ids, queries[sample], [query_ids[i] for i in sample], relevant)
    benchmark("test", docs, doc_ids, queries, query_ids, relevant)


if __name__ == "__main__":
    main()
