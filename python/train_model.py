from pathlib import Path
from time import perf_counter
from helper_functions import (
    load_texts,
    top_k_indices,
    normalize_embeddings,
    cosine_similarity_matrix,
)
from gensim.models import Word2Vec
import numpy as np
import json
import pandas as pd


def create_doc_or_query_embedding(text, model):
    embeddings_sum = np.zeros(model.vector_size, dtype=np.float32)
    count = 0
    for word in text:
        if word in model.wv:
            count += 1
            embeddings_sum += model.wv[word]
    if count == 0:
        return embeddings_sum
    return embeddings_sum / count


PROJECT_ROOT = Path(__file__).resolve().parent.parent
corpus_path = PROJECT_ROOT / "data" / "raw" / "fiqa" / "corpus.jsonl"
queries_path = PROJECT_ROOT / "data" / "raw" / "fiqa" / "queries.jsonl"
qrels_path = PROJECT_ROOT / "data" / "raw" / "fiqa" / "qrels"
train_qrels = pd.read_csv(qrels_path / "train.tsv", sep="\t", dtype=str)
dev_qrels = pd.read_csv(qrels_path / "dev.tsv", sep="\t", dtype=str)

evaluation_qrels = pd.concat([train_qrels, dev_qrels], ignore_index=True)
evaluation_qrels["score"] = pd.to_numeric(evaluation_qrels["score"])

relevant_docs_by_query = {}
for _, row in evaluation_qrels.iterrows():
    if row["score"] > 0:
        query_id = row["query-id"]
        if query_id not in relevant_docs_by_query:
            relevant_docs_by_query[query_id] = set()
        relevant_docs_by_query[query_id].add(row["corpus-id"])

evaluation_query_ids = sorted(relevant_docs_by_query)

results = []
results_path = PROJECT_ROOT / "results" / "grid_search_results.csv"
results_path.parent.mkdir(parents=True, exist_ok=True)
best_result = None
best_model_path = PROJECT_ROOT / "data" / "processed" / "best_model"
best_model_path.mkdir(parents=True, exist_ok=True)

docs_id, docs = load_texts(corpus_path)
queries_id, queries = load_texts(queries_path)

query_id_to_index = {
    query_id: idx
    for idx, query_id in enumerate(queries_id)
}


WINDOWS = [5, 10]
MIN_COUNTS = [2, 5]
NEGATIVE = [5, 10]
TOP_K = 10

for window in WINDOWS:
    for min_count in MIN_COUNTS:
        for negative in NEGATIVE:
            print(
                f"Training: window={window}, min_count={min_count}, "
                f"negative={negative}",
                flush=True,
            )
            start = perf_counter()
            model = Word2Vec(sentences=docs,
                            vector_size=128,
                            window = window,
                            min_count = min_count,
                            sg = 1,
                            negative = negative,
                            epochs = 10,
                            workers = 4,
                            seed = 42)

            training_seconds = perf_counter() - start
            start = perf_counter()
            doc_embeddings = np.zeros(
                (len(docs), model.vector_size),
                dtype=np.float32
            )
            query_embeddings = np.zeros(
                (len(queries), model.vector_size),
                dtype=np.float32
            )
            for i in range(len(doc_embeddings)):
                doc_embeddings[i] = create_doc_or_query_embedding(docs[i], model)

            for i in range(len(query_embeddings)):
                query_embeddings[i] = create_doc_or_query_embedding(queries[i], model)

            embedding_seconds = perf_counter() - start
            start = perf_counter()
            doc_embeddings = normalize_embeddings(doc_embeddings)
            query_embeddings = normalize_embeddings(query_embeddings)

            normalization_seconds = perf_counter() - start
            query_with_top_k_scores = {}
            recalls = []
            for query_id in evaluation_query_ids:
                idx = query_id_to_index[query_id]
                query_embedding = query_embeddings[idx]
                scores = cosine_similarity_matrix(query_embedding, doc_embeddings)
                indices = top_k_indices(scores, TOP_K)

                relevant_ids = relevant_docs_by_query[query_id]
                retrieved_ids = {docs_id[index] for index in indices}
                hits = relevant_ids & retrieved_ids
                recalls.append(len(hits) / len(relevant_ids))

            mean_recall = float(np.mean(recalls))
            results.append({
                "window": window,
                "min_count": min_count,
                "negative": negative,
                "recall_at_10": mean_recall,
                "evaluated_queries": len(recalls),
                "training_seconds": training_seconds,
                "embedding_seconds": embedding_seconds,
                "normalization_seconds": normalization_seconds,
            })
            pd.DataFrame(results).to_csv(results_path, index=False)
            print(f"Recall@{TOP_K}: {mean_recall:.6f}", flush=True)

            if best_result is None or mean_recall > best_result["recall_at_10"]:
                model.save(str(best_model_path / "word2vec.model"))
                np.save(best_model_path / "doc_embeddings.npy", doc_embeddings)
                np.save(best_model_path / "query_embeddings.npy", query_embeddings)

                with open(best_model_path / "docs_id.json", "w", encoding="utf-8") as file:
                    json.dump(docs_id, file, ensure_ascii=False)
                with open(best_model_path / "queries_id.json", "w", encoding="utf-8") as file:
                    json.dump(queries_id, file, ensure_ascii=False)

                metadata = {
                    **results[-1],
                    "vector_size": model.vector_size,
                    "epochs": model.epochs,
                    "sg": model.sg,
                    "workers": model.workers,
                    "seed": model.seed,
                    "top_k": TOP_K,
                    "evaluation_splits": ["train", "dev"],
                    "normalized": True,
                    "dtype": str(doc_embeddings.dtype),
                    "doc_embeddings_shape": list(doc_embeddings.shape),
                    "query_embeddings_shape": list(query_embeddings.shape),
                }
                with open(best_model_path / "metadata.json", "w", encoding="utf-8") as file:
                    json.dump(metadata, file, indent=4)

                best_result = results[-1].copy()
                print(f"Best model saved to: {best_model_path}", flush=True)

print(f"Best configuration: {best_result}")
print(f"Results saved to: {results_path}")
