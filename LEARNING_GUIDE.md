# Learning guide

Read the code in this order. Start with one query and three documents on paper.

1. **`python/helper_functions.py`** now loads IDs and texts together. The reference loop recomputes cosine similarity. The optimized path normalizes rows once, then computes all scores with one matrix-vector product. `argpartition` finds the best K without sorting every score. A tie at the cutoff requires inspecting every equal score because partition order is arbitrary.
2. **`python/train_model.py`** keeps the original Word2Vec grid and mean pooling. It now uses the shared selection function and times fitting, pooling and normalization separately. Each improvement saves its own vectors and IDs. The search benchmark runs independently.
3. **`cpp/search.hpp`** defines the data. A `Matrix` owns one flat vector of floats plus a list of IDs. For dimension 128, row 3 starts at offset 384. `row(3)` returns a pointer into that storage. The matrix must stay alive and its vector must not resize during search. A `Match` stores a row index and score. This avoids copying strings for every candidate.
4. **`cpp/search.cpp`** implements the engine. `load_matrix` reads the dimensions, verifies the payload size and reads IDs in row order. `dot_product` multiplies matching coordinates and sums them. `better` orders higher scores first and uses smaller row indices for ties. `keep_best` partially sorts and trims a candidate vector. `search_range` scans a half-open range. `sequential_search` passes the entire matrix.
5. **`parallel_search`** divides N rows into ranges from floor(N × t / T) to floor(N × (t + 1) / T), excluding the end. For 7 rows and 3 threads these are [0,2), [2,4), [4,7). Adjacent boundaries coincide, so no rows are missed or counted twice. Each worker reads shared vectors, captures its own t by value and writes only to its preallocated result slot. The outer vector never grows. Joining makes all completed writes visible before merging.
6. **`cpp/main.cpp`** loads both matrices, runs warm-ups, times search and maps each winning row to an ID. Zero workers selects direct sequential search. One worker still creates and joins a thread, exposing startup cost. The sequential run also writes verification payloads outside the timer.
7. **`python/evaluate_model.py`** selects test rows in saved order and launches the executable. Each binary starts with two little-endian unsigned 32-bit integers (rows, dimension), followed by row-major float32 values and one UTF-8 ID per line. Python checks the returned bytes and IDs, parses rankings, compares scores and measures relevance separately. The benchmark tables preserve per-query times for both workloads.
8. **`tests/` and `CMakeLists.txt`** build the engine and register C++ and Python tests with CTest. Read `search_tests.cpp` for a hand-checkable ranking, `test_search.py` for binary round trips and metrics, and `test_cosine_similarity.py` for the original numerical comparisons. **`python/plot_results.py`** reads the summary CSVs and produces both figures.

## Why local Top-K works

Suppose K is 2 and a worker discards document X. At least two documents from that partition already outrank X. They also outrank X globally, so X cannot enter the global Top-2. The same proof works for any K because every partition uses the same tie rule. With eight workers and K = 10, the final merge sees at most 80 candidates. All document scores are still computed.

## Performance questions

Contiguous rows let a scan read neighboring coordinates together. Precomputed norms remove repeated divisions. Partial sorting keeps the ordered prefix small. Threads can divide independent dot products, but each worker needs memory bandwidth and startup time. On this machine the benefit flattened after four workers. Look at P95 as well as average latency before choosing a thread count.

Review `const` references, pointer lifetime, `std::vector` storage, half-open ranges, comparators, lambda captures, `join()` and `std::chrono::steady_clock`. As a small exercise, trace which worker receives row 5 when N = 7 and T = 3.

## Training environment

The measured run reused the saved model. For a new training environment, Gensim issue [#3665](https://github.com/piskvorky/gensim/issues/3665) affects exact −1 dot products. The local build changed the two BLAS dot pointer declarations in `gensim/models/word2vec_inner.pxd` from `except -1 nogil` to `noexcept nogil` and regenerated all Cython extensions together. The following is a rebuild recipe for the same source change on macOS, with the project environment active and dependencies installed. It requires Git and Xcode Command Line Tools. The local wheel is specific to CPython 3.13 on Apple Silicon.

```sh
python -m pip install Cython==3.3.2 setuptools==84.2.1 wheel==0.48.0
git clone --depth 1 --branch 4.4.0 https://github.com/piskvorky/gensim.git build/gensim-source
cd build/gensim-source
python - <<'PY'
from pathlib import Path
p = Path("gensim/models/word2vec_inner.pxd")
source = p.read_text()
assert source.count("except -1 nogil") == 2
p.write_text(source.replace("except -1 nogil", "noexcept nogil"))
PY
export SDKROOT="$(xcrun --show-sdk-path)"
LDFLAGS="-isysroot $SDKROOT" python -m pip install --no-deps --no-build-isolation --force-reinstall .
cd ../..
```

To identify the exact benchmark inputs, compare SHA-256 hashes of the existing NumPy files.

| File | SHA-256 |
|---|---|
| doc_embeddings.npy | `daaa638a481c7ab855f03e1b43fdab4c5597bfa79e689f34765a1f95628e42d0` |
| query_embeddings.npy | `efd1c9e88156202bb2b02c57d6b5ce8b74e7c9e42f55c2e4f7406a73fa034cbf` |
