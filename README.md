# Parallel Semantic Search

An exact vector search engine in C++17 with a Python training and evaluation pipeline. On an Apple M3, eight worker threads reduced mean search latency from **4.52 ms to 1.48 ms** compared with sequential C++. The ordered Top-10 matched NumPy for all **648 held-out queries** against **57,638 documents**.

[Learning guide](LEARNING_GUIDE.md) · [Test results](results/test.csv) · [Retrieval metrics](results/quality.csv) · [Top-10 predictions](results/top10.csv)

## Design

```text
FiQA corpus → Gensim Word2Vec → mean pooling → L2 normalization → saved matrices
Test IDs → select query rows → NumPy or C++ exact search → ranked rows → metrics
```

FiQA-2018 from [BEIR](https://github.com/beir-cellar/beir) contains financial questions and answers. The pipeline removes URLs and nonletters, lowercases text, tokenizes with NLTK and removes English stop words. Gensim learns 128-dimensional Skip-gram vectors from the corpus alone over 10 epochs with four workers and seed 42. A [grid search](results/grid_search_results.csv) compared windows 5/10, minimum counts 2/5 and negative samples 5/10. Selection used mean Recall@10 on 5,500 train and 500 dev queries. The winner (10, 5, 10) scored **0.19925**. Test labels were reserved for final evaluation.

Each text is represented by the mean of its in-vocabulary word vectors. L2 normalization makes the dot product equal cosine similarity for nonzero rows. Texts with no usable tokens produce a zero vector and score zero. All 6,648 queries were embedded with the same model. Only the 648 test rows enter the full benchmark.

NumPy computes one matrix-vector product per query. Partial selection finds the cutoff and explicitly resolves boundary ties before sorting the winners. C++ scans the same contiguous float32 rows and uses `std::partial_sort`. Both rank by descending score, then ascending document row. The parallel path partitions the same scan across workers, joins them and selects the best ten from their local lists. No index approximation or external C++ search library is used.

## Held-out quality

| Recall@1 | Recall@5 | Recall@10 | Precision@10 | Hit Rate@10 | MRR@10 |
|---:|---:|---:|---:|---:|---:|
| 6.14% | 15.04% | 19.50% | 4.43% | 33.80% | 0.1857 |

Each positive judgment counts once per query. Recall divides hits by relevant documents, precision by ten. Hit rate counts queries with a hit. MRR averages the reciprocal rank of the first hit, with zero for a miss. All metrics are macro averages. At least one relevant document appeared for 219 of 648 questions. The model loses word order and numeric detail. A faster search does not improve relevance.

## Search measurements

Full test set, one query at a time. Time is the mean total search time per pass over 648 queries. Speedup uses sequential C++ as the baseline.

| Engine | Time (s) | Mean (ms) | Median (ms) | P95 (ms) | Queries/s | Speedup | Efficiency |
|---|---:|---:|---:|---:|---:|---:|---:|
| NumPy | 1.414 | 2.183 | 1.952 | 3.089 | 458 | 2.07× | — |
| C++ sequential | 2.932 | 4.524 | 4.389 | 4.671 | 221 | 1.00× | — |
| C++ 1 worker | 2.911 | 4.492 | 4.432 | 4.645 | 223 | 1.01× | 100.7% |
| C++ 2 workers | 1.477 | 2.279 | 2.243 | 2.428 | 439 | 1.99× | 99.3% |
| C++ 4 workers | 0.959 | 1.480 | 1.490 | 1.820 | 675 | 3.06× | 76.4% |
| C++ 8 workers | 0.956 | 1.476 | 1.201 | 2.231 | 678 | 3.07× | 38.3% |

![Latency, speedup and efficiency on the full test set](results/scaling.png)

Four and eight workers had nearly equal mean latency. Four had a lower P95. The small one-worker advantage is consistent with run-to-run variation. Each query scans about 28 MiB of document vectors. Memory bandwidth, cache pressure, mixed core speeds and creating threads on every query may limit scaling. No hardware counters were collected to isolate those effects. NumPy outperformed the simple scalar C++ loop. Eight workers reduced mean time by 32.4% versus NumPy and 67.4% versus sequential C++.

### Matched comparison with the original Python loop

The slower reference recomputes norms in a Python loop and fully sorts scores. All seven engines ran on the [same 32 test queries](results/subset.csv), sampled without replacement with NumPy seed 42. Mean latency was 116.76 ms for the loop, 2.66 ms for NumPy and 1.10 ms for eight C++ workers. The **105.9×** difference versus the loop includes algorithm, implementation and threading changes. Only the C++ comparisons isolate parallelism.

![Matched 32-query comparison on logarithmic axes](results/comparison.png)

### Protocol and validation

- MacBook Air, Apple M3 (4 performance + 4 efficiency cores), 16 GiB, macOS 26.7.3 arm64. Apple Clang 21.0.0, CMake 4.5.1 Release, `-O3 -DNDEBUG -std=c++17`. Python 3.13.0, NumPy 2.5.5 with Apple Accelerate, `VECLIB_MAXIMUM_THREADS=1` requested before launch. Actual BLAS worker counts were not instrumented. Other versions are in [requirements.txt](requirements.txt).
- Three warm-up queries per engine and workload, then three complete passes in fixed order. Python uses `perf_counter` and C++ uses `steady_clock`. Timers include scoring, selection and creation of ranked indices and scores, including thread creation and joining. Loading, export, ID formatting, evaluation, training and disk I/O are excluded. Throughput is sequentially issued single queries per second, without batching.
- [Full timings](results/test_seconds.csv) and [subset timings](results/subset_seconds.csv) are in seconds. Median and P95 pool individual calls. Speedup = baseline time / measured time. Reduction = 100 × (1 − measured time / baseline time). Efficiency = 100 × sequential speedup / workers.
- The sequential executable writes the loaded payload back for byte comparison. NumPy and sequential C++ agreed on all 6,480 ranked test positions, with maximum absolute score error 5.37e−7 or less. All parallel rankings and scores matched sequential C++. The validator reports rank changes and recomputes the disputed score gap in float64 with a 2e−6 absolute tolerance. The [loop comparison](results/subset_ties.csv) swapped ranks 7 and 8 for query 4499 (gap 1.03e−8), preserving its Top-10 set.
- Results reflect one machine and fixed model. The existing checkpoint was reused, so historical training times are unavailable. Future training records fitting, pooling and normalization separately.

## Reproduce

Use Python 3.13, CMake 3.16+ and a C++17 compiler on a little-endian machine. From the repository root on macOS or Linux, create the environment, build and test.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$VIRTUAL_ENV/bin/python"
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

For a fresh checkout, download the [BEIR FiQA archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip) and train once. Local data, model files and binaries are excluded from Git. Skip the download if the data already exists. Skip training when reusing a checkpoint.

```sh
mkdir -p data/raw
curl -fL https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip -o data/raw/fiqa.zip
unzip data/raw/fiqa.zip -d data/raw
python -m nltk.downloader -d "$VIRTUAL_ENV/nltk_data" stopwords punkt_tab
python python/train_model.py
```

The recorded checkpoint used Gensim 4.4.0 rebuilt locally with the [BLAS negative-one fix](https://github.com/piskvorky/gensim/pull/3668). Stock 4.4.0 from pip lacks that patch. See the [build notes](LEARNING_GUIDE.md#training-environment) before retraining. Thread scheduling can change the learned vectors even with a fixed seed.

With the saved arrays, ID lists and metadata under `data/processed/best_model/` and FiQA qrels available, run the benchmark and plots independently of training.

```sh
VECLIB_MAXIMUM_THREADS=1 python python/evaluate_model.py
MPLBACKEND=Agg python python/plot_results.py
```

This regenerates exports and overwrites benchmark CSVs and plots. The included charts describe the recorded M3 run. Update hardware labels when benchmarking elsewhere. To run only the native engine after export, use `build/search data/processed/export/docs.bin data/processed/export/test.bin 10 4 3`. The last three arguments select K, worker count (0 for sequential), and repeats. Output contains run, query ID, elapsed seconds and first-pass triples of row, document ID and score.
