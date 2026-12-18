#include "search.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <thread>

Matrix load_matrix(const std::string& path) {
    static_assert(sizeof(float) == 4);
    std::ifstream input(path, std::ios::binary);
    std::uint32_t rows = 0, dimension = 0;
    input.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    input.read(reinterpret_cast<char*>(&dimension), sizeof(dimension));
    if (!input || !rows || !dimension) {
        throw std::runtime_error("Invalid matrix header: " + path);
    }

    auto start = input.tellg();
    input.seekg(0, std::ios::end);
    auto available = input.tellg() - start;
    input.seekg(start);
    if (available < 0 || rows > std::size_t(available) / sizeof(float) / dimension) {
        throw std::runtime_error("Truncated matrix: " + path);
    }

    Matrix matrix;
    matrix.dimension = dimension;
    matrix.values.resize(std::size_t(rows) * dimension);
    input.read(reinterpret_cast<char*>(matrix.values.data()), matrix.values.size() * sizeof(float));
    for (std::size_t i = 0; i < rows; ++i) {
        std::string id;
        if (!std::getline(input, id) || id.empty()) {
            throw std::runtime_error("Missing ID: " + path);
        }
        matrix.ids.push_back(id);
    }
    if (input.peek() != EOF) {
        throw std::runtime_error("Extra data: " + path);
    }
    return matrix;
}

float dot_product(const float* a, const float* b, std::size_t dimension) {
    float score = 0;
    for (std::size_t i = 0; i < dimension; ++i) {
        score += a[i] * b[i];
    }
    return score;
}

static bool better(const Match& a, const Match& b) {
    if (a.score == b.score) {
        return a.index < b.index;
    }
    return a.score > b.score;
}

static void keep_best(Matches& matches, std::size_t k) {
    k = std::min(k, matches.size());
    std::partial_sort(matches.begin(), matches.begin() + k, matches.end(), better);
    matches.resize(k);
}

static Matches search_range(const Matrix& docs, const float* query, std::size_t k,
                            std::size_t start, std::size_t end) {
    Matches matches;
    matches.reserve(end - start);
    for (std::size_t index = start; index < end; ++index) {
        float score = dot_product(query, docs.row(index), docs.dimension);
        matches.push_back({index, score});
    }
    keep_best(matches, k);
    return matches;
}

Matches sequential_search(const Matrix& docs, const float* query, std::size_t k) {
    return search_range(docs, query, k, 0, docs.ids.size());
}

Matches parallel_search(const Matrix& docs, const float* query, std::size_t k,
                        std::size_t threads) {
    if (threads == 0) {
        throw std::invalid_argument("Thread count must be positive");
    }
    const auto count = docs.ids.size();
    threads = std::min(threads, count);
    std::vector<Matches> local(threads);
    std::vector<std::thread> workers;
    workers.reserve(threads);
    try {
        for (std::size_t t = 0; t < threads; ++t) {
            workers.emplace_back([&, t] {
                const auto start = count * t / threads;
                const auto end = count * (t + 1) / threads;
                local[t] = search_range(docs, query, k, start, end);
            });
        }
    } catch (...) {
        for (auto& worker : workers) {
            worker.join();
        }
        throw;
    }

    for (auto& worker : workers) {
        worker.join();
    }
    Matches candidates;
    for (std::size_t t = 0; t < threads; ++t) {
        candidates.insert(candidates.end(), local[t].begin(), local[t].end());
    }
    keep_best(candidates, k);
    return candidates;
}
