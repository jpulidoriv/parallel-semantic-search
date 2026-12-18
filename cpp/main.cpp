#include "search.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

void write_loaded_data(const Matrix& matrix, const std::string& path) {
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(matrix.values.data()),
                 matrix.values.size() * sizeof(float));
    for (const auto& id : matrix.ids) {
        output << id << '\n';
    }
    if (!output) {
        throw std::runtime_error("Cannot write verification file");
    }
}

int main(int argc, char** argv) {
    try {
        if (argc != 6) {
            throw std::invalid_argument("Usage: search docs.bin queries.bin k threads repeats");
        }
        const auto docs = load_matrix(argv[1]);
        const auto queries = load_matrix(argv[2]);
        const int k = std::stoi(argv[3]);
        const int threads = std::stoi(argv[4]);
        const int repeats = std::stoi(argv[5]);
        if (queries.dimension != docs.dimension || k < 1 || threads < 0 || repeats < 1) {
            throw std::invalid_argument("Invalid dimensions, k, threads or repeats");
        }
        if (threads == 0) {
            write_loaded_data(docs, std::string(argv[1]) + ".check");
            write_loaded_data(queries, std::string(argv[2]) + ".check");
        }

        using Clock = std::chrono::steady_clock;
        std::cout << std::setprecision(9);
        for (int run = 0; run <= repeats; ++run) {
            const auto count = run == 0 ? std::min<std::size_t>(3, queries.ids.size())
                                        : queries.ids.size();
            for (std::size_t i = 0; i < count; ++i) {
                const float* query = queries.row(i);
                const auto start = Clock::now();
                Matches matches = threads == 0 ? sequential_search(docs, query, k)
                                               : parallel_search(docs, query, k, threads);
                const auto elapsed = std::chrono::duration<double>(Clock::now() - start);
                if (run == 0) {
                    continue;
                }
                std::cout << run << '\t' << queries.ids[i] << '\t' << elapsed.count();
                if (run == 1) {
                    for (const auto& match : matches) {
                        std::cout << '\t' << match.index << '\t' << docs.ids[match.index]
                                  << '\t' << match.score;
                    }
                }
                std::cout << '\n';
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
