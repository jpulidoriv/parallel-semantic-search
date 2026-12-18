#pragma once

#include <cstddef>
#include <string>
#include <vector>

struct Matrix {
    std::size_t dimension;
    std::vector<float> values;
    std::vector<std::string> ids;

    const float* row(std::size_t index) const {
        return values.data() + index * dimension;
    }
};

struct Match {
    std::size_t index;
    float score;
};

using Matches = std::vector<Match>;

Matrix load_matrix(const std::string& path);
float dot_product(const float* a, const float* b, std::size_t dimension);
Matches sequential_search(const Matrix& docs, const float* query, std::size_t k);
Matches parallel_search(const Matrix& docs, const float* query, std::size_t k,
                        std::size_t threads);
