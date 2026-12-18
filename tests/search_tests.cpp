#include "search.hpp"

#include <algorithm>
#include <stdexcept>

void check(bool passed) {
    if (!passed) {
        throw std::runtime_error("Unexpected search result");
    }
}

int main() {
    Matrix docs{2, {1, 0, 0, 1, -1, 0, 1, 0, 0, 0}, {"a", "b", "c", "d", "e"}};
    float query[] = {1, 0};
    float zero[] = {0, 0};
    float a[] = {1, 2, 3};
    float b[] = {-1, 0, 3};
    check(dot_product(a, b, 3) == 8);
    const std::vector<std::size_t> expected{0, 3, 1, 4, 2};
    for (auto k : {0, 1, 3, 5, 10}) {
        for (auto q : {query, zero}) {
            auto reference = sequential_search(docs, q, k);
            check(reference.size() == std::min<std::size_t>(k, 5));
            for (int threads : {1, 2, 3, 4, 8}) {
                auto matches = parallel_search(docs, q, k, threads);
                check(matches.size() == reference.size());
                for (std::size_t i = 0; i < matches.size(); ++i) {
                    check(reference[i].index == (q == zero ? i : expected[i]));
                    check(matches[i].index == reference[i].index);
                    check(matches[i].score == reference[i].score);
                }
            }
        }
    }
}
