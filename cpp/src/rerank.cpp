#include "lrivfpq/rerank.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace lrivfpq {

void select_smallest_items(std::vector<ScoredCandidate>& items, int keep_n) {
    const int n = static_cast<int>(items.size());
    keep_n = std::max(0, std::min(keep_n, n));
    if (keep_n >= n) {
        return;
    }
    auto cmp = [](const ScoredCandidate& left, const ScoredCandidate& right) {
        if (left.score != right.score) {
            return left.score < right.score;
        }
        return left.id < right.id;
    };
    std::nth_element(items.begin(), items.begin() + keep_n, items.end(), cmp);
    items.resize(static_cast<std::size_t>(keep_n));
}

std::vector<std::int32_t> select_top_adc_ids(std::vector<ScoredCandidate> items, int k) {
    const int top_n = std::min<int>(std::max(k, 0), static_cast<int>(items.size()));
    auto cmp = [](const ScoredCandidate& left, const ScoredCandidate& right) {
        if (left.score != right.score) {
            return left.score < right.score;
        }
        return left.id < right.id;
    };
    if (top_n < static_cast<int>(items.size())) {
        std::nth_element(items.begin(), items.begin() + top_n, items.end(), cmp);
        items.resize(static_cast<std::size_t>(top_n));
    }
    std::sort(items.begin(), items.end(), cmp);
    std::vector<std::int32_t> out;
    out.reserve(items.size());
    for (const ScoredCandidate& item : items) {
        out.push_back(item.id);
    }
    return out;
}

float prefix_ambiguity_from_scores(const std::vector<ScoredCandidate>& items, std::vector<float>& scratch) {
    const std::size_t n = items.size();
    if (n < 8) {
        return 0.5f;
    }
    scratch.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        scratch[i] = items[i].score;
    }
    const std::size_t i05 = (n - 1) * 5 / 100;
    const std::size_t i50 = (n - 1) / 2;
    const std::size_t i95 = (n - 1) * 95 / 100;
    std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(i05), scratch.end());
    std::nth_element(scratch.begin() + static_cast<std::ptrdiff_t>(i05), scratch.begin() + static_cast<std::ptrdiff_t>(i50), scratch.end());
    std::nth_element(scratch.begin() + static_cast<std::ptrdiff_t>(i50), scratch.begin() + static_cast<std::ptrdiff_t>(i95), scratch.end());
    const float p05 = scratch[i05];
    const float p50 = scratch[i50];
    const float p95 = scratch[i95];
    const float denom = p95 - p05;
    if (!(denom > 0.0f)) {
        return 1.0f;
    }
    const float sep = (p50 - p05) / denom;
    return std::min(1.0f, std::max(0.0f, 1.0f - sep));
}

float blend_difficulty(float router_difficulty, float ambiguity) {
    const float rd = std::min(1.0f, std::max(0.0f, router_difficulty));
    const float amb = std::min(1.0f, std::max(0.0f, ambiguity));
    const float blended = 0.70f * rd + 0.30f * amb + 0.15f * rd * amb;
    return std::min(1.0f, std::max(rd, blended));
}

std::vector<std::int32_t> select_top_exact(
        const std::vector<std::int32_t>& ids,
        const float* query_data,
        idx_t query_row,
        idx_t query_stride0,
        idx_t query_stride1,
        const float* train_data,
        idx_t train_rows,
        idx_t dim,
        idx_t train_stride0,
        idx_t train_stride1,
        const float* train_sq_norms,
        Metric metric,
        int k) {
    std::vector<std::pair<float, std::int32_t>> scored;
    scored.reserve(ids.size());
    float q_norm = 0.0f;
    if (metric == Metric::kL2) {
        for (idx_t d = 0; d < dim; ++d) {
            const float qv = query_data[query_row * query_stride0 + d * query_stride1];
            q_norm += qv * qv;
        }
    }
    for (const std::int32_t id : ids) {
        if (id < 0 || id >= train_rows) {
            throw std::runtime_error("rerank id is out of range for train vectors");
        }
        float dot = 0.0f;
        for (idx_t d = 0; d < dim; ++d) {
            dot += query_data[query_row * query_stride0 + d * query_stride1] * train_data[id * train_stride0 + d * train_stride1];
        }
        const float score = metric == Metric::kL2 ? -(train_sq_norms[id] + q_norm - 2.0f * dot) : dot;
        scored.emplace_back(score, id);
    }
    const int top_n = std::min<int>(std::max(k, 0), static_cast<int>(scored.size()));
    auto cmp = [](const auto& left, const auto& right) {
        if (left.first != right.first) {
            return left.first > right.first;
        }
        return left.second < right.second;
    };
    if (top_n < static_cast<int>(scored.size())) {
        std::nth_element(scored.begin(), scored.begin() + top_n, scored.end(), cmp);
        scored.resize(static_cast<std::size_t>(top_n));
    }
    std::sort(scored.begin(), scored.end(), cmp);
    std::vector<std::int32_t> out;
    out.reserve(scored.size());
    for (const auto& item : scored) {
        out.push_back(item.second);
    }
    return out;
}

}  // namespace lrivfpq
