/**
 * @file rerank.hpp
 * @brief Candidate pruning, difficulty estimation, and exact reranking.
 */
#pragma once

#include <cstdint>
#include <vector>

#include "lrivfpq/types.hpp"

namespace lrivfpq {

/**
 * @brief Keep the @p keep_n smallest-scoring items in place.
 *
 * Uses deterministic (score, id) tie-breaking and preserves each item's slot
 * and running score.
 *
 * @param[in,out] items Candidates; truncated to the kept subset.
 * @param keep_n Number of items to keep (clamped to [0, items.size()]).
 */
void select_smallest_items(std::vector<ScoredCandidate>& items, int keep_n);

/**
 * @brief Return the lowest-scoring ADC candidates in deterministic order.
 *
 * The terminal codes-only ranking is fully sorted by (score, id), unlike the
 * unordered retained subset produced by @ref select_smallest_items.
 */
std::vector<std::int32_t> select_top_adc_ids(std::vector<ScoredCandidate> items, int k);

/**
 * @brief Per-query prefix ambiguity from the dispersion of prefix ADC scores.
 *
 * With @c sep = (p50 - p05) / (p95 - p05) measuring how well the best
 * candidates separate from the bulk, ambiguity is @c 1-sep clamped to [0, 1].
 * Fewer than 8 items yields 0.5.
 *
 * @param items         Prefix-scored candidates.
 * @param[in,out] scratch Reused working storage (resized internally).
 * @return Ambiguity in [0, 1].
 */
float prefix_ambiguity_from_scores(const std::vector<ScoredCandidate>& items, std::vector<float>& scratch);

/**
 * @brief Blend router difficulty with prefix ambiguity.
 *
 * Shared with the Python reference (@c _adaptive_keep_components): the router
 * difficulty is raised by prefix ambiguity but never lowered below the router
 * signal alone.
 *
 * @param router_difficulty Router-provided difficulty, clamped to [0, 1].
 * @param ambiguity         Prefix ambiguity, clamped to [0, 1].
 * @return Blended difficulty in [router_difficulty, 1].
 */
float blend_difficulty(float router_difficulty, float ambiguity);

/**
 * @brief Exact-rank @p ids against the query and return the top-@p k.
 *
 * Results are ordered by (score desc, id asc). @ref Metric::kInner ranks by dot
 * product; @ref Metric::kL2 by negative squared L2 distance reconstructed from
 * precomputed train norms.
 *
 * @param ids            Candidate ids to rank.
 * @param query_data     Query matrix base pointer.
 * @param query_row      Query row index.
 * @param query_stride0  Query row stride in elements.
 * @param query_stride1  Query column stride in elements.
 * @param train_data     Base vector matrix pointer.
 * @param train_rows     Number of base vectors (bounds check).
 * @param dim            Vector dimensionality.
 * @param train_stride0  Row stride of @p train_data in elements.
 * @param train_stride1  Column stride of @p train_data in elements.
 * @param train_sq_norms Precomputed squared norms; required for @ref Metric::kL2.
 * @param metric         Similarity metric.
 * @param k              Number of results to return.
 * @return Top-@p k ids in ranked order.
 * @throws std::runtime_error if an id is out of range for the base vectors.
 */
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
        int k);

}  // namespace lrivfpq
