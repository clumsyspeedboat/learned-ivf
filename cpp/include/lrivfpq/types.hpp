/**
 * @file types.hpp
 * @brief Plain-old-data types shared across the serving core.
 *
 * All indices and strides are 64-bit element counts (never byte counts, never
 * NumPy types), so nothing here depends on Python or NumPy.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace lrivfpq {

/// Signed 64-bit index/stride type used throughout the core (element counts).
using idx_t = std::int64_t;

/**
 * @brief Outcome of a core operation.
 *
 * The batch orchestrators never call into Python, so failures are reported as a
 * status the binding layer turns into an exception, rather than by setting a
 * Python error directly.
 */
struct Status {
    bool ok = true;        ///< Whether the operation succeeded.
    std::string message;   ///< Human-readable error detail when @ref ok is false.

    /// @return A successful status.
    static Status success() { return Status{true, {}}; }
    /// @param msg Error detail. @return A failed status carrying @p msg.
    static Status error(std::string msg) { return Status{false, std::move(msg)}; }
};

/**
 * @brief CSR-style inverted list, a non-owning view over caller-owned buffers.
 *
 * @ref offsets has @ref n_buckets + 1 entries; @ref ids holds the concatenated
 * member ids of every bucket.
 */
struct LookupView {
    const std::int64_t* offsets = nullptr;  ///< Bucket boundaries, length n_buckets+1.
    const std::int32_t* ids = nullptr;      ///< Concatenated member ids, length ids_len.
    idx_t n_buckets = 0;                     ///< Number of buckets.
    idx_t ids_len = 0;                       ///< Total number of member ids.
};

/**
 * @brief One scored candidate in the batched PQ path.
 *
 * Carrying the unique-list slot alongside the running ADC score lets the
 * full-depth pass resume from the prefix partial sum instead of rescoring the
 * leading subquantizers.
 */
struct ScoredCandidate {
    float score;        ///< Running ADC score.
    std::int32_t id;    ///< Point id.
    std::int32_t slot;  ///< Index into the per-query unique-list ADC tables.
};

/**
 * @brief Per-query ADC tables for the unique geometric lists in a candidate set.
 */
struct CandidateTables {
    std::vector<std::int32_t> slots;  ///< Per-candidate slot into @ref tables.
    std::vector<float> tables;        ///< (n_unique, pq_m, ksub) row-major ADC tables.
};

/**
 * @brief Stage timings accumulated (summed) across query threads.
 *
 * Diagnostics only; the summation order is non-deterministic under parallelism.
 */
struct MadaptTimings {
    double collect_s = 0.0;    ///< Candidate collection seconds.
    double prefilter_s = 0.0;  ///< Prefix-PQ prefilter seconds.
    double adc_s = 0.0;        ///< Full ADC scoring seconds.
    double rerank_s = 0.0;     ///< Exact rerank seconds.
};

/// @brief Stage timings for the uncompressed (exact) batched search.
struct ExactTimings {
    double collect_s = 0.0;  ///< Candidate collection seconds.
    double rerank_s = 0.0;   ///< Exact rerank seconds.
};

/// @brief Interpretation of the keep_ctrl input for the PQ prefilter.
enum class KeepMode : int {
    kFraction = 0,   ///< keep_ctrl holds per-query keep fractions directly.
    kDifficulty = 1  ///< keep_ctrl holds router difficulty; blend with prefix ambiguity.
};

/// @brief Similarity metric used for exact reranking.
enum class Metric : int {
    kInner = 0,  ///< Rank by inner product.
    kL2 = 1      ///< Rank by negative squared L2 distance (from precomputed norms).
};

}  // namespace lrivfpq
