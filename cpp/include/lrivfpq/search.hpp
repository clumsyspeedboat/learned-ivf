/**
 * @file search.hpp
 * @brief Batched query-serving orchestrators.
 *
 * These own the OpenMP parallelism over queries and call the candidate/adc/
 * rerank primitives. They never touch Python: the binding layer releases the
 * GIL around the call and turns a failed @ref Status into an exception.
 *
 * @par Determinism invariant
 * Parallelism is only ever across independent queries, never a reduction over
 * candidates within a query, so results are bit-identical to a serial run.
 */
#pragma once

#include <cstdint>
#include <vector>

#include "lrivfpq/types.hpp"

namespace lrivfpq {

/**
 * @brief Inputs to the LRIVF+PQ batched search.
 *
 * Pointers are non-owning; strides are element counts. @ref lookups must
 * contain at least @ref reps entries.
 */
struct MadaptBatchInput {
    const float* queries = nullptr;  ///< Query matrix (batch_n, q_dim).
    idx_t batch_n = 0;               ///< Number of queries.
    idx_t q_dim = 0;                 ///< Query dimensionality.
    idx_t query_stride0 = 0;         ///< Query row stride in elements.
    idx_t query_stride1 = 0;         ///< Query column stride in elements.

    const std::int32_t* topm = nullptr;  ///< Probe ids (batch_n, reps, m_cap).
    idx_t reps = 0;                      ///< Repetitions.
    idx_t m_cap = 0;                     ///< Probe columns per repetition.
    idx_t topm_stride0 = 0;              ///< Batch stride in elements.
    idx_t topm_stride1 = 0;              ///< Repetition stride in elements.
    idx_t topm_stride2 = 0;              ///< Probe stride in elements.

    const std::int32_t* probe_counts = nullptr;  ///< Per-query probe budget (batch_n).
    const float* keep_ctrl = nullptr;            ///< Per-query keep control (batch_n); see @ref keep_mode.

    const std::vector<LookupView>* lookups = nullptr;  ///< CSR lists, >= reps entries.

    const float* train = nullptr;  ///< Base vectors (train_rows, q_dim).
    idx_t train_rows = 0;          ///< Number of base vectors.
    idx_t train_stride0 = 0;       ///< Row stride in elements.
    idx_t train_stride1 = 0;       ///< Column stride in elements.
    const float* train_sq_norms = nullptr;  ///< Squared norms (train_rows); required for @ref Metric::kL2.

    const std::int32_t* list_ids = nullptr;  ///< Per-point IVF list id (n_points).
    idx_t n_points = 0;                      ///< Number of indexed points.

    const float* centroids = nullptr;  ///< IVF centroids (n_lists, centroid_dim).
    idx_t n_lists = 0;                 ///< Number of IVF lists.
    idx_t centroid_dim = 0;            ///< Centroid dimensionality.
    idx_t centroid_stride0 = 0;        ///< Centroid row stride in elements.
    idx_t centroid_stride1 = 0;        ///< Centroid column stride in elements.

    const float* codebooks = nullptr;  ///< PQ codebooks (pq_m, ksub, dsub).
    idx_t pq_m = 0;                    ///< Number of subquantizers.
    idx_t ksub = 0;                    ///< Codes per subquantizer.
    idx_t dsub = 0;                    ///< Dimensions per subquantizer.
    idx_t codebook_stride0 = 0;        ///< Subquantizer stride in elements.
    idx_t codebook_stride1 = 0;        ///< Code stride in elements.
    idx_t codebook_stride2 = 0;        ///< Dimension stride in elements.

    const std::uint8_t* codes = nullptr;  ///< Packed PQ codes (codes_rows, code_width).
    idx_t codes_rows = 0;                 ///< PQ code row count.
    idx_t code_stride0 = 0;               ///< Row stride in elements.
    idx_t code_stride1 = 0;               ///< Column stride in elements.

    const std::int32_t* dim_perm = nullptr;  ///< Subquantizer-to-physical dim map (pq_m*dsub).

    const float* precomp = nullptr;  ///< Index-side ADC term (n_lists, pq_m, ksub).
    idx_t precomp_stride0 = 0;       ///< List stride in elements.
    idx_t precomp_stride1 = 0;       ///< Subquantizer stride in elements.

    Metric metric = Metric::kInner;              ///< Rerank metric.
    int k = 10;                                  ///< Results per query.
    int min_reps = 1;                            ///< Candidate min-repetition threshold.
    int buffer = 0;                              ///< Candidate truncation cap.
    bool prefilter_enabled = true;               ///< Whether to run the prefix-PQ prefilter.
    int prefix_subq = 0;                         ///< Subquantizers scored in the prefix pass.
    int prefilter_min_candidates = 256;          ///< Floor on candidates kept by the prefilter.
    int return_candidates_k = 256;               ///< Shortlist floor into exact rerank.
    bool exact_rerank = true;                    ///< False returns top-k ADC ids without raw vectors.
    int pq_bits = 8;                             ///< Bit width of each PQ code (1-8).
    KeepMode keep_mode = KeepMode::kFraction;    ///< Interpretation of @ref keep_ctrl.
    double keep_lo = 0.0;                        ///< Lower bound of the difficulty-mapped keep range.
    double keep_hi = 1.0;                        ///< Upper bound of the difficulty-mapped keep range.
};

/**
 * @brief Caller-owned output buffers for @ref search_lrivfpq_batch.
 *
 * All are length @c batch_n except @ref retrieved, which is @c batch_n * @c k.
 */
struct MadaptBatchOutput {
    std::int32_t* retrieved = nullptr;         ///< Top-k ids per query (batch_n, k); -1 padded.
    std::int32_t* candidate_counts = nullptr;  ///< Candidates entering rerank per query.
    std::int32_t* pre_counts = nullptr;        ///< Candidates before the prefilter per query.
    std::int32_t* rerank_counts = nullptr;     ///< Shortlist size sent to exact rerank per query.
    float* keep_used = nullptr;                ///< Effective keep fraction per query.
    float* ambiguity = nullptr;                ///< Prefix ambiguity per query (NaN if not computed).
};

/**
 * @brief Run the LRIVF+PQ serving pipeline over a query batch.
 *
 * @param in       Non-owning inputs.
 * @param out      Caller-owned, pre-allocated output buffers (filled here).
 * @param[out] timings Summed per-stage wall-clock diagnostics.
 * @return @ref Status::success on success, otherwise a failed status whose
 *         message describes the first per-query error encountered.
 */
Status search_lrivfpq_batch(const MadaptBatchInput& in, const MadaptBatchOutput& out, MadaptTimings& timings);

/**
 * @brief Inputs to the uncompressed (exact) batched search.
 *
 * Pointers are non-owning; strides are element counts.
 */
struct ExactBatchInput {
    const float* queries = nullptr;  ///< Query matrix (batch_n, q_dim).
    idx_t batch_n = 0;               ///< Number of queries.
    idx_t q_dim = 0;                 ///< Query dimensionality.
    idx_t query_stride0 = 0;         ///< Query row stride in elements.
    idx_t query_stride1 = 0;         ///< Query column stride in elements.

    const std::int32_t* topm = nullptr;  ///< Probe ids (batch_n, reps, m_cap).
    idx_t reps = 0;                      ///< Repetitions.
    idx_t m_cap = 0;                     ///< Probe columns per repetition.
    idx_t topm_stride0 = 0;              ///< Batch stride in elements.
    idx_t topm_stride1 = 0;              ///< Repetition stride in elements.
    idx_t topm_stride2 = 0;              ///< Probe stride in elements.

    const std::int32_t* probe_counts = nullptr;  ///< Per-query probe budget (batch_n).

    const std::vector<LookupView>* lookups = nullptr;  ///< CSR lists, >= reps entries.

    const float* train = nullptr;  ///< Base vectors (train_rows, q_dim).
    idx_t train_rows = 0;          ///< Number of base vectors.
    idx_t train_stride0 = 0;       ///< Row stride in elements.
    idx_t train_stride1 = 0;       ///< Column stride in elements.
    const float* train_sq_norms = nullptr;  ///< Squared norms; required for @ref Metric::kL2.

    Metric metric = Metric::kInner;  ///< Rerank metric.
    int k = 10;                      ///< Results per query.
    int min_reps = 1;                ///< Candidate min-repetition threshold.
    int buffer = 0;                  ///< Candidate truncation cap.
};

/// @brief Caller-owned output buffers for @ref search_exact_batch.
struct ExactBatchOutput {
    std::int32_t* retrieved = nullptr;         ///< Top-k ids per query (batch_n, k); -1 padded.
    std::int32_t* candidate_counts = nullptr;  ///< Probed-union size per query.
};

/**
 * @brief Collect the probed union per query and exact-rank it.
 *
 * @param in       Non-owning inputs.
 * @param out      Caller-owned, pre-allocated output buffers (filled here).
 * @param[out] timings Summed per-stage wall-clock diagnostics.
 * @return @ref Status::success on success, otherwise a failed status whose
 *         message describes the first per-query error encountered.
 */
Status search_exact_batch(const ExactBatchInput& in, const ExactBatchOutput& out, ExactTimings& timings);

}  // namespace lrivfpq
