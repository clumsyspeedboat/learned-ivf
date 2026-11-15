/**
 * @file adc.hpp
 * @brief Asymmetric distance computation (ADC) for product-quantized candidates.
 */
#pragma once

#include <cstdint>
#include <vector>

#include "lrivfpq/types.hpp"

namespace lrivfpq {

/**
 * @brief Build full-depth ADC tables once per query via a precomputed
 *        decomposition.
 *
 * @f[
 *   T[l][j][c] = \lVert (q - C_l)_j - y_{j,c} \rVert^2
 *              = \underbrace{\lVert (q - C_l)_j \rVert^2}_{A}
 *              + \underbrace{(\lVert y_{j,c}\rVert^2 + 2\,C_l\cdot y_{j,c})}_{B\ (\text{index-side})}
 *              - \underbrace{2\,q_j\cdot y_{j,c}}_{Q\ (\text{per query})}
 * @f]
 *
 * @p dim_perm maps subquantizer-space dimensions back to physical vector
 * dimensions (identity when subquantizer reordering is disabled); entries
 * beyond the vector width are treated as zero padding.
 *
 * @param query_data      Query matrix base pointer.
 * @param query_row       Query row index.
 * @param query_stride0   Query row stride in elements.
 * @param query_stride1   Query column stride in elements.
 * @param q_dim           Query dimensionality.
 * @param candidates      Candidate point ids to build tables for.
 * @param list_data       Per-point IVF list id, length @p n_points.
 * @param n_points        Number of indexed points.
 * @param centroid_data   IVF centroid matrix base pointer.
 * @param n_lists         Number of IVF lists.
 * @param centroid_dim    Centroid dimensionality.
 * @param centroid_stride0 Centroid row stride in elements.
 * @param centroid_stride1 Centroid column stride in elements.
 * @param codebook_data   PQ codebook base pointer, shape (pq_m, ksub, dsub).
 * @param pq_m            Number of subquantizers.
 * @param ksub            Codes per subquantizer (codebook size).
 * @param dsub            Dimensions per subquantizer.
 * @param codebook_stride0 Subquantizer stride in elements.
 * @param codebook_stride1 Code stride in elements.
 * @param codebook_stride2 Dimension stride in elements.
 * @param dim_perm        Subquantizer-to-physical dimension map, length pq_m*dsub.
 * @param precomp_data    Index-side @em B term, shape (n_lists, pq_m, ksub).
 * @param precomp_stride0 List stride of @p precomp_data in elements.
 * @param precomp_stride1 Subquantizer stride of @p precomp_data in elements.
 * @param codes_rows      Row count of the PQ code matrix (bounds check).
 * @return Per-candidate slots and the unique-list ADC tables.
 * @throws std::runtime_error if a candidate id or list id is out of range.
 */
CandidateTables build_candidate_tables(
        const float* query_data,
        idx_t query_row,
        idx_t query_stride0,
        idx_t query_stride1,
        idx_t q_dim,
        const std::vector<std::int32_t>& candidates,
        const std::int32_t* list_data,
        idx_t n_points,
        const float* centroid_data,
        idx_t n_lists,
        idx_t centroid_dim,
        idx_t centroid_stride0,
        idx_t centroid_stride1,
        const float* codebook_data,
        idx_t pq_m,
        idx_t ksub,
        idx_t dsub,
        idx_t codebook_stride0,
        idx_t codebook_stride1,
        idx_t codebook_stride2,
        const std::int32_t* dim_perm,
        const float* precomp_data,
        idx_t precomp_stride0,
        idx_t precomp_stride1,
        idx_t codes_rows);

/**
 * @brief Accumulate ADC scores over subquantizers [@p j_begin, @p j_end) for
 *        each item.
 *
 * Each candidate's packed code row is decoded once per pass; scores accumulate
 * in subquantizer order, so a prefix pass followed by a completion pass is
 * bit-identical to one full pass.
 *
 * @param[in,out] items Candidates whose @c score is advanced in place.
 * @param tables      Per-query ADC tables from @ref build_candidate_tables.
 * @param code_data   Packed PQ code matrix base pointer.
 * @param code_stride0 Row stride of @p code_data in elements.
 * @param code_stride1 Column stride of @p code_data in elements.
 * @param pq_bits     Bit width of each PQ code (1-8).
 * @param pq_m        Number of subquantizers.
 * @param ksub        Codes per subquantizer.
 * @param j_begin     First subquantizer to score (inclusive).
 * @param j_end       Last subquantizer to score (exclusive).
 * @pre @p pq_m <= 256.
 * @throws std::runtime_error if a PQ code is out of range for the codebook.
 */
void accumulate_adc_scores(
        std::vector<ScoredCandidate>& items,
        const CandidateTables& tables,
        const std::uint8_t* code_data,
        idx_t code_stride0,
        idx_t code_stride1,
        int pq_bits,
        idx_t pq_m,
        idx_t ksub,
        idx_t j_begin,
        idx_t j_end);

/**
 * @brief Standalone per-row ADC scoring against a stack of precomputed tables.
 *
 * Row @c i is scored against table @c table_idx[i] by summing the first @p m
 * subquantizer entries. Backs the verification-only scoring entry point.
 *
 * @param table_stack  Precomputed table stack, shape (n_tables, m_tables, ksub).
 * @param n_tables     Number of tables.
 * @param table_stride0 Table stride of @p table_stack in elements.
 * @param table_stride1 Subquantizer stride of @p table_stack in elements.
 * @param table_idx    Per-row table selector, length @p n.
 * @param code_data    Packed PQ code matrix base pointer.
 * @param code_stride0 Row stride of @p code_data in elements.
 * @param code_stride1 Column stride of @p code_data in elements.
 * @param n            Number of rows to score.
 * @param m            Subquantizers to sum per row.
 * @param ksub         Codes per subquantizer.
 * @param pq_bits      Bit width of each PQ code (1-8).
 * @return Per-row ADC scores, length @p n.
 * @throws std::runtime_error on an out-of-range table id or PQ centroid id.
 */
std::vector<float> adc_score_rows(
        const float* table_stack,
        idx_t n_tables,
        idx_t table_stride0,
        idx_t table_stride1,
        const std::int64_t* table_idx,
        const std::uint8_t* code_data,
        idx_t code_stride0,
        idx_t code_stride1,
        idx_t n,
        idx_t m,
        idx_t ksub,
        int pq_bits);

}  // namespace lrivfpq
