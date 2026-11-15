#include "lrivfpq/adc.hpp"

#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "lrivfpq/format.hpp"

namespace lrivfpq {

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
        idx_t codes_rows) {
    CandidateTables out;
    out.slots.reserve(candidates.size());
    std::vector<std::int32_t> unique_lists;
    unique_lists.reserve(16);
    std::unordered_map<std::int32_t, std::int32_t> list_to_slot;
    list_to_slot.reserve(32);
    for (const std::int32_t point_id : candidates) {
        if (point_id < 0 || point_id >= n_points || point_id >= codes_rows) {
            throw std::runtime_error("candidate id is out of range for list ids or PQ codes");
        }
        const std::int32_t list_id = list_data[point_id];
        if (list_id < 0 || list_id >= n_lists) {
            throw std::runtime_error("candidate list id is out of range for centroids");
        }
        auto it = list_to_slot.find(list_id);
        std::int32_t slot = 0;
        if (it == list_to_slot.end()) {
            slot = static_cast<std::int32_t>(unique_lists.size());
            list_to_slot.emplace(list_id, slot);
            unique_lists.push_back(list_id);
        } else {
            slot = it->second;
        }
        out.slots.push_back(slot);
    }

    // Q term: -2 * q_j · y_{j,c}, once per query.
    std::vector<float> q_dot(static_cast<std::size_t>(pq_m) * static_cast<std::size_t>(ksub), 0.0f);
    for (idx_t j = 0; j < pq_m; ++j) {
        for (idx_t code = 0; code < ksub; ++code) {
            float dot = 0.0f;
            for (idx_t r = 0; r < dsub; ++r) {
                const idx_t pd = dim_perm[j * dsub + r];
                if (pd < q_dim) {
                    dot += query_data[query_row * query_stride0 + pd * query_stride1]
                        * codebook_data[j * codebook_stride0 + code * codebook_stride1 + r * codebook_stride2];
                }
            }
            q_dot[static_cast<std::size_t>(j) * static_cast<std::size_t>(ksub) + static_cast<std::size_t>(code)] = -2.0f * dot;
        }
    }

    const std::size_t n_unique = unique_lists.size();
    out.tables.resize(n_unique * static_cast<std::size_t>(pq_m) * static_cast<std::size_t>(ksub));
    for (std::size_t slot = 0; slot < n_unique; ++slot) {
        const std::int32_t list_id = unique_lists[slot];
        for (idx_t j = 0; j < pq_m; ++j) {
            // A term: ||(q - C_l)_j||^2 for this list and subquantizer.
            float a = 0.0f;
            for (idx_t r = 0; r < dsub; ++r) {
                const idx_t pd = dim_perm[j * dsub + r];
                const float qv = pd < q_dim ? query_data[query_row * query_stride0 + pd * query_stride1] : 0.0f;
                const float cv = pd < centroid_dim ? centroid_data[list_id * centroid_stride0 + pd * centroid_stride1] : 0.0f;
                const float diff = qv - cv;
                a += diff * diff;
            }
            float* row = out.tables.data()
                + (slot * static_cast<std::size_t>(pq_m) + static_cast<std::size_t>(j)) * static_cast<std::size_t>(ksub);
            const float* b_row = precomp_data + list_id * precomp_stride0 + j * precomp_stride1;
            const float* q_row = q_dot.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(ksub);
            for (idx_t code = 0; code < ksub; ++code) {
                row[code] = a + b_row[code] + q_row[code];
            }
        }
    }
    return out;
}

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
        idx_t j_end) {
    std::uint8_t decoded[256];
    const float* table_data = tables.tables.data();
    for (ScoredCandidate& item : items) {
        format::decode_row(code_data, item.id, code_stride0, code_stride1, pq_bits, pq_m, decoded);
        const float* base = table_data + static_cast<std::size_t>(item.slot) * static_cast<std::size_t>(pq_m) * static_cast<std::size_t>(ksub);
        float dist = item.score;
        for (idx_t j = j_begin; j < j_end; ++j) {
            const std::uint8_t code = decoded[j];
            if (code >= ksub) {
                throw std::runtime_error("PQ code is out of range for codebook");
            }
            dist += base[j * ksub + code];
        }
        item.score = dist;
    }
}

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
        int pq_bits) {
    std::vector<float> out(static_cast<std::size_t>(n));
    for (idx_t i = 0; i < n; ++i) {
        const idx_t table = table_idx[i];
        if (table < 0 || table >= n_tables) {
            throw std::runtime_error("table_idx contains an out-of-range table id");
        }
        float score = 0.0f;
        for (idx_t j = 0; j < m; ++j) {
            const std::uint8_t code = format::read_code(code_data, i, j, pq_bits, code_stride0, code_stride1);
            if (code >= ksub) {
                throw std::runtime_error("codes contain an out-of-range PQ centroid id");
            }
            score += table_stack[table * table_stride0 + j * table_stride1 + code];
        }
        out[static_cast<std::size_t>(i)] = score;
    }
    return out;
}

}  // namespace lrivfpq
