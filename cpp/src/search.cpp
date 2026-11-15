#include "lrivfpq/search.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <limits>
#include <utility>
#include <vector>

#include "lrivfpq/adc.hpp"
#include "lrivfpq/candidates.hpp"
#include "lrivfpq/rerank.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lrivfpq {

Status search_lrivfpq_batch(const MadaptBatchInput& in, const MadaptBatchOutput& out, MadaptTimings& timings) {
    const idx_t batch_n = in.batch_n;
    const int k = in.k;
    const std::vector<LookupView>& lookup_views = *in.lookups;

    std::fill(out.retrieved, out.retrieved + batch_n * static_cast<idx_t>(k), static_cast<std::int32_t>(-1));
    std::fill(out.candidate_counts, out.candidate_counts + batch_n, static_cast<std::int32_t>(0));
    std::fill(out.pre_counts, out.pre_counts + batch_n, static_cast<std::int32_t>(0));
    std::fill(out.rerank_counts, out.rerank_counts + batch_n, static_cast<std::int32_t>(0));
    std::fill(out.keep_used, out.keep_used + batch_n, 1.0f);
    std::fill(out.ambiguity, out.ambiguity + batch_n, std::numeric_limits<float>::quiet_NaN());

    const int shortlist_floor = in.return_candidates_k > 0 ? in.return_candidates_k : std::max(k * 16, 256);
    const float keep_lo_f = static_cast<float>(std::min(in.keep_lo, in.keep_hi));
    const float keep_hi_f = static_cast<float>(std::max(in.keep_lo, in.keep_hi));

    double collect_s = 0.0;
    double prefilter_s = 0.0;
    double adc_s = 0.0;
    double rerank_s = 0.0;
    std::atomic<bool> failed{false};
    char error_message[256] = {0};

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : collect_s, prefilter_s, adc_s, rerank_s)
#endif
    for (idx_t qi = 0; qi < batch_n; ++qi) {
        if (failed.load(std::memory_order_relaxed)) {
            continue;
        }
        try {
            auto stage_start = std::chrono::steady_clock::now();
            std::vector<std::int32_t> candidates = collect_candidates_for_query(
                in.topm,
                qi,
                in.reps,
                in.m_cap,
                in.topm_stride0,
                in.topm_stride1,
                in.topm_stride2,
                lookup_views,
                std::max<int>(0, in.probe_counts[qi]),
                in.min_reps,
                in.buffer);
            collect_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_start).count();
            out.pre_counts[qi] = static_cast<std::int32_t>(candidates.size());
            if (candidates.empty()) {
                continue;
            }

            stage_start = std::chrono::steady_clock::now();
            CandidateTables tables = build_candidate_tables(
                in.queries, qi, in.query_stride0, in.query_stride1, in.q_dim,
                candidates,
                in.list_ids, in.n_points,
                in.centroids, in.n_lists, in.centroid_dim, in.centroid_stride0, in.centroid_stride1,
                in.codebooks, in.pq_m, in.ksub, in.dsub, in.codebook_stride0, in.codebook_stride1, in.codebook_stride2,
                in.dim_perm, in.precomp, in.precomp_stride0, in.precomp_stride1,
                in.codes_rows);
            std::vector<ScoredCandidate> items(candidates.size());
            for (std::size_t i = 0; i < candidates.size(); ++i) {
                items[i] = ScoredCandidate{0.0f, candidates[i], tables.slots[i]};
            }
            adc_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_start).count();

            // Unified scoring flow: when the prefilter is on, score the prefix
            // for everyone, decide the per-query keep, prune, then complete the
            // surviving scores from the prefix partial sums.
            idx_t scored_from = 0;
            if (in.prefilter_enabled) {
                stage_start = std::chrono::steady_clock::now();
                const idx_t prefix_m = std::max<idx_t>(1, std::min<idx_t>(in.prefix_subq, in.pq_m));
                accumulate_adc_scores(
                    items, tables, in.codes, in.code_stride0, in.code_stride1, in.pq_bits, in.pq_m, in.ksub, 0, prefix_m);
                scored_from = prefix_m;

                float keep_fraction;
                if (in.keep_mode == KeepMode::kDifficulty) {
                    std::vector<float> scratch;
                    const float amb = prefix_ambiguity_from_scores(items, scratch);
                    out.ambiguity[qi] = amb;
                    const float difficulty = blend_difficulty(in.keep_ctrl[qi], amb);
                    keep_fraction = keep_lo_f + (keep_hi_f - keep_lo_f) * difficulty;
                } else {
                    keep_fraction = std::min(1.0f, std::max(0.0f, in.keep_ctrl[qi]));
                }
                out.keep_used[qi] = keep_fraction;
                const int keep_n = std::max(
                    in.prefilter_min_candidates,
                    std::max(k, static_cast<int>(std::lround(static_cast<float>(items.size()) * keep_fraction))));
                if (keep_n < static_cast<int>(items.size())) {
                    select_smallest_items(items, keep_n);
                }
                prefilter_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_start).count();
            }
            out.candidate_counts[qi] = static_cast<std::int32_t>(items.size());

            stage_start = std::chrono::steady_clock::now();
            accumulate_adc_scores(
                items, tables, in.codes, in.code_stride0, in.code_stride1, in.pq_bits, in.pq_m, in.ksub, scored_from, in.pq_m);
            if (!in.exact_rerank) {
                std::vector<std::int32_t> top_ids = select_top_adc_ids(std::move(items), k);
                adc_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_start).count();
                for (std::size_t j = 0; j < top_ids.size(); ++j) {
                    out.retrieved[qi * static_cast<idx_t>(k) + static_cast<idx_t>(j)] = top_ids[j];
                }
                continue;
            }
            const int shortlist = std::min<int>(static_cast<int>(items.size()), std::max(k, shortlist_floor));
            select_smallest_items(items, shortlist);
            std::vector<std::int32_t> rerank_ids;
            rerank_ids.reserve(items.size());
            for (const ScoredCandidate& item : items) {
                rerank_ids.push_back(item.id);
            }
            adc_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_start).count();
            out.rerank_counts[qi] = static_cast<std::int32_t>(rerank_ids.size());

            stage_start = std::chrono::steady_clock::now();
            std::vector<std::int32_t> top_ids = select_top_exact(
                rerank_ids,
                in.queries,
                qi,
                in.query_stride0,
                in.query_stride1,
                in.train,
                in.train_rows,
                in.q_dim,
                in.train_stride0,
                in.train_stride1,
                in.train_sq_norms,
                in.metric,
                k);
            rerank_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_start).count();
            for (std::size_t j = 0; j < top_ids.size(); ++j) {
                out.retrieved[qi * static_cast<idx_t>(k) + static_cast<idx_t>(j)] = top_ids[j];
            }
        } catch (const std::exception& exc) {
            if (!failed.exchange(true)) {
                std::snprintf(error_message, sizeof(error_message), "%s", exc.what());
            }
        }
    }

    if (failed.load()) {
        return Status::error(error_message[0] ? error_message : "native batch search failed");
    }
    timings.collect_s = collect_s;
    timings.prefilter_s = prefilter_s;
    timings.adc_s = adc_s;
    timings.rerank_s = rerank_s;
    return Status::success();
}

Status search_exact_batch(const ExactBatchInput& in, const ExactBatchOutput& out, ExactTimings& timings) {
    const idx_t batch_n = in.batch_n;
    const int k = in.k;
    const std::vector<LookupView>& lookup_views = *in.lookups;

    std::fill(out.retrieved, out.retrieved + batch_n * static_cast<idx_t>(k), static_cast<std::int32_t>(-1));
    std::fill(out.candidate_counts, out.candidate_counts + batch_n, static_cast<std::int32_t>(0));

    double collect_s = 0.0;
    double rerank_s = 0.0;
    std::atomic<bool> failed{false};
    char error_message[256] = {0};

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : collect_s, rerank_s)
#endif
    for (idx_t qi = 0; qi < batch_n; ++qi) {
        if (failed.load(std::memory_order_relaxed)) {
            continue;
        }
        try {
            auto stage_start = std::chrono::steady_clock::now();
            std::vector<std::int32_t> candidates = collect_candidates_for_query(
                in.topm,
                qi,
                in.reps,
                in.m_cap,
                in.topm_stride0,
                in.topm_stride1,
                in.topm_stride2,
                lookup_views,
                std::max<int>(0, in.probe_counts[qi]),
                in.min_reps,
                in.buffer);
            collect_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_start).count();
            out.candidate_counts[qi] = static_cast<std::int32_t>(candidates.size());
            if (candidates.empty()) {
                continue;
            }
            stage_start = std::chrono::steady_clock::now();
            std::vector<std::int32_t> top_ids = select_top_exact(
                candidates,
                in.queries,
                qi,
                in.query_stride0,
                in.query_stride1,
                in.train,
                in.train_rows,
                in.q_dim,
                in.train_stride0,
                in.train_stride1,
                in.train_sq_norms,
                in.metric,
                k);
            rerank_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_start).count();
            for (std::size_t j = 0; j < top_ids.size(); ++j) {
                out.retrieved[qi * static_cast<idx_t>(k) + static_cast<idx_t>(j)] = top_ids[j];
            }
        } catch (const std::exception& exc) {
            if (!failed.exchange(true)) {
                std::snprintf(error_message, sizeof(error_message), "%s", exc.what());
            }
        }
    }

    if (failed.load()) {
        return Status::error(error_message[0] ? error_message : "native exact batch search failed");
    }
    timings.collect_s = collect_s;
    timings.rerank_s = rerank_s;
    return Status::success();
}

}  // namespace lrivfpq
