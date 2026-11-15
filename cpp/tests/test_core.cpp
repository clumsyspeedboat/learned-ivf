// Dependency-free unit tests for the LRIVF+PQ serving core. These exercise the
// Python-free primitives directly (no NumPy, no interpreter), which is the whole
// point of extracting the core into cpp/. Run via `ctest`.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "lrivfpq/adc.hpp"
#include "lrivfpq/candidates.hpp"
#include "lrivfpq/format.hpp"
#include "lrivfpq/rerank.hpp"
#include "lrivfpq/search.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);        \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

void test_dedup_frequency_and_truncation() {
    // ids: 3 appears x3, 1 x2, 2 x1. min_reps=2 drops 2; order by freq desc,
    // id asc; buffer caps the survivors.
    std::vector<std::int32_t> gathered = {3, 1, 2, 3, 1, 3};
    auto out = lrivfpq::dedup_candidates(gathered, 2, 10);
    CHECK(out.size() == 2);
    CHECK(out[0] == 3);  // freq 3
    CHECK(out[1] == 1);  // freq 2

    std::vector<std::int32_t> g2 = {5, 5, 4, 4, 6, 6, 7};
    auto capped = lrivfpq::dedup_candidates(g2, 1, 2);  // keep top-2 by (freq desc, id asc)
    CHECK(capped.size() == 2);
    CHECK(capped[0] == 4);
    CHECK(capped[1] == 5);

    std::vector<std::int32_t> g3 = {1, 2, 3};
    CHECK(lrivfpq::dedup_candidates(g3, 1, 0).empty());  // buffer<=0 -> empty
}

void test_packed_codes_roundtrip() {
    using namespace lrivfpq::format;
    CHECK(packed_width(24, 8) == 24);
    CHECK(packed_width(24, 6) == 18);
    CHECK(bits_valid(6) && bits_valid(8) && !bits_valid(0) && !bits_valid(9));

    // Pack 6-bit codes LSB-first, then confirm decode_row and read_code agree.
    const int bits = 6;
    const std::int64_t m = 5;
    std::vector<std::uint8_t> logical = {1, 63, 32, 0, 17};
    std::vector<std::uint8_t> packed(packed_width(m, bits), 0);
    int nbits = 0;
    std::uint32_t buf = 0;
    std::int64_t byte_idx = 0;
    for (std::int64_t j = 0; j < m; ++j) {
        buf |= static_cast<std::uint32_t>(logical[j]) << nbits;
        nbits += bits;
        while (nbits >= 8) {
            packed[byte_idx++] = static_cast<std::uint8_t>(buf & 0xFF);
            buf >>= 8;
            nbits -= 8;
        }
    }
    if (nbits > 0) {
        packed[byte_idx] = static_cast<std::uint8_t>(buf & 0xFF);
    }
    std::uint8_t decoded[8] = {0};
    decode_row(packed.data(), 0, packed.size(), 1, bits, m, decoded);
    for (std::int64_t j = 0; j < m; ++j) {
        CHECK(decoded[j] == logical[j]);
        CHECK(read_code(packed.data(), 0, j, bits, packed.size(), 1) == logical[j]);
    }
}

void test_select_top_exact_inner() {
    // 3 vectors in 2D; query (1,0). Inner products: id0=1, id1=2, id2=-1.
    std::vector<float> train = {1.0f, 0.0f, 2.0f, 0.0f, -1.0f, 0.0f};
    std::vector<float> query = {1.0f, 0.0f};
    std::vector<std::int32_t> ids = {0, 1, 2};
    auto top = lrivfpq::select_top_exact(
        ids, query.data(), 0, 2, 1, train.data(), 3, 2, 2, 1, nullptr, lrivfpq::Metric::kInner, 2);
    CHECK(top.size() == 2);
    CHECK(top[0] == 1);  // highest dot
    CHECK(top[1] == 0);
}

void test_blend_difficulty_bounds() {
    CHECK(lrivfpq::blend_difficulty(0.0f, 0.0f) >= 0.0f);
    CHECK(lrivfpq::blend_difficulty(1.0f, 1.0f) <= 1.0f);
    // never below the router signal alone
    CHECK(lrivfpq::blend_difficulty(0.8f, 0.0f) >= 0.8f);
}

void test_select_top_adc_is_sorted_and_deterministic() {
    std::vector<lrivfpq::ScoredCandidate> items = {
        {2.0f, 4, 0},
        {1.0f, 3, 0},
        {1.0f, 2, 0},
        {0.5f, 9, 0},
    };
    auto top = lrivfpq::select_top_adc_ids(items, 3);
    CHECK(top.size() == 3);
    CHECK(top[0] == 9);
    CHECK(top[1] == 2);
    CHECK(top[2] == 3);
}

void test_exact_batch_end_to_end() {
    // Two buckets, one repetition. Query 0 probes bucket 0 -> ids {0,1};
    // query 1 probes bucket 1 -> ids {2,3}. Rank by inner product.
    std::vector<float> queries = {1.0f, 0.0f, 0.0f, 1.0f};  // (2,2)
    std::vector<std::int32_t> topm = {0, 1};                // (2,1,1): q0->bucket0, q1->bucket1
    std::vector<std::int32_t> probe = {1, 1};
    std::vector<float> train = {2.0f, 0.0f, 1.0f, 0.0f, 0.0f, 2.0f, 0.0f, 1.0f};  // (4,2)
    std::vector<std::int64_t> offsets = {0, 2, 4};
    std::vector<std::int32_t> ids = {0, 1, 2, 3};
    lrivfpq::LookupView view;
    view.offsets = offsets.data();
    view.ids = ids.data();
    view.n_buckets = 2;
    view.ids_len = 4;
    std::vector<lrivfpq::LookupView> views = {view};

    lrivfpq::ExactBatchInput in;
    in.queries = queries.data();
    in.batch_n = 2; in.q_dim = 2; in.query_stride0 = 2; in.query_stride1 = 1;
    in.topm = topm.data(); in.reps = 1; in.m_cap = 1;
    in.topm_stride0 = 1; in.topm_stride1 = 1; in.topm_stride2 = 1;
    in.probe_counts = probe.data();
    in.lookups = &views;
    in.train = train.data(); in.train_rows = 4; in.train_stride0 = 2; in.train_stride1 = 1;
    in.metric = lrivfpq::Metric::kInner; in.k = 2; in.min_reps = 1; in.buffer = 64;

    std::vector<std::int32_t> retrieved(4, -99);
    std::vector<std::int32_t> counts(2, -1);
    lrivfpq::ExactBatchOutput out;
    out.retrieved = retrieved.data();
    out.candidate_counts = counts.data();
    lrivfpq::ExactTimings timings;
    auto status = lrivfpq::search_exact_batch(in, out, timings);
    CHECK(status.ok);
    CHECK(counts[0] == 2 && counts[1] == 2);
    CHECK(retrieved[0] == 0);  // id0 (dot 2) beats id1 (dot 1)
    CHECK(retrieved[1] == 1);
    CHECK(retrieved[2] == 2);  // id2 (dot 2) beats id3 (dot 1)
    CHECK(retrieved[3] == 3);
}

}  // namespace

int main() {
    test_dedup_frequency_and_truncation();
    test_packed_codes_roundtrip();
    test_select_top_exact_inner();
    test_blend_difficulty_bounds();
    test_select_top_adc_is_sorted_and_deterministic();
    test_exact_batch_end_to_end();
    if (g_failures == 0) {
        std::printf("all core tests passed\n");
        return 0;
    }
    std::printf("%d core test check(s) failed\n", g_failures);
    return 1;
}
