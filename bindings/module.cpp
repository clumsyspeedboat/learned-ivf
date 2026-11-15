/**
 * @file module.cpp
 * @brief pybind11 binding for the LRIVF+PQ native serving core.
 *
 * This is the only translation unit that includes Python/NumPy headers. Its
 * job is marshalling: it coerces NumPy arrays into the core's pointer+stride
 * views, releases the GIL around the batched search, and turns a failed core
 * @ref lrivfpq::Status into a Python exception. All numerical work lives in
 * the Python-free core under @c cpp/.
 *
 * The exported function names, argument order, dtypes, output shapes, and error
 * types intentionally match the historical hand-written CPython extension
 * (@c methods._cpp_ops) so that @c methods/router_family.py needs no change
 * beyond the module name. That parity is why the shape/dtype validation here is
 * deliberately explicit rather than delegated to the core.
 */
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "lrivfpq/adc.hpp"
#include "lrivfpq/candidates.hpp"
#include "lrivfpq/format.hpp"
#include "lrivfpq/rerank.hpp"
#include "lrivfpq/search.hpp"

namespace py = pybind11;
using lrivfpq::idx_t;
using lrivfpq::LookupView;

namespace {

/**
 * @brief A C-contiguous, dtype-coerced NumPy array of element type @p T.
 *
 * Equivalent to the old @c PyArray_FROM_OTF with @c NPY_ARRAY_IN_ARRAY plus a
 * target typenum: @c forcecast casts to @p T and @c c_style guarantees a
 * row-major contiguous layout.
 */
template <typename T>
using CArray = py::array_t<T, py::array::c_style | py::array::forcecast>;

/**
 * @brief Stride of @p arr along @p dim expressed in elements (not bytes).
 * @tparam T Element type.
 * @param arr Coerced array.
 * @param dim Dimension index.
 * @return The element stride, as the core's pointer+stride views expect.
 */
template <typename T>
idx_t elem_stride(const CArray<T>& arr, int dim) {
    return static_cast<idx_t>(arr.strides(dim)) / static_cast<idx_t>(arr.itemsize());
}

/// @brief Map the Python @c metric_kind flag (1 = L2) to the core enum.
lrivfpq::Metric to_metric(int metric_kind) {
    return metric_kind == 1 ? lrivfpq::Metric::kL2 : lrivfpq::Metric::kInner;
}

/**
 * @brief Coerce the Python lookups list into non-owning core views.
 *
 * Each list entry must be an @c (offsets int64, ids int32) tuple. The coerced
 * arrays are stored in @p owned_offsets / @p owned_ids so they outlive the
 * views (which only hold pointers into them) for the duration of the call.
 *
 * @param lookups            The Python list of @c (offsets, ids) tuples.
 * @param[out] owned_offsets Keeps the coerced offset arrays alive.
 * @param[out] owned_ids     Keeps the coerced id arrays alive.
 * @param[out] views         The resulting @ref lrivfpq::LookupView list.
 * @throws pybind11::type_error  if an entry is not a 2-tuple.
 * @throws pybind11::value_error if offsets or ids are not rank-1.
 */
void parse_lookups(
        const py::list& lookups,
        std::vector<CArray<std::int64_t>>& owned_offsets,
        std::vector<CArray<std::int32_t>>& owned_ids,
        std::vector<LookupView>& views) {
    const std::size_t reps = lookups.size();
    owned_offsets.reserve(reps);
    owned_ids.reserve(reps);
    views.reserve(reps);
    for (std::size_t rep = 0; rep < reps; ++rep) {
        py::object item = lookups[rep];
        if (!py::isinstance<py::tuple>(item) || py::len(item) != 2) {
            throw py::type_error("each lookup must be an (offsets, ids) tuple");
        }
        py::tuple pair = item.cast<py::tuple>();
        owned_offsets.emplace_back(pair[0].cast<CArray<std::int64_t>>());
        owned_ids.emplace_back(pair[1].cast<CArray<std::int32_t>>());
        CArray<std::int64_t>& offsets = owned_offsets.back();
        CArray<std::int32_t>& ids = owned_ids.back();
        if (offsets.ndim() != 1 || ids.ndim() != 1) {
            throw py::value_error("lookup offsets and ids must be rank-1 arrays");
        }
        LookupView view;
        view.offsets = offsets.data();
        view.ids = ids.data();
        view.n_buckets = static_cast<idx_t>(offsets.shape(0)) - 1;
        view.ids_len = static_cast<idx_t>(ids.shape(0));
        views.push_back(view);
    }
}

/**
 * @brief Binding for @c collect_candidates_cpp: deduplicate IVF candidates from
 *        CSR lookups.
 *
 * @param topm_obj    Rank-2 int32 array (reps, m) of probed bucket ids.
 * @param lookups_obj Python list of @c (offsets int64, ids int32) tuples.
 * @param min_reps    Minimum occurrence count for an id to be kept.
 * @param buffer      Maximum number of survivors; <= 0 returns an empty array.
 * @return int32 NumPy array of deduplicated candidate ids.
 * @throws pybind11::value_error on a bad rank or inconsistent lookup offsets.
 * @throws pybind11::type_error  if @p lookups_obj is not a list of 2-tuples.
 */
py::object collect_candidates_cpp(py::object topm_obj, py::object lookups_obj, int min_reps, int buffer) {
    CArray<std::int32_t> topm = topm_obj.cast<CArray<std::int32_t>>();
    if (topm.ndim() != 2) {
        throw py::value_error("topm must be a rank-2 int32 array");
    }
    if (!py::isinstance<py::list>(lookups_obj)) {
        throw py::type_error("lookups must be a list of (offsets, ids) tuples");
    }
    py::list lookups = lookups_obj.cast<py::list>();

    const idx_t reps = static_cast<idx_t>(topm.shape(0));
    const idx_t m = static_cast<idx_t>(topm.shape(1));
    if (static_cast<idx_t>(lookups.size()) < reps) {
        throw py::value_error("lookups length must cover every topm repetition");
    }
    if (buffer <= 0 || reps == 0 || m == 0) {
        return py::array_t<std::int32_t>(0);
    }

    std::vector<CArray<std::int64_t>> owned_offsets;
    std::vector<CArray<std::int32_t>> owned_ids;
    std::vector<LookupView> views;
    parse_lookups(lookups, owned_offsets, owned_ids, views);

    std::vector<std::int32_t> selected;
    try {
        selected = lrivfpq::collect_candidates_all(
            topm.data(), reps, m, elem_stride(topm, 0), elem_stride(topm, 1), views, min_reps, buffer);
    } catch (const std::exception& exc) {
        throw py::value_error(exc.what());
    }

    py::array_t<std::int32_t> out(static_cast<py::ssize_t>(selected.size()));
    if (!selected.empty()) {
        std::copy(selected.begin(), selected.end(), out.mutable_data());
    }
    return std::move(out);
}

/**
 * @brief Binding for @c adc_score_cpp: score packed PQ codes against a stack of
 *        precomputed ADC tables (verification-only path).
 *
 * @param table_stack_obj float32 array (n_tables, m_tables, ksub).
 * @param table_idx_obj   int array (n) selecting a table per code row.
 * @param codes_obj       uint8 packed PQ code matrix (n, code_width).
 * @param n_subq          Subquantizers to sum; <= 0 uses the full width.
 * @param pq_bits         Bit width of each PQ code (1-8).
 * @return float32 NumPy array of per-row ADC scores, length n.
 * @throws pybind11::value_error on bad ranks, mismatched shapes, an invalid
 *         @p pq_bits, a too-narrow code matrix, or an out-of-range id.
 */
py::object adc_score_cpp(
        py::object table_stack_obj,
        py::object table_idx_obj,
        py::object codes_obj,
        int n_subq,
        int pq_bits) {
    CArray<float> table_stack = table_stack_obj.cast<CArray<float>>();
    CArray<std::int64_t> table_idx = table_idx_obj.cast<CArray<std::int64_t>>();
    CArray<std::uint8_t> codes = codes_obj.cast<CArray<std::uint8_t>>();
    if (table_stack.ndim() != 3 || table_idx.ndim() != 1 || codes.ndim() != 2) {
        throw py::value_error("expected table_stack rank 3, table_idx rank 1, codes rank 2");
    }

    const idx_t n = static_cast<idx_t>(codes.shape(0));
    const idx_t m_codes = static_cast<idx_t>(codes.shape(1));
    const idx_t n_tables = static_cast<idx_t>(table_stack.shape(0));
    const idx_t m_tables = static_cast<idx_t>(table_stack.shape(1));
    const idx_t ksub = static_cast<idx_t>(table_stack.shape(2));
    if (static_cast<idx_t>(table_idx.shape(0)) != n) {
        throw py::value_error("table_idx and codes must have matching first dimension");
    }
    if (n == 0) {
        return py::array_t<float>(0);
    }

    idx_t m = pq_bits == 8 ? std::min(m_codes, m_tables) : m_tables;
    if (n_subq > 0 && n_subq < m) {
        m = n_subq;
    }
    if (!lrivfpq::format::bits_valid(pq_bits)) {
        throw py::value_error("pq_bits must be in [1, 8]");
    }
    if (!lrivfpq::format::width_ok(m_codes, m, pq_bits)) {
        throw py::value_error("PQ code matrix is too narrow for pq_bits and pq_m");
    }

    std::vector<float> scores;
    try {
        scores = lrivfpq::adc_score_rows(
            table_stack.data(), n_tables, elem_stride(table_stack, 0), elem_stride(table_stack, 1),
            table_idx.data(), codes.data(), elem_stride(codes, 0), elem_stride(codes, 1),
            n, m, ksub, pq_bits);
    } catch (const std::exception& exc) {
        throw py::value_error(exc.what());
    }

    py::array_t<float> out(static_cast<py::ssize_t>(n));
    std::copy(scores.begin(), scores.end(), out.mutable_data());
    return std::move(out);
}

/**
 * @brief Binding for @c search_lrivfpq_batch_cpp: the full LRIVF+PQ
 *        serving pipeline over a query batch.
 *
 * Coerces every input array, replicates the historical shape/dtype validation
 * (see the @ref module.cpp file note), packs the @ref lrivfpq::MadaptBatchInput
 * struct, allocates the six output arrays, then runs
 * @ref lrivfpq::search_lrivfpq_batch with the GIL released.
 *
 * The 25 positional arguments mirror the old extension exactly; see
 * @ref lrivfpq::MadaptBatchInput for the per-field meaning of @p metric_kind
 * through @p keep_hi.
 *
 * @return A 7-tuple @c (retrieved, candidate_counts, pre_counts, rerank_counts,
 *         keep_used, ambiguity, timing_dict) matching the legacy return.
 * @throws pybind11::value_error / pybind11::type_error on malformed inputs.
 * @throws std::runtime_error (Python @c RuntimeError) if the core search fails.
 */
py::object search_lrivfpq_batch_cpp(
        py::object queries_obj,
        py::object topm_obj,
        py::object probe_counts_obj,
        py::object keep_ctrl_obj,
        py::object lookups_obj,
        py::object train_obj,
        py::object train_sq_norms_obj,
        py::object ivf_list_ids_obj,
        py::object ivf_centroids_obj,
        py::object pq_codebooks_obj,
        py::object pq_codes_obj,
        py::object dim_perm_obj,
        py::object adc_precomp_obj,
        int metric_kind,
        int k,
        int min_reps,
        int buffer,
        int prefilter_enabled,
        int prefix_subq,
        int prefilter_min_candidates,
        int return_candidates_k,
        int pq_bits,
        int keep_mode,
        double keep_lo,
        double keep_hi,
        bool exact_rerank) {
    CArray<float> queries = queries_obj.cast<CArray<float>>();
    CArray<std::int32_t> topm = topm_obj.cast<CArray<std::int32_t>>();
    CArray<std::int32_t> probe_counts = probe_counts_obj.cast<CArray<std::int32_t>>();
    CArray<float> keep_ctrl = keep_ctrl_obj.cast<CArray<float>>();
    CArray<float> train = train_obj.cast<CArray<float>>();
    CArray<std::int32_t> ivf_list_ids = ivf_list_ids_obj.cast<CArray<std::int32_t>>();
    CArray<float> ivf_centroids = ivf_centroids_obj.cast<CArray<float>>();
    CArray<float> pq_codebooks = pq_codebooks_obj.cast<CArray<float>>();
    CArray<std::uint8_t> pq_codes = pq_codes_obj.cast<CArray<std::uint8_t>>();
    CArray<std::int32_t> dim_perm = dim_perm_obj.cast<CArray<std::int32_t>>();
    CArray<float> adc_precomp = adc_precomp_obj.cast<CArray<float>>();

    const bool l2 = metric_kind == 1;
    CArray<float> train_sq_norms;
    if (l2) {
        train_sq_norms = train_sq_norms_obj.cast<CArray<float>>();
    }

    if (queries.ndim() != 2 || topm.ndim() != 3 || probe_counts.ndim() != 1 || keep_ctrl.ndim() != 1 ||
        train.ndim() != 2 || ivf_list_ids.ndim() != 1 || ivf_centroids.ndim() != 2 || pq_codebooks.ndim() != 3 ||
        pq_codes.ndim() != 2 || dim_perm.ndim() != 1 || adc_precomp.ndim() != 3) {
        throw py::value_error("invalid native batch search array ranks");
    }

    const idx_t batch_n = static_cast<idx_t>(queries.shape(0));
    const idx_t q_dim = static_cast<idx_t>(queries.shape(1));
    const idx_t reps = static_cast<idx_t>(topm.shape(1));
    const idx_t m_cap = static_cast<idx_t>(topm.shape(2));
    if (static_cast<idx_t>(topm.shape(0)) != batch_n || static_cast<idx_t>(probe_counts.shape(0)) != batch_n ||
        static_cast<idx_t>(keep_ctrl.shape(0)) != batch_n) {
        throw py::value_error("queries, topm, probe_counts, and keep_ctrl must share batch length");
    }
    if (static_cast<idx_t>(train.shape(1)) != q_dim) {
        throw py::value_error("train and query dimensionality must match");
    }
    if (l2 && (train_sq_norms.ndim() != 1 || train_sq_norms.shape(0) != train.shape(0))) {
        throw py::value_error("train_sq_norms must match train rows for L2 search");
    }

    const idx_t pq_m = static_cast<idx_t>(pq_codebooks.shape(0));
    const idx_t ksub = static_cast<idx_t>(pq_codebooks.shape(1));
    const idx_t dsub = static_cast<idx_t>(pq_codebooks.shape(2));
    if (!lrivfpq::format::bits_valid(pq_bits)) {
        throw py::value_error("pq_bits must be in [1, 8]");
    }
    if (!lrivfpq::format::width_ok(static_cast<idx_t>(pq_codes.shape(1)), pq_m, pq_bits)) {
        throw py::value_error("PQ code matrix is too narrow for pq_bits and pq_m");
    }
    if (pq_codes.shape(0) != ivf_list_ids.shape(0)) {
        throw py::value_error("pq_codes and ivf_list_ids must share row count");
    }
    if (static_cast<idx_t>(dim_perm.shape(0)) != pq_m * dsub) {
        throw py::value_error("dim_perm must have pq_m * dsub entries");
    }
    if (adc_precomp.shape(0) != ivf_centroids.shape(0) || static_cast<idx_t>(adc_precomp.shape(1)) != pq_m ||
        static_cast<idx_t>(adc_precomp.shape(2)) != ksub) {
        throw py::value_error("adc_precomp must have shape (n_lists, pq_m, ksub)");
    }
    if (pq_m > 256) {
        throw py::value_error("pq_m above 256 is not supported by the native batch path");
    }

    if (!py::isinstance<py::list>(lookups_obj)) {
        throw py::type_error("lookups must be a list of (offsets, ids) tuples");
    }
    std::vector<CArray<std::int64_t>> owned_offsets;
    std::vector<CArray<std::int32_t>> owned_ids;
    std::vector<LookupView> views;
    parse_lookups(lookups_obj.cast<py::list>(), owned_offsets, owned_ids, views);
    if (static_cast<idx_t>(views.size()) < reps) {
        throw py::value_error("lookups length must cover every repetition");
    }

    py::array_t<std::int32_t> retrieved({batch_n, static_cast<idx_t>(k)});
    py::array_t<std::int32_t> candidate_counts(batch_n);
    py::array_t<std::int32_t> pre_counts(batch_n);
    py::array_t<std::int32_t> rerank_counts(batch_n);
    py::array_t<float> keep_used(batch_n);
    py::array_t<float> ambiguity(batch_n);

    lrivfpq::MadaptBatchInput in;
    in.queries = queries.data();
    in.batch_n = batch_n;
    in.q_dim = q_dim;
    in.query_stride0 = elem_stride(queries, 0);
    in.query_stride1 = elem_stride(queries, 1);
    in.topm = topm.data();
    in.reps = reps;
    in.m_cap = m_cap;
    in.topm_stride0 = elem_stride(topm, 0);
    in.topm_stride1 = elem_stride(topm, 1);
    in.topm_stride2 = elem_stride(topm, 2);
    in.probe_counts = probe_counts.data();
    in.keep_ctrl = keep_ctrl.data();
    in.lookups = &views;
    in.train = train.data();
    in.train_rows = static_cast<idx_t>(train.shape(0));
    in.train_stride0 = elem_stride(train, 0);
    in.train_stride1 = elem_stride(train, 1);
    in.train_sq_norms = l2 ? train_sq_norms.data() : nullptr;
    in.list_ids = ivf_list_ids.data();
    in.n_points = static_cast<idx_t>(ivf_list_ids.shape(0));
    in.centroids = ivf_centroids.data();
    in.n_lists = static_cast<idx_t>(ivf_centroids.shape(0));
    in.centroid_dim = static_cast<idx_t>(ivf_centroids.shape(1));
    in.centroid_stride0 = elem_stride(ivf_centroids, 0);
    in.centroid_stride1 = elem_stride(ivf_centroids, 1);
    in.codebooks = pq_codebooks.data();
    in.pq_m = pq_m;
    in.ksub = ksub;
    in.dsub = dsub;
    in.codebook_stride0 = elem_stride(pq_codebooks, 0);
    in.codebook_stride1 = elem_stride(pq_codebooks, 1);
    in.codebook_stride2 = elem_stride(pq_codebooks, 2);
    in.codes = pq_codes.data();
    in.codes_rows = static_cast<idx_t>(pq_codes.shape(0));
    in.code_stride0 = elem_stride(pq_codes, 0);
    in.code_stride1 = elem_stride(pq_codes, 1);
    in.dim_perm = dim_perm.data();
    in.precomp = adc_precomp.data();
    in.precomp_stride0 = elem_stride(adc_precomp, 0);
    in.precomp_stride1 = elem_stride(adc_precomp, 1);
    in.metric = to_metric(metric_kind);
    in.k = k;
    in.min_reps = min_reps;
    in.buffer = buffer;
    in.prefilter_enabled = prefilter_enabled != 0;
    in.prefix_subq = prefix_subq;
    in.prefilter_min_candidates = prefilter_min_candidates;
    in.return_candidates_k = return_candidates_k;
    in.exact_rerank = exact_rerank;
    in.pq_bits = pq_bits;
    in.keep_mode = keep_mode == 1 ? lrivfpq::KeepMode::kDifficulty : lrivfpq::KeepMode::kFraction;
    in.keep_lo = keep_lo;
    in.keep_hi = keep_hi;

    lrivfpq::MadaptBatchOutput out;
    out.retrieved = retrieved.mutable_data();
    out.candidate_counts = candidate_counts.mutable_data();
    out.pre_counts = pre_counts.mutable_data();
    out.rerank_counts = rerank_counts.mutable_data();
    out.keep_used = keep_used.mutable_data();
    out.ambiguity = ambiguity.mutable_data();

    lrivfpq::MadaptTimings timings;
    lrivfpq::Status status;
    {
        py::gil_scoped_release release;
        status = lrivfpq::search_lrivfpq_batch(in, out, timings);
    }
    if (!status.ok) {
        throw std::runtime_error(status.message.empty() ? "native batch search failed" : status.message);
    }

    py::dict timing;
    timing["collect_s"] = timings.collect_s;
    timing["prefilter_s"] = timings.prefilter_s;
    timing["adc_s"] = timings.adc_s;
    timing["rerank_s"] = timings.rerank_s;
    return py::make_tuple(retrieved, candidate_counts, pre_counts, rerank_counts, keep_used, ambiguity, timing);
}

/** Raw-vector-free binding for terminal ADC ranking. */
py::object search_lrivfpq_codes_batch_cpp(
        py::object queries_obj,
        py::object topm_obj,
        py::object probe_counts_obj,
        py::object keep_ctrl_obj,
        py::object lookups_obj,
        py::object ivf_list_ids_obj,
        py::object ivf_centroids_obj,
        py::object pq_codebooks_obj,
        py::object pq_codes_obj,
        py::object dim_perm_obj,
        py::object adc_precomp_obj,
        int metric_kind,
        int k,
        int min_reps,
        int buffer,
        int prefilter_enabled,
        int prefix_subq,
        int prefilter_min_candidates,
        int pq_bits,
        int keep_mode,
        double keep_lo,
        double keep_hi) {
    CArray<float> queries = queries_obj.cast<CArray<float>>();
    if (queries.ndim() != 2) {
        throw py::value_error("queries must be rank-2");
    }
    py::array_t<float> empty_train(
        std::vector<py::ssize_t>{static_cast<py::ssize_t>(0), queries.shape(1)});
    py::array_t<float> empty_norms(0);
    return search_lrivfpq_batch_cpp(
        queries_obj,
        topm_obj,
        probe_counts_obj,
        keep_ctrl_obj,
        lookups_obj,
        empty_train,
        empty_norms,
        ivf_list_ids_obj,
        ivf_centroids_obj,
        pq_codebooks_obj,
        pq_codes_obj,
        dim_perm_obj,
        adc_precomp_obj,
        metric_kind,
        k,
        min_reps,
        buffer,
        prefilter_enabled,
        prefix_subq,
        prefilter_min_candidates,
        k,
        pq_bits,
        keep_mode,
        keep_lo,
        keep_hi,
        false);
}

/**
 * @brief Binding for @c search_exact_batch_cpp: the uncompressed serving path
 *        (collect probed union, exact-rank) over a query batch.
 *
 * Coerces inputs, packs @ref lrivfpq::ExactBatchInput, allocates the two
 * output arrays, then runs @ref lrivfpq::search_exact_batch with the GIL
 * released. The 10 positional arguments mirror the old extension exactly.
 *
 * @return A 3-tuple @c (retrieved, candidate_counts, timing_dict) matching the
 *         legacy return.
 * @throws pybind11::value_error / pybind11::type_error on malformed inputs.
 * @throws std::runtime_error (Python @c RuntimeError) if the core search fails.
 */
py::object search_exact_batch_cpp(
        py::object queries_obj,
        py::object topm_obj,
        py::object probe_counts_obj,
        py::object lookups_obj,
        py::object train_obj,
        py::object train_sq_norms_obj,
        int metric_kind,
        int k,
        int min_reps,
        int buffer) {
    CArray<float> queries = queries_obj.cast<CArray<float>>();
    CArray<std::int32_t> topm = topm_obj.cast<CArray<std::int32_t>>();
    CArray<std::int32_t> probe_counts = probe_counts_obj.cast<CArray<std::int32_t>>();
    CArray<float> train = train_obj.cast<CArray<float>>();

    const bool l2 = metric_kind == 1;
    CArray<float> train_sq_norms;
    if (l2) {
        train_sq_norms = train_sq_norms_obj.cast<CArray<float>>();
    }

    if (queries.ndim() != 2 || topm.ndim() != 3 || probe_counts.ndim() != 1 || train.ndim() != 2) {
        throw py::value_error("invalid native exact batch search array ranks");
    }
    const idx_t batch_n = static_cast<idx_t>(queries.shape(0));
    const idx_t q_dim = static_cast<idx_t>(queries.shape(1));
    const idx_t reps = static_cast<idx_t>(topm.shape(1));
    const idx_t m_cap = static_cast<idx_t>(topm.shape(2));
    if (static_cast<idx_t>(topm.shape(0)) != batch_n || static_cast<idx_t>(probe_counts.shape(0)) != batch_n) {
        throw py::value_error("queries, topm, and probe_counts must share batch length");
    }
    if (static_cast<idx_t>(train.shape(1)) != q_dim) {
        throw py::value_error("train and query dimensionality must match");
    }
    if (l2 && (train_sq_norms.ndim() != 1 || train_sq_norms.shape(0) != train.shape(0))) {
        throw py::value_error("train_sq_norms must match train rows for L2 search");
    }

    if (!py::isinstance<py::list>(lookups_obj)) {
        throw py::type_error("lookups must be a list of (offsets, ids) tuples");
    }
    std::vector<CArray<std::int64_t>> owned_offsets;
    std::vector<CArray<std::int32_t>> owned_ids;
    std::vector<LookupView> views;
    parse_lookups(lookups_obj.cast<py::list>(), owned_offsets, owned_ids, views);
    if (static_cast<idx_t>(views.size()) < reps) {
        throw py::value_error("lookups length must cover every repetition");
    }

    py::array_t<std::int32_t> retrieved({batch_n, static_cast<idx_t>(k)});
    py::array_t<std::int32_t> candidate_counts(batch_n);

    lrivfpq::ExactBatchInput in;
    in.queries = queries.data();
    in.batch_n = batch_n;
    in.q_dim = q_dim;
    in.query_stride0 = elem_stride(queries, 0);
    in.query_stride1 = elem_stride(queries, 1);
    in.topm = topm.data();
    in.reps = reps;
    in.m_cap = m_cap;
    in.topm_stride0 = elem_stride(topm, 0);
    in.topm_stride1 = elem_stride(topm, 1);
    in.topm_stride2 = elem_stride(topm, 2);
    in.probe_counts = probe_counts.data();
    in.lookups = &views;
    in.train = train.data();
    in.train_rows = static_cast<idx_t>(train.shape(0));
    in.train_stride0 = elem_stride(train, 0);
    in.train_stride1 = elem_stride(train, 1);
    in.train_sq_norms = l2 ? train_sq_norms.data() : nullptr;
    in.metric = to_metric(metric_kind);
    in.k = k;
    in.min_reps = min_reps;
    in.buffer = buffer;

    lrivfpq::ExactBatchOutput out;
    out.retrieved = retrieved.mutable_data();
    out.candidate_counts = candidate_counts.mutable_data();

    lrivfpq::ExactTimings timings;
    lrivfpq::Status status;
    {
        py::gil_scoped_release release;
        status = lrivfpq::search_exact_batch(in, out, timings);
    }
    if (!status.ok) {
        throw std::runtime_error(status.message.empty() ? "native exact batch search failed" : status.message);
    }

    py::dict timing;
    timing["collect_s"] = timings.collect_s;
    timing["rerank_s"] = timings.rerank_s;
    return py::make_tuple(retrieved, candidate_counts, timing);
}

}  // namespace

/**
 * @brief Define the @c lrivfpq_native extension module.
 *
 * Exposes the four serving entry points under the same names, keyword argument
 * order, and positional-call compatibility as the historical
 * @c methods._cpp_ops extension, so @c methods/router_family.py can import this
 * module in its place unchanged.
 */
PYBIND11_MODULE(lrivfpq_native, mod) {
    mod.doc() = "C++ hot-path backend for LRIVF+PQ query serving (pybind11).";

    mod.def("collect_candidates_cpp", &collect_candidates_cpp,
            py::arg("topm"), py::arg("lookups"), py::arg("min_reps"), py::arg("buffer"),
            "Collect and deduplicate IVF candidates from CSR lookups.");

    mod.def("adc_score_cpp", &adc_score_cpp,
            py::arg("table_stack"), py::arg("table_idx"), py::arg("codes"),
            py::arg("n_subq") = -1, py::arg("pq_bits") = 8,
            "Score PQ codes with ADC tables.");

    mod.def("search_lrivfpq_batch_cpp", &search_lrivfpq_batch_cpp,
            py::arg("queries"), py::arg("topm"), py::arg("probe_counts"), py::arg("keep_ctrl"),
            py::arg("lookups"), py::arg("train"), py::arg("train_sq_norms"), py::arg("ivf_list_ids"),
            py::arg("ivf_centroids"), py::arg("pq_codebooks"), py::arg("pq_codes"), py::arg("dim_perm"),
            py::arg("adc_precomp"), py::arg("metric_kind"), py::arg("k"), py::arg("min_reps"), py::arg("buffer"),
            py::arg("prefilter_enabled"), py::arg("prefix_subq"), py::arg("prefilter_min_candidates"),
            py::arg("return_candidates_k"), py::arg("pq_bits"), py::arg("keep_mode"), py::arg("keep_lo"),
            py::arg("keep_hi"), py::arg("exact_rerank") = true,
            "Search a batch through the LRIVF+PQ C++ serving path.");

    mod.def("search_lrivfpq_codes_batch_cpp", &search_lrivfpq_codes_batch_cpp,
            py::arg("queries"), py::arg("topm"), py::arg("probe_counts"), py::arg("keep_ctrl"),
            py::arg("lookups"), py::arg("ivf_list_ids"), py::arg("ivf_centroids"),
            py::arg("pq_codebooks"), py::arg("pq_codes"), py::arg("dim_perm"), py::arg("adc_precomp"),
            py::arg("metric_kind"), py::arg("k"), py::arg("min_reps"), py::arg("buffer"),
            py::arg("prefilter_enabled"), py::arg("prefix_subq"), py::arg("prefilter_min_candidates"),
            py::arg("pq_bits"), py::arg("keep_mode"), py::arg("keep_lo"), py::arg("keep_hi"),
            "Search a batch with packed PQ codes only; no raw vector store is accepted.");

    mod.def("search_exact_batch_cpp", &search_exact_batch_cpp,
            py::arg("queries"), py::arg("topm"), py::arg("probe_counts"), py::arg("lookups"),
            py::arg("train"), py::arg("train_sq_norms"), py::arg("metric_kind"), py::arg("k"),
            py::arg("min_reps"), py::arg("buffer"),
            "Collect probed unions and exact-rank them for a query batch.");
}
