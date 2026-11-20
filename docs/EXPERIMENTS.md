# Experiments: what is run, why, and how each hypothesis is decided

This file is copied verbatim into the repository as `docs/EXPERIMENTS.md`.

## 1. The question

An IVF index makes three decisions: which list each vector goes to (assignment), which vectors
are also copied into other lists (replication), and how many lists each query searches
(probing). L-IVF makes all three with one learned router (an MLP), and scores candidates with a
compressed-code cascade. The experiments separate the components with **matched-budget
controls**: one decision is swapped from learned to geometric while the lists, the number of
copies and the probe budget are held fixed.

## 2. Datasets

| Key (code) | Paper label | Source file | Metric | Vectors | Queries evaluated | Lists |
|---|---|---|---|---|---|---|
| glove | GloVe-1.2M | glove-100-angular.hdf5 | cosine | 1,183,514 | 1,000 | 1,024 |
| sift | SIFT-1M | sift-128-euclidean.hdf5 | L2 | 1,000,000 | 10,000 | 1,024 |
| gist | GIST-1M | gist-960-euclidean.hdf5 | L2 | 1,000,000 | 1,000 | 1,024 |
| deep1m | Deep-10M | deep-image-96-angular.hdf5 | cosine | 9,990,000 | 10,000 | 4,096 |
| glove10k | GloVe-10K (smoke only) | derived from glove | cosine | 10,000 | 500 | 64 |

The key `deep1m` is historical: the index holds 9.99M vectors and the router trains on a 1M
sample. Always label it "Deep-10M" in the paper.

## 3. Method ids and paper labels

Method ids are the strings in `src/method_registry.py`. The paper only ever shows the
`display_name`.

| Method id | display_name | Group |
|---|---|---|
| HNSW | HNSW | main |
| IVF | IVF-Flat | main |
| IVFPQ | IVF-PQ | main |
| IVFPQ+R | IVF-PQ+R | main |
| MRPT | MRPT | main |
| BLISS | BLISS | main |
| NeuralLSH | Neural LSH† | main |
| LIRA | LIRA | main |
| LIVF | L-IVF (exact) | main |
| LIVF+PQ | L-IVF | main |
| LIVF+PQ-NoMultiAssign | L-IVF w/o copies | decomposition |
| LIVF+PQ-NoCascade | L-IVF w/o cascade | decomposition |
| LIVF+PQ-FixedProbe | L-IVF w/o adaptive probes | decomposition |
| LIVF+PQ-StandardCodes | L-IVF w/o planned codes | decomposition |
| LIVF+PQ-RandomReplicate | copies: random | decomposition |
| LIVF+PQ-LoadAwareReplicate | copies: load-aware | decomposition |
| LIVF+PQ-GeoSpillReplicate | copies: geometric (L-IVF + geo. spill) | decomposition |
| LIVF+PQ-GeoEntropyProbe | probe signal: geometric | decomposition |
| LIVF+PQ-SoftmaxCE | loss: softmax CE | variants |
| LIVF+PQ-Epochs60 | L-IVF, 60 epochs | variants |
| LIVF+PQ-Hidden1024 | L-IVF, 1024 hidden units | variants |

† our port: one flat 1,024-way partition, one hidden layer, stock KaHIP (no 2,000-iteration cap).

## 4. The cell matrix (campaign `paper`)

A *cell* is one (study, dataset, method, seed). Every cell serves a sweep of operating points
on one built index.

| Study | Methods | Datasets | Seeds | Cells |
|---|---|---|---|---|
| main | HNSW, IVF, IVFPQ, IVFPQ+R, MRPT | glove, sift, gist, deep1m | 0 | 20 |
| main | NeuralLSH, LIRA | glove, sift, gist, deep1m | 0 | 8 |
| main | BLISS | glove, sift, gist, deep1m | 0, 1, 2 | 12 |
| main | LIVF, LIVF+PQ | glove, sift, gist, deep1m | 0, 1, 2 | 24 |
| decomposition | the 8 decomposition ids | glove, sift, gist, deep1m | 0, 1, 2 | 96 |
| variants | LIVF+PQ-SoftmaxCE | glove, sift, gist, deep1m | 0, 1, 2 | 12 |
| variants | LIVF+PQ-Epochs60, LIVF+PQ-Hidden1024 | glove, sift | 0 | 4 |
| **total** | | | | **176** |

Decomposition cells reuse the trained router of the `main` LIVF+PQ cell with the same dataset
and seed (the "checkpoint"). Variants train their own router.

The `smoke` campaign is the same method list on glove10k, seed 0 only (the variants run on
glove10k too).

### Operating points

| Methods | Sweep |
|---|---|
| LIVF, LIVF+PQ, all decomposition ids except FixedProbe, all variants | 5 query schedules: economy (m_base 3, entropy_scale 5.0, m_max 11), economy-balanced (4, 7.5, 15), balanced (5, 10.0, 20), balanced-recall (6, 12.5, 25), recall-oriented (8, 15.0, 30) |
| LIVF+PQ-FixedProbe | fixed probe counts 3, 5, 7, 10, 14, 20 (`probe-<n>`) |
| BLISS, NeuralLSH | probes 5, 10, 20, 40 |
| LIRA | threshold-economy, threshold-selected, threshold-recall |
| HNSW | efSearch 32, 64, 128, 256 |
| IVF, IVFPQ, IVFPQ+R | nprobe 10, 20, 50, 100 |
| MRPT | target recall@10 of 50, 70, 80, 90, 95, 99% |

### Optional campaign `qps` (clean timing)

HNSW, IVF, IVFPQ, IVFPQ+R, MRPT, BLISS, LIVF, LIVF+PQ and LIVF+PQ-GeoSpillReplicate, seed 0,
4 datasets, one cell at a time with 32 threads. It is used only for the QPS figures. All
hypothesis tests use the `paper` campaign and rely on recall and vectors scanned, which do not
depend on timing.

## 5. Curve arithmetic (used by every hypothesis)

For one cell, the curve is its operating points `(w_i, r_i)`, where `w` = `avg_computations`
(vectors whose distance was computed, per query) and `r` = `recall_at_10`, sorted by `w`.
Recall is made monotone by a running maximum over increasing `w`.

* `r_A(w)`: linear interpolation of `r` against `log(w)`, defined only for `w` within the
  cell's own range.
* **Matched-work recall difference** `dR(A, B)`: let the overlap be
  `[max(minA, minB), min(maxA, maxB)]`. If the overlap's upper end is less than 1.10 × its
  lower end, the result is `NO_OVERLAP`. Otherwise take 7 log-spaced work values `g` spanning
  the overlap and return the mean of `r_A(g) - r_B(g)`.
* **Matched-recall work ratio** `WR(A, B, R)`: the work at which each curve first reaches recall
  `R`, by inverse interpolation; return `w_A(R) / w_B(R)`, or `UNREACHED` if either curve never
  reaches `R`. `R` is 0.90 and 0.95.

Seeds are paired: A and B use the same seed. A seed-0-only method (for example IVF) is paired
with every seed of the other method.

**Per-dataset verdict** for a hypothesis "A beats B":
* `SUPPORTED` if `dR` > +0.005 for every seed;
* `CONTRADICTED` if `dR` < -0.005 for every seed;
* `TIE` if |mean `dR`| ≤ 0.005 and every seed's |`dR`| ≤ 0.01;
* otherwise `INCONCLUSIVE`.

The report prints the mean, minimum and maximum of `dR` over seeds, and of `WR` at 0.90 and
0.95, next to every verdict.

## 6. Hypotheses

| Id | Claim tested (A vs B) | A | B | Expected from the seed-0 pilot |
|---|---|---|---|---|
| H1 | Learned routing does not reduce work over k-means routing | LIVF | IVF | B beats A on 3 of 4 datasets |
| H2 | The router's lists are larger per probe than k-means lists | list-size statistic (below) | | ratio > 1 everywhere |
| H3 | The cascade cuts work at equal recall | LIVF+PQ | LIVF+PQ-NoCascade | A beats B |
| H4 | Copies raise recall at equal work | LIVF+PQ | LIVF+PQ-NoMultiAssign | A beats B |
| H5a | Router confidence picks better points than chance | LIVF+PQ | LIVF+PQ-RandomReplicate | A beats B (small on GloVe) |
| H5b | Geometric spilling beats router-confidence copying | LIVF+PQ-GeoSpillReplicate | LIVF+PQ | A beats B |
| H5c | Balance alone (load-aware) competes with router confidence | LIVF+PQ-LoadAwareReplicate | LIVF+PQ | reported, no direction |
| H6 | The router's entropy is a better probe signal than geometric entropy | LIVF+PQ | LIVF+PQ-GeoEntropyProbe | TIE on GloVe, A beats B on SIFT |
| H7 | Entropy-adaptive probing beats fixed probing | LIVF+PQ | LIVF+PQ-FixedProbe | unknown |
| H8 | BCE training beats softmax cross-entropy | LIVF+PQ | LIVF+PQ-SoftmaxCE | A beats B |
| H9 | The router is not under-trained or under-sized | LIVF+PQ-Epochs60 and LIVF+PQ-Hidden1024 | LIVF+PQ | TIE (|dR| < 0.01); flag if A beats B by ≥ 0.01 |
| H10 | Hybrid vs strongest baselines (descriptive) | LIVF+PQ-GeoSpillReplicate | IVFPQ+R, HNSW, IVF | WR at 0.90 and 0.95 reported |

**H2 list-size statistic.** For every main LIVF+PQ cell:
* `primary` = sizes of lists from `staging/point_to_buckets.npy` (column 0);
* `served` = sizes from `staging/lookups/rep0_offsets.npy` (copies included);
* `kmeans` = sizes from `staging/ivf_list_ids_index.npy`.

For each, report `E = sum(n^2) / sum(n)`, the largest list, and the number of empty lists.
H2 is SUPPORTED on a dataset if `E_primary / E_kmeans` > 1 for every seed.

## 7. Sanity checks (failing any one marks the report FAILED)

1. Every planned cell has a `.done` stamp, unless it is listed under "allowed failures"
   (only NeuralLSH timeouts are allowed).
2. **Copy budget matched:** for each dataset and seed, the `extra_copies` of RandomReplicate,
   LoadAwareReplicate and GeoSpillReplicate equal those of LIVF+PQ. They are read from each
   cell's `staging/replication_stats.json`; the sum over repetitions is compared.
3. **Probe budget matched:** for each dataset, seed and query schedule, GeoEntropyProbe's
   `avg_probe_count` is within 10% of LIVF+PQ's.
4. No NaN or negative values in recall, `avg_computations` or QPS columns.
5. Every decomposition cell's `router_checkpoint_lineage.json` names the main LIVF+PQ cell of
   the same dataset and seed.

## 8. Reference comparison (validation against the earlier campaign)

`make compare REF=<reference.json>` compares rows present in both runs, matched on dataset,
method id, seed and operating point. The reference file lives outside the repository. It gives
the earlier exports' paths and the old method-id token to translate. Tolerances:

| Methods | |recall@10 difference| | Work ratio |
|---|---|---|
| IVF, IVFPQ, IVFPQ+R | ≤ 0.002 | within 1% |
| HNSW | ≤ 0.01 | within 5% |
| MRPT | ≤ 0.02 | within 15% |
| BLISS, NeuralLSH, LIRA, all LIVF ids | ≤ 0.01 | within 10% |

QPS is reported as a ratio only, never checked: the runs used different thread counts and
concurrency. Exact equality is not expected anywhere. Router training (multi-threaded
TensorFlow) and HNSW construction are not bit-reproducible, so the tolerances are the
acceptance test.

## Work metrics (revised)

Every row of `rows.csv` carries three work metrics. `work_scoring_equivalent` is the analytic
`distance_scoring_equivalent_work` where the method reports it; for methods that score exact distances only
(HNSW, IVF, MRPT, BLISS, LIRA, NeuralLSH, LIVF) it equals `avg_computations`; otherwise it is left empty.
`work_postings` is `candidates_before_prefilter` when present, else `avg_computations`. `work_reported` is
`avg_computations`, the value used so far. Hypothesis verdicts, curves and figures use scoring-equivalent work
as the primary metric; `hypotheses_postings.md` and `hypotheses_reported.md` give the same tests on the other two,
and a comparison where either side lacks the chosen metric prints `n/a (metric missing)` instead of falling back.
The reason is that for cascade methods `avg_computations` counts only the candidates that survive the prefix
filter and omits the prefix scan, while exact and IVF-PQ+R methods count every candidate, so comparing the
reported values across the two groups favours the cascade; scoring-equivalent work puts both on one scale.

## Add-on 2: fixed in advance

1. The geometric recipe's headline setting is `GeoRecipe+PQ` as run in the add-on campaign (copy budget inherited from
   L-IVF's confidence rule). Copy fractions C0, C10, C25 and C50 are sensitivity only; no fraction is chosen on test queries.
2. Baselines with exact re-ranking are compared at their best re-rank depth (lower envelope over 64, 128, 256, 512).
3. Factorial predictions (verdicts as in section 5, primary metric):
   Z1 k-means lists beat learned lists under centroid routing (SUPPORTED on >= 3 of 4 corpora);
   Z2 k-means lists beat learned lists under MLP routing (SUPPORTED on >= 3 of 4);
   Z3 MLP routing vs centroid routing on k-means lists: no directional prediction (two-sided);
   Z4 MLP routing beats centroid routing on learned lists (SUPPORTED on >= 3 of 4).

## Build time column `build_own_s`

`rows.csv` has `build_own_s`: `build_wall_s` when the cell reused another cell's router checkpoint
(`reused_router_checkpoint` true), otherwise `build_total_s`. Reused checkpoints carry the original router's
training time inside `build_total_s`, which is not the reusing cell's own cost. Reports and figures that show
build time use `build_own_s`.

## Total work: scan, routing and tables (final run)

`work_total = work_scan + work_routing + work_tables`, in full-distance equivalents per query (one equivalent = d
multiply-adds). `work_scan` is `distance_scoring_equivalent_work` (unchanged). Rules (`src/measurement_contract.py`,
each row records its rule in `work_routing_rule` / `work_table_rule`):

* routing: centroid routing = L; router MLP = R(d h + h L)/d with h = 512 (R = 1 for L-IVF, the repetitions for BLISS);
  a distance-entropy probe signal on MLP routing adds L; LIRA = L + (probe-MLP multiply-adds)/d; HNSW, MRPT: 0 (their
  traversal is in the scan term or not counted); ScaNN: not modelled.
* tables (8-bit residual PQ with precomputed list terms, i.e. IVF-PQ+R and the L-IVF cascade): 256 + probes x 256 M / d.
  FastScan uses 16-entry tables. Exact-scan methods: 0.
* `work_comparable = false` for FastScan and ScaNN: they are compared on QPS only.
