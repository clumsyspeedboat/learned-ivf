# Pre-registration: final run

## 2. Data

| Corpus | Vectors | Dim | Metric | Lists | Official queries | Validation / test split |
|---|---|---|---|---|---|---|
| GloVe-1.2M | 1,183,514 | 100 | cosine | 1024 | 10,000 | 2,000 / 8,000 |
| SIFT-1M | 1,000,000 | 128 | L2 | 1024 | 10,000 | 2,000 / 8,000 |
| GIST-1M | 1,000,000 | 960 | L2 | 1024 | 1,000 | 200 / 800 |
| Deep-10M | 9,990,000 | 96 | cosine | 4096 | 10,000 | 2,000 / 8,000 |

* Split: a fixed random 20% of the official queries is the validation set (numpy `default_rng(20261120)` per corpus,
  written once to `data/<corpus>/query_split.npz` with `val_idx`, `test_idx`). Test results use only `test_idx`.
  Validation is used only for the coverage pre-flight (section 6) and nothing else; no constant of any method is chosen on
  it or on test.
* Router labels: exact top-100 neighbours over the **full corpus**, self excluded, for every router-training vector, on
  every corpus (FAISS `IndexFlatIP` for cosine on normalised vectors, `IndexFlatL2` otherwise; batched; FAISS exact SIMD search, `THREADS_PREPARE` = 16).
  Stored as corpus indices in `data/<corpus>/router/<seed>/router_groundtruth_full.npy`. SIFT and GIST already train on the
  full corpus; GloVe (84.5% sample) and Deep (10% sample) change. Deep took about 3.3 h per seed. The label audit counts fp32 ties as matches. With full-corpus labels every corpus point is listed by the training graph (k-means centroids for the initial lists, every reassignment round re-lists the whole corpus); the router is trained on the sample.
* Router-training sample: as now (1M vectors per seed; SIFT and GIST the whole corpus).

## 3. Methods

### 3.1 L-IVF (fixed, as in figure G)
Multi-label BCE, 512 hidden units (one ReLU layer), 20 epochs, reassignment every 5 epochs (top-2 power-of-two), served
lists = router top-1 (argmax), low-confidence copies tau 0.75, at most 3 lists, adaptive probe count from router entropy
(m_base 5, m_max 20, scale auto-calibrated per m_base at serving, on the cell's own routing-entropy distribution over 2,000 router-training vectors (`staging/entropy_sample.npy`)), PQ cascade with planned codes.

### 3.2 The 24-cell grid (2 x 3 x 2 x 2), per corpus and seed
| Factor | Levels | Exact definition |
|---|---|---|
| Partition | k-means; learned | k-means = `ivf_list_ids_index` of the main cell; learned = L-IVF's served lists (`argmax_primaries`) |
| Copies | none; nearest lists; low-confidence | none: `copies_enabled=False`. Both copying levels use the same number of copied points B = L-IVF's own budget for that corpus and seed (from its `replication_stats.json`), each copied into its next A-1 = 2 lists. Nearest = the B points with the lowest geometric top-1 probability on the cell's own list centroids (`_geometric_spill_copies`). Low-confidence = the B points with the lowest router top-1 probability, copied to their next router-ranked lists; on k-means lists the router is the frozen-lists router |
| Routing | centroid; MLP | centroid: distance to list centroids (k-means centroids; for learned lists the mean of each list's members, `list_centroids`); MLP: the cell's router (learned lists: L-IVF's; k-means lists: the frozen-lists router) |
| Probe count | fixed; adaptive | fixed: the m best lists by the cell's routing; adaptive: the entropy of the cell's own routing distribution (router softmax, or softmax over negative squared centroid distances at `_geometric_temperature`), same schedule formula as L-IVF, with the scale auto-calibrated per m_base at serving on the cell's own routing-entropy distribution over 2,000 router-training vectors (`staging/entropy_sample.npy`) |

Two router trainings per (corpus, seed): **main** (L-IVF) and **frozen** (k-means lists, `reassign_interval=0`,
`train_from_shared_init`, PQ state and k-means loaded from main). All 24 cells are serving configurations over those two
checkpoints and the shared k-means and PQ state. The cell (learned, low-confidence, MLP, adaptive) is L-IVF itself.

### 3.3 Single changes outside the grid (rows of figure G that are not grid cells)
At the L-IVF corner: softmax CE (training); 60 epochs (training); capped lists; lists as trained (serve the final
reassignment instead of router top-1); random copies (same B); distance entropy with MLP routing; rank-allocated probes
(alpha 0.5); tau 0.5; tau 0.9; full PQ scan.
At the recipe corner (k-means, nearest, centroid, fixed): full PQ scan; random copies (same B); copy budgets 10, 25, 50% of N
(0% is the grid cell with no copies).

### 3.4 Index-size replication
512 and 2048 lists, SIFT and GloVe, seeds 0-2: L-IVF (own training) and the recipe (own k-means). Reported as a
replication of the corner comparison, not as a single change.

### 3.5 Baselines (rerun under the final fingerprint; ScaNN new, both variants in `final` and `final-qps`)
| Id | Settings | Seeds |
|---|---|---|
| IVF-PQ+R | dense nprobe (3, 5, 7, 10, 14, 20, 30, 50, 100, 200) x re-rank depth (64, 128, 256, 512); curve = lower envelope | 0-2 |
| IVF-PQ FastScan+R | 4-bit, 2M sub-quantisers, same sweep and envelope; **QPS axis only** (gate A: the work model cannot express 4-bit SIMD scoring); rows keep their work columns, marked `work_comparable = false` | 0-2 |
| ScaNN (`ScaNN`, `ScaNN-NoSOAR`) | num_leaves = list count, `score_ah(2, 0.2)`, `reorder(256)`, SOAR on (`soar_lambda 1.5`, `overretrieve_factor 2.0`) and off, leaves searched (3, 5, 7, 10, 14, 20, 30, 50); recall, QPS, memory and build only. **Context only:** no work verdict, no directional prediction vs the recipe; SOAR on vs off mirrors our copies factor | 0-2 |
| HNSW | M 32, efConstruction 200, efSearch (16, 32, 64, 128, 256, 512) | 0-2 |
| BLISS | as in the paper campaign | 0-2 |
| LIRA | as in the paper campaign | 0-2 (Deep: 0) |
| Neural LSH | as in the paper campaign, 18 h limit | 0, SIFT and Deep only (it timed out on GloVe and GIST twice; reported as "did not finish") |

## 4. Work metric (the primary axis)

`work_total = scan + routing + tables`, in full-distance equivalents per query:
* scan = `distance_scoring_equivalent_work` as now (exact candidates + prefix and survivor PQ blocks);
* routing: centroid routing = L (one distance per list); MLP = (d·h + h·L) / d with h = 512 (for BLISS: x R tables;
  LIRA: its probe model's multiply-adds / d); HNSW and ScaNN: 0 here (their graph or tree search is in their scan or not
  measured; ScaNN is exempt from work);
* tables: PQ lookup tables built per query x 256·d / d = 256 per table (one per query for global PQ; one per probed list for
  residual PQ unless precomputed tables are used, in which case the documented FAISS cost); each method states its rule in
  code and a test.
Secondary columns: scan-only work, postings, bytes per vector, own build time, measured routing time per query, QPS at batch
1 and 256. `src/measurement_contract.py` gets `routing_work` and `table_work` arguments; the old function stays for the old
campaigns.

## 5. Statistics and verdicts

* Store per-query recall@10 for every operating point (`per_query_recall.npy`, aligned with `test_idx`).
* Contrast A vs B per (corpus, seed): dR = mean over 7 log-spaced works in the shared band of recall_A - recall_B; WR at
  recall 0.90 and 0.95. Interval: paired bootstrap over test queries (1,000 resamples, same resample for A and B, curves
  rebuilt per resample), 95% percentile interval.
* Verdict per corpus: SUPPORTED if the seed-mean dR > +0.005 and the interval excludes 0 in every seed; CONTRADICTED
  symmetrically; TIE if |seed-mean dR| <= 0.005; otherwise INCONCLUSIVE; NO_OVERLAP if the shared band is under 1.5x.
* Grid analysis per corpus: main effect of a factor = mean of its contrasts over all level combinations of the other three
  (copies: none vs nearest, nearest vs low-confidence, none vs low-confidence); two-way interactions as difference of
  differences; all with bootstrap intervals. Reported as one effects table per corpus and one pooled.

## 6. Operating points and the coverage pre-flight

* Fixed probe counts: (1, 2, 3, 5, 7, 10, 14, 20, 30, 50, 100, 150, 200).
* Adaptive schedules: m_base in (1, 2, 3, 5, 8, 12, 20, 30), m_max = 4 x m_base + 10, scale auto-calibrated.
* (Changed 2026-11-20, before any final code: the extension points are always run instead of being added after a
  pre-flight. Serving extra points costs minutes; a seed-0 pre-flight on full data would cost a day of trainings.)
* Coverage is decided on the **validation queries only**, after the run and before any test number is read: for each
  pre-registered contrast, the shared work band on validation recall must span >= 1.5x and both curves must reach recall
  0.90, otherwise the contrast is NO_OVERLAP. `final_coverage.md` lists the decision per contrast; the test verdicts are
  computed only for contrasts it marks COVERED. This is the validation split's only use. Coverage uses `work_total`, the verdict axis; rows with `work_comparable = false` (FastScan, ScaNN) get no coverage decision.

---

## 9. Pre-registration (one commit, then tag `final-v1`; nothing below may change afterwards)

Tags, in order: `dev-final` (before P0, section 7a); `final-v1` on the pre-registration commit, after the smoke and the
validation pre-flight pass. Both annotated, never moved, nothing pushed. `make run CAMPAIGN=final` refuses to start unless
HEAD is exactly `final-v1` and the working tree is clean (add this guard in phase P, item 11).

`docs/PREREGISTRATION.md` with: sections 2-6 verbatim; the predictions: partition main effect k-means better (>= 3 of 4
corpora); copying better than none (>= 3 of 4); nearest better than low-confidence (>= 3 of 4); fixed count at least as good
as adaptive (no corpus CONTRADICTED); routing two-sided; recipe better than L-IVF (4 of 4); recipe vs baselines as decided
at gate A (recipe better than IVF-PQ+R at its best re-rank depth, 4 of 4; no prediction against HNSW, FastScan or
ScaNN); C1 random copies and distance entropy lose (>= 3 of 4). The run uses the tagged commit's fingerprint only.
Multiple comparisons: the predictions listed here are the confirmatory family. For each, a one-sided bootstrap p per
(corpus, seed) is combined over seeds by the maximum; Holm's correction at 0.05 is applied over the whole family x corpora,
and the paper reports a prediction as SUPPORTED only if its verdict and its Holm-adjusted test both say so. Every other
contrast (grid interactions, sensitivity, baselines) is labelled exploratory.

---

## Confirmatory family

Each row is one prediction; its verdict is computed per corpus, its one-sided bootstrap p per (corpus, seed), combined
over seeds by the maximum, then Holm-corrected at 0.05 over the whole family x corpora. A prediction is SUPPORTED only
if its verdict and its Holm test both say so. Every other contrast is exploratory.

| prediction | A vs B | direction | corpora | test | expected |
|---|---|---|---|---|---|
| partition effect | mean over the 12 (copies, routing, probe) combinations of `Grid-K-c-r-n` vs `Grid-L-c-r-n` | k-means better | all four, seeds 0-2 | one-sided (A better) | >= 3 of 4 corpora |
| copying vs none (nearest) | `Grid-P-near-r-n` vs `Grid-P-none-r-n`, 8 combinations | copying better | all four | one-sided | >= 3 of 4 |
| copying vs none (low-confidence) | `Grid-P-conf-r-n` vs `Grid-P-none-r-n`, 8 combinations | copying better | all four | one-sided | >= 3 of 4 |
| nearest vs low-confidence copies | `Grid-P-near-r-n` vs `Grid-P-conf-r-n`, 8 combinations | nearest better | all four | one-sided | >= 3 of 4 |
| fixed count vs adaptive | `Grid-P-c-r-fix` vs `Grid-P-c-r-adapt`, 12 combinations | fixed at least as good | all four | one-sided; no corpus CONTRADICTED | no corpus contradicted |
| routing | `Grid-P-c-cent-n` vs `Grid-P-c-mlp-n`, 12 combinations | none (two-sided) | all four | two-sided | - |
| recipe vs L-IVF | `Grid-K-near-cent-fix` vs `LIVF+PQ` | recipe better | all four | one-sided | 4 of 4 |
| recipe vs IVF-PQ+R | `Grid-K-near-cent-fix` vs `IVFPQ+R` (lower envelope over re-rank depths) | recipe better | all four | one-sided | 4 of 4 |
| C1: random copies lose | `LIVF+PQ` vs `LIVF+PQ-RandomCopies` | router-confidence copies better | all four | one-sided | >= 3 of 4 |
| C1: distance entropy loses | `LIVF+PQ` vs `LIVF+PQ-DistEntropy` | router entropy better | all four | one-sided | >= 3 of 4 |

Coverage (PLAN section 6): decided on validation queries only; a contrast whose shared work band is under 1.5x or whose
curves do not both reach recall 0.90 is NO_OVERLAP and gets no test verdict.

## Rows of the final campaign (`final`, 576 cells)

| id | display name | cells |
|---|---|---|
| `HNSW` | HNSW | 12 |
| `IVFPQ+R` | IVF-PQ+R | 12 |
| `BLISS` | BLISS | 12 |
| `NeuralLSH` | Neural LSH† | 2 |
| `LIRA` | LIRA | 10 |
| `LIVF+PQ` | L-IVF | 12 |
| `LIVF+PQ-NoCascade` | L-IVF w/o cascade | 12 |
| `LIVF+PQ-SoftmaxCE` | loss: softmax CE | 12 |
| `LIVF+PQ-Epochs60` | L-IVF, 60 epochs | 12 |
| `LIVF+PQ-Tau050` | L-IVF, tau 0.5 | 12 |
| `LIVF+PQ-Tau090` | L-IVF, tau 0.9 | 12 |
| `IVFPQFS+R` | IVF-PQ FastScan+R | 12 |
| `ScaNN` | ScaNN | 12 |
| `Grid-K-none-cent-fix` | Grid: k-means lists, no copies, centroid routing, fixed count | 12 |
| `Grid-K-none-cent-adapt` | Grid: k-means lists, no copies, centroid routing, adaptive count | 12 |
| `Grid-K-none-mlp-fix` | Grid: k-means lists, no copies, MLP routing, fixed count | 12 |
| `Grid-K-none-mlp-adapt` | Grid: k-means lists, no copies, MLP routing, adaptive count | 12 |
| `Grid-K-near-cent-fix` | Geometric recipe | 12 |
| `Grid-K-near-cent-adapt` | Grid: k-means lists, nearest-list copies, centroid routing, adaptive count | 12 |
| `Grid-K-near-mlp-fix` | Grid: k-means lists, nearest-list copies, MLP routing, fixed count | 12 |
| `Grid-K-near-mlp-adapt` | Grid: k-means lists, nearest-list copies, MLP routing, adaptive count | 12 |
| `Grid-K-conf-cent-fix` | Grid: k-means lists, low-confidence copies, centroid routing, fixed count | 12 |
| `Grid-K-conf-cent-adapt` | Grid: k-means lists, low-confidence copies, centroid routing, adaptive count | 12 |
| `Grid-K-conf-mlp-fix` | Grid: k-means lists, low-confidence copies, MLP routing, fixed count | 12 |
| `Grid-K-conf-mlp-adapt` | Grid: k-means lists, low-confidence copies, MLP routing, adaptive count | 12 |
| `Grid-L-none-cent-fix` | Grid: learned lists, no copies, centroid routing, fixed count | 12 |
| `Grid-L-none-cent-adapt` | Grid: learned lists, no copies, centroid routing, adaptive count | 12 |
| `Grid-L-none-mlp-fix` | Grid: learned lists, no copies, MLP routing, fixed count | 12 |
| `Grid-L-none-mlp-adapt` | Grid: learned lists, no copies, MLP routing, adaptive count | 12 |
| `Grid-L-near-cent-fix` | Grid: learned lists, nearest-list copies, centroid routing, fixed count | 12 |
| `Grid-L-near-cent-adapt` | Grid: learned lists, nearest-list copies, centroid routing, adaptive count | 12 |
| `Grid-L-near-mlp-fix` | Grid: learned lists, nearest-list copies, MLP routing, fixed count | 12 |
| `Grid-L-near-mlp-adapt` | Grid: learned lists, nearest-list copies, MLP routing, adaptive count | 12 |
| `Grid-L-conf-cent-fix` | Grid: learned lists, low-confidence copies, centroid routing, fixed count | 12 |
| `Grid-L-conf-cent-adapt` | Grid: learned lists, low-confidence copies, centroid routing, adaptive count | 12 |
| `Grid-L-conf-mlp-fix` | Grid: learned lists, low-confidence copies, MLP routing, fixed count | 12 |
| `LIVF+PQ-Capped` | L-IVF, capped lists | 12 |
| `LIVF+PQ-AsTrained` | L-IVF, lists as trained | 12 |
| `LIVF+PQ-RandomCopies` | L-IVF, random copies | 12 |
| `LIVF+PQ-DistEntropy` | L-IVF, geometric probe signal | 12 |
| `LIVF+PQ-RankAlloc050` | L-IVF, rank-allocated probes | 12 |
| `Recipe-NoCascade` | Geometric recipe w/o cascade | 12 |
| `Recipe-RandomCopies` | Geometric recipe, random copies | 12 |
| `Recipe-C10` | Geometric recipe, 10% copies | 12 |
| `Recipe-C25` | Geometric recipe, 25% copies | 12 |
| `Recipe-C50` | Geometric recipe, 50% copies | 12 |
| `LIVF+PQ-L512` | L-IVF, 512 lists | 6 |
| `Recipe-L512` | Geometric recipe, 512 lists | 6 |
| `LIVF+PQ-L2048` | L-IVF, 2048 lists | 6 |
| `Recipe-L2048` | Geometric recipe, 2048 lists | 6 |
| `ScaNN-NoSOAR` | ScaNN without SOAR | 12 |
| **total** | | **576** |

`final-smoke` = 102 cells (glove10k and sift10k, seed 0, 51 ids each); `final-qps` = 54 cells (seed 0, 4 corpora, 13 ids
x 4 + Neural LSH on sift and deep1m).

## Full-corpus router labels (exact top-100 over the whole corpus, self excluded)

| corpus | sample | router vectors | corpus size | mode | sha256 |
|---|---|---|---|---|---|
| glove | seed0 | 1,000,000 | 1,183,514 | computed | `ccbfce82609e9d8704973b8e00a599422dc564465a7fbc6d2a026547c3a28ae7` |
| glove | seed1 | 1,000,000 | 1,183,514 | computed | `d4be36d8458679efdb0d2bc296e738a821a39fee6e855f61d3970e4aca90302b` |
| glove | seed2 | 1,000,000 | 1,183,514 | computed | `dfa04109857689494e25eb9832b2502531ca258b7b3b9bdb4f43b1933af5133a` |
| sift | full | 1,000,000 | 1,000,000 | linked_sample_is_corpus | `133a5f271b803cee1fc9170de5ca203cf8310d340e5f6a308a26fb97e94c1eee` |
| gist | full | 1,000,000 | 1,000,000 | linked_sample_is_corpus | `b984a88a9bdf77031a2d75ac316c8ffd4cdefa699d2d27aebf4208c4a4eab79d` |
| deep1m | seed0 | 1,000,000 | 9,990,000 | computed | `e79d27202856d1df5f855e09f1b194b6f6f5d9cdaedddaa793ca909d04c8a0cf` |
| deep1m | seed1 | 1,000,000 | 9,990,000 | computed | `478cca10fbf3aefde695f0704f4bf1e3f4805e924f5b967fb64cccc3199a57f0` |
| deep1m | seed2 | 1,000,000 | 9,990,000 | computed | `fe4f2a8298ef980bf026a1a57ecafed46c33ef18c3b86aab60493308c1fa402e` |

The final campaign reuses these files and verifies their sha256 in its prepare step (`prepare.py --labels`).

## Changes after the smoke, before the tag

1. Coverage axis: the pre-flight now uses `work_total` (the verdict axis) instead of the scan-only work; rows with
   `work_comparable = false` get no coverage decision (commit "Coverage on the work_total axis").
2. `final` is launched with `JOBS=8` instead of 16 (peak threads 128 > nproc 64 at 16).
3. Validation accounting (2026-11-22): the first launch from `final-v1` (`8dbbfa9`) was stopped after 35 minutes,
   with 8 baseline cells done and no validation or test number read, and its outputs were deleted. The cause: the
   validation pass of the router-family cells evaluated without the diagnostic counters, so its total work fell back to
   the nominal probe depth and to zero exact re-ranks, and coverage would have been decided on wrong work. Validation
   rows now use the same diagnostic evaluation as test rows; total work refuses to fall back (except the probe count of
   fixed probing, which is the probe depth by definition); check K19 recomputes the table work of every validation row
   from its own probe count (commit "Fix: validation work uses the diagnostic counters of test work"). The smoke was
   rerun from scratch on that commit. Because tags are never moved, `final-v1` stays where it is and the run starts from
   the tag `final-v2` on this commit; everywhere section 9 says `final-v1`, read `final-v2`. Nothing in sections 2-6
   or in the predictions changed.
4. The launch commands are written relative to the repository root (the absolute path contained the old method name
   and failed check K0 on the rerun smoke).

## Launch commands

```bash
# from the repository root
PY=/home/ansible/miniconda3/envs/lindex/bin/python
make plan CAMPAIGN=final PY=$PY && make dry-run CAMPAIGN=final PY=$PY JOBS=8
tmux new-session -d -s livf_final -c "$PWD" \
  "make run CAMPAIGN=final PY=$PY JOBS=8 2>&1 | tee runs/final_launch.log; make final-report CAMPAIGN=final PY=$PY; exec bash"
# later, alone on the machine (the user schedules it): make run CAMPAIGN=final-qps JOBS=1
```
