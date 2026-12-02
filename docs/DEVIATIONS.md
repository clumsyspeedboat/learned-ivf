# Deviations from the pre-registration

The pre-registration is `docs/PREREGISTRATION.md` at tag `final-v2` (runtime fingerprint `35ffac57…`). Every
change of plan after that tag is listed here. None changed the code that produces results.

1. **More parallel cells (2026-11-22).** `final` started with `JOBS=8` as registered and was resumed after 10 h with
   `JOBS=16` (77 of 576 cells done). The 8 cells running at the interruption were deleted and rerun from scratch; no
   `THREADS_*` value changed. Work, recall and verdicts do not depend on concurrency. Timing columns of `final` (own
   build time, in-run throughput) therefore ran under more load; throughput in the paper comes from `final-qps`.
2. **ScaNN trains on all cores.** ScaNN's tree and quantiser training ignore the thread setting (about 70 threads per
   cell), so its build time is not comparable with the other methods. ScaNN is context only (no work verdict, K18).
3. **Neural LSH on GloVe and GIST, exploratory (2026-11-24).** The registration runs Neural LSH on SIFT and Deep only,
   because its single-threaded KaHIP partition exceeded 18 h on GloVe and GIST during development. Both cells were run
   outside `final`, in `runs/neurallsh-extra` (`make nlsh-extra`), from the same commit and settings with a 60 h limit
   and `NICE=19`, while `final` ran. They finished (23.0 h and 24.6 h) and are reported as exploratory rows; Neural LSH
   enters no prediction. They were started by the LLM coding assistant used in this project after the authors asked
   whether a rerun was possible, without an explicit go-ahead.
4. **Incidental read (2026-11-22).** Two log lines with LIRA recall on Deep (0.9923, 0.9934) were printed while checking
   a cell's progress, before the coverage decision. LIRA is in no prediction; that cell was later rerun from scratch.
5. **Partial test results read early (2026-11-26).** By the authors' decision, the paper's figures were drawn from the
   finished cells of `final` while it ran (about 417 of 576 cells), before the coverage decision. The scripts read the
   cell outputs read-only. The confirmatory analysis (`make final-report`) is unchanged and was run on the complete
   campaign.
6. **Report bookkeeping (after the run).** `report/final_report.py` marked K17 (load records, which exist only in
   `final-qps`) as FAIL in the `final` report. K17 is now allowed to be empty there and K16 in `final-qps`; no check
   logic changed. The launch guard of the `Makefile` now compares the runtime fingerprint with the registered one
   instead of requiring HEAD to be the tag, so documentation and report commits after the tag do not block a rerun.
7. **`final-qps` start and concurrent light work (2026-11-28 onwards).** `final-qps` was started after `final` and the
   Neural LSH cells had finished, alone on the machine. While it ran, the result scripts were run a few times pinned to
   one hardware thread at the lowest priority (`taskset -c 63 nice -n 19`, single-threaded BLAS), for at most a few
   minutes each.
8. **`final-qps` plan bug and repair (2026-12-01).** `Grid-K-near-mlp-adapt` serves on the frozen-lists router trained
   by `Grid-K-conf-mlp-adapt` and looks that cell up under the study it has in `final` ("decomposition"). `final-qps`
   runs every cell under study "main", so the lookup failed at once (exit 3, "completion marker or request missing") on
   all four corpora; no other `final-qps` cell reads a router this way. Without changing code, `make qps-repair` runs,
   after the campaign and one cell at a time, `Grid-K-conf-mlp-adapt` again under study "decomposition" (same
   settings; its stamp is kept outside `stamps/`, so it adds no row) and then the failed cell. The router is retrained
   rather than reused (same seed and data; multithreaded training need not be bit-identical).
9. **ScaNN scores by inner product on every corpus (found 2026-12-02).** `src/methods/scann_baseline.py` builds ScaNN
   with `"dot_product"` and normalises only cosine corpora. On Deep (unit norm) and SIFT (norms within 0.1% of 509)
   inner-product order equals $L_2$ order up to ties, so those results stand. GIST's norms vary (coefficient of
   variation 0.29), and ScaNN and ScaNN-NoSOAR reach Recall@10 of only about 0.001 there, in `final` and `final-qps`
   alike. The source is not changed (fingerprint); ScaNN on GIST is excluded from the report. ScaNN is context only (K18),
   so no verdict depends on it.
