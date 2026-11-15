# Method Walkthrough: LRIVF and LRIVF+PQ from First Principles

This document explains the final method surface from raw vectors to reported
metrics. It is deliberately executable in spirit: every control signal is
defined, every serving stage is distinguished, and one small running example
is evaluated immediately beside the equation that transforms it. The reader
never has to match a detached example back to an earlier derivation.

It is also a semantic contract for the repository. If implementation behavior
changes, this document, `MEASUREMENTS.md`, the method registry, and the release
tests must change together.

## 1. What problem is being solved?

Let the indexed corpus be

```text
X = {x_1, ..., x_N},  x_i in R^d,
```

and let `q` be a query. Exact nearest-neighbor search evaluates the dataset
distance `D(q,x_i)` for every point and returns

```text
NN_k(q) = arg top-k smallest_{i in {1,...,N}} D(q,x_i).          (1)
```

For cosine datasets, vectors are normalized and larger inner product is
equivalent to smaller cosine distance. For Euclidean datasets, squared L2 is
used. Exact search is accurate but costs `N` full-dimensional scores per query.

Approximate nearest-neighbor (ANN) indexes search only a candidate set
`C(q) subset X`. Retrieval quality is measured offline as

```text
Recall@k(q) = |R_k(q) intersect NN_k(q)| / k,                    (2)
Recall@k    = (1/Q) sum_{q=1}^Q Recall@k(q),                    (3)
```

where `R_k(q)` is the returned ranking. A live server cannot observe Equation
(2), because computing `NN_k(q)` would defeat ANN search. LRIVF therefore
uses router-score dispersion as a bounded control signal; it does not treat
entropy as observed recall or as a calibrated probability of failure.

## 2. Vocabulary and the three layers of the design

- **Centroid:** a representative vector for a coarse region.
- **Bucket/list/partition:** a posting list opened as one coarse search unit.
- **Probe:** opening one bucket for a query.
- **Candidate:** a unique point gathered from the probed posting lists.
- **Materialization:** deciding which posting list or lists contain a point ID.
- **Exact scoring:** evaluating all `d` coordinates of a candidate.
- **Product quantization (PQ):** replacing a vector with one code per
  subvector.
- **ADC:** asymmetric distance computation; the query remains uncompressed and
  a stored point is scored through PQ lookup tables.
- **Exact rerank:** exact-scoring a short ADC-selected shortlist.

The method has three logically separate layers:

1. **Semantic routing:** a neural router predicts buckets containing true
   neighbors, rather than merely reproducing the nearest-centroid label.
2. **Bounded control:** confidence decides write-time replication and entropy
   decides query-time probe count.
3. **Scoring representation:** LRIVF exact-scores the gathered union;
   LRIVF+PQ applies a packed residual-PQ cascade before exact reranking.

This separation is important. LRIVF and LRIVF+PQ share the same learned
routing idea but occupy different compute/storage points.

## 3. Classical and learned controls

### 3.1 IVF

IVF learns `B` k-means centroids `c_1,...,c_B`. Its geometric assignment is

```text
a_i^(0) = arg min_b D(x_i, c_b).                                (4)
```

It stores `i` in list `L_{a_i^(0)}`. At query time it ranks centroids, opens a
fixed `nprobe`, exact-scores the deduplicated union, and returns the top `k`.
Hard assignment can separate neighbors near a centroid boundary, while fixed
probing spends the same coarse budget on every query.

### 3.2 IVFPQ and IVFPQ+R

IVFPQ keeps IVF's geometric lists but stores PQ codes and returns ADC-ranked
results without loading raw base vectors. IVFPQ+R asks ADC for 256 candidates
and exact-ranks that shortlist. Together they isolate codes-only compression
from conventional PQ plus exact reranking.

### 3.3 HNSW

HNSW stores a navigable proximity graph and exposes a frontier through
`efSearch`. It is a strong graph baseline, not an IVF ablation: its links,
memory layout, build process, and traversal semantics are different.

### 3.4 BLISS and BLISS-KMeans

BLISS learns partitions that co-locate exact training neighbors. It uses four
independent hash-seeded repetitions, each with its own router and postings.
Candidates are combined with a repetition-frequency rule. This offers several
chances to co-locate neighbors but replicates the complete learned structure.

BLISS-KMeans changes only the initialization: k-means assignments replace hash
seeds before the same training/reassignment process. It belongs to the
initialization study, not the final serving proposal.

### 3.5 LIRA

LIRA learns query-dependent partition selection and stores a local FLAT or
HNSW index inside each selected partition. Local results are unioned and then
globally exact-ranked in this implementation. The final artifacts distinguish:

- candidate coverage before global ranking; and
- globally exact-ranked Recall@k, which is the paper metric.

When IDs are unique, at least `k` results are returned, and the union is
globally exact-ranked, coverage of the exact top-k equals ranked Recall@k.
LIRA's quality is therefore not discounted. Its structural cost, candidate
union, reranking work, genuine batch-1/batch-256 throughput, and native-batched
throughput are reported under the same explicit contract as the other methods.

## 4. Final method identities

| Stable ID | Router and materialization | Final scoring path | Intended tradeoff |
|---|---|---|---|
| `LRIVF` | one semantic router; confidence-bounded postings; entropy probing | exact-score the full candidate union | smaller method-owned structure, greater exact work |
| `LRIVF+PQ` | same learned controls plus a deterministic memory-aware planner | packed residual-PQ prefix cascade, then exact rerank | additional PQ bytes, less full-depth scoring, higher throughput potential |
| `LRIVF+PQ-CodesOnly` | identical learned controls and packed-PQ cascade | terminal ADC top-k; no exact rerank | raw-vector-free serving with PQ ranking error |

The `M` means **memory-aware and multi-stage**. It does not claim that
LRIVF+PQ's method directory is smaller than LRIVF's. LRIVF stores no PQ
codes; LRIVF+PQ intentionally spends codebook/code bytes to reduce query work.
LRIVF needs raw vectors for candidate scoring and LRIVF+PQ for exact reranking. LRIVF+PQ-CodesOnly returns terminal ADC top-k from the same cascade and requires no raw-vector store.

Obsolete compressed wrappers and historical aliases are not accepted by the
factory. A misspelled or retired method fails instead of silently executing a
different pipeline.

### 4.1 Running example used beside the equations

The same hand-computable state follows every stage below. Toy values differ
from production defaults where noted.

| Symbol | Toy value | Meaning |
|---|---:|---|
| `N` | 10 | corpus points `a,...,j` |
| `d` | 8 | vector dimensions |
| `B` | 4 | buckets |
| `K` | 2 | exact neighbors per supervision row (production 100) |
| hidden width | 3 | toy MLP width (production 512) |
| `tau` | 0.75 | write-time confidence threshold |
| `r_max` | 3 | maximum posting assignments |
| `m_base,lambda,m_max` | `1,2,5` | toy probe controller (balanced production `5,10,20`) |
| `M,b,M_prefix` | `2,2,1` | toy PQ (production uses planned `M<=96` and packed six-bit codes) |
| `f_lo,f_hi` | `0.30,0.88` | keep interval |
| `N_min` | 2 | toy pruning floor (production 256) |
| exact shortlist | 4 | toy rerank size (production 256) |
| output `k` | 3 | toy Recall@3 |

Every block labelled **Running example** consumes the state produced by the
preceding example block; it is not an independent illustration.

## 5. Shared build path, equation by equation

### 5.1 Full corpus and exact-neighbor supervision

All `N` corpus vectors are indexed. The learned supervision subset contains

```text
N_s = min(N, 10^6)                                               (5)
```

uniformly sampled points, using the recorded run seed. For each supervision
point `x_i`, exact self-search produces

```text
G(i) = arg top-K smallest_{j in S, j != i} D(x_i, x_j), K=100.   (6)
```

Self-neighbors are explicitly excluded. `G(i)` is computed within the sampled
supervision set; evaluation ground truth is the exact top-100 in the full
indexed corpus. Thus Deep1M indexes 9.99 million points even though router
supervision is capped at one million.

**Running example.** Here `N=10`, so Equation (5) selects all ten points for
supervision. With toy `K=2`, exact self-search excludes each point itself and,
for the first five rows, produces the neighbor sets shown beside Equation (7)
below. The remaining five corpus points still belong to the indexed corpus;
the shortened table is only for hand calculation.

### 5.2 Semantic IVF initialization

K-means first supplies centroids and Equation (4)'s geometric assignments.
These assignments are a stable spatial prior, not the final router target.

Given current learned assignment `a_j`, the desired bucket relevance for
training point `i` is

```text
y_{i,b} = 1[there exists j in G(i) such that a_j = b].           (7)
```

Equation (7) is multi-label: several buckets can contain exact neighbors. The
router is therefore trained to answer “which buckets contain useful
neighbors?”, not “which one centroid is closest?”

**Running example.** Suppose Equation (4) gives the current assignments below.
Equation (7) maps each exact-neighbor set through those assignments and marks
every bucket containing at least one true neighbor.

| Point | Current bucket | Exact neighbors `G(i)` | Neighbor buckets | `y_i=[b0,b1,b2,b3]` |
|---|---:|---|---|---|
| `x1` | 0 | `{x2,x3}` | `{0,2}` | `[1,0,1,0]` |
| `x2` | 0 | `{x1,x4}` | `{0,1}` | `[1,1,0,0]` |
| `x3` | 2 | `{x1,x5}` | `{0,3}` | `[1,0,0,1]` |
| `x4` | 1 | `{x2,x5}` | `{0,3}` | `[1,0,0,1]` |
| `x5` | 3 | `{x3,x4}` | `{2,1}` | `[0,1,1,0]` |

For `x1`, a nearest-centroid class label would mark only bucket 0 and miss
neighbor `x3` in bucket 2; the multi-label target marks both.

### 5.3 Router forward pass

The one-hidden-layer MLP is

```text
h_i = ReLU(x_i W_1 + b_1),                                      (8)
z_i = h_i W_2 + b_2,                                            (9)
```

where `z_i in R^B` contains one logit per bucket. Training uses independent
sigmoid terms because relevance is multi-label:

```text
s_{i,b} = sigmoid(z_{i,b}) = 1 / (1 + exp(-z_{i,b})),           (10)

L_BCE = -(1/(|S|B)) sum_i sum_b
        [y_{i,b} log s_{i,b} + (1-y_{i,b}) log(1-s_{i,b})].     (11)
```

Adam minimizes Equation (11). The paper configuration uses hidden width 512,
20 epochs, batch size 1024, and learning rate `10^-3`.

**Running example.** Let the toy MLP produce

```text
z(x1) = [2.0, 0.5, 1.0, -1.0],
sigmoid(z) = [0.8808, 0.6225, 0.7311, 0.2689].
```

For target `[1,0,1,0]`, Equation (11)'s four terms are

```text
-log(.8808)=.1269,  -log(1-.6225)=.9741,
-log(.7311)=.3133,  -log(1-.2689)=.3133,
L(x1)=(.1269+.9741+.3133+.3133)/4=.4319.
```

This makes the role of BCE concrete: bucket 1 is penalized despite having a
positive-looking logit because it contains no listed neighbor for this row.

### 5.4 Periodic load-aware reassignment

Every `T=5` epochs, each supervision point takes its top `K_r=2` predicted
buckets:

```text
P_i = TopK_r(z_i).                                               (12)
```

Processing points in deterministic order, the new assignment is the least
loaded member of that predicted set under the running loads of the newly
rebuilt assignment:

```text
a_i <- arg min_{b in P_i} n_b,                                  (13)
n_{a_i} <- n_{a_i} + 1.                                         (14)
```

The updated assignments regenerate Equation (7)'s neighbor-bucket targets for
subsequent epochs. This couples retrieval relevance to balanced
materialization. Logged assignment movement and bucket statistics make the
co-adaptation auditable.

**Running example.** The two largest logits of `x1` are buckets `[0,2]`. If
the newly rebuilt loads before placing it are `n=[4,3,1,2]`, Equation (13)
chooses bucket 2 because `1<4`; Equation (14) then changes the running state to
`[4,3,2,2]`. The choice uses predicted relevance first and load only to break
the choice within that relevant set.

### 5.5 Control softmax and write-time confidence

BCE trains the logits, but serving needs an ordered, normalized control score:

```text
p_b(x) = exp(z_b(x)) / sum_{t=1}^B exp(z_t(x)),                 (15)
c(x)   = max_b p_b(x).                                          (16)
```

`p_b` is a ranking/control distribution, not a claim that BCE produced a
calibrated categorical posterior.

Let `b_1,...,b_B` order the router logits from largest to smallest. The final
posting set is

```text
A(x) = {b_1},                         if c(x) >= tau,
A(x) = {b_1,...,b_rmax},              if c(x) <  tau,            (17)
```

with `tau=0.75` and `r_max=3`. The storage expansion is explicitly bounded:

```text
1 <= |A(x)| <= 3.                                               (18)
```

This is selective multi-assignment, not three independent indexes. The
no-multi-assignment ablation changes Equation (17) to `A(x)={b_1}` while
reusing the same trained router checkpoint.

**Running example.** Softmax over the same `x1` logits gives

```text
p(x1)=[.6095,.1360,.2242,.0303],  order=[0,2,1,3],
c(x1)=.6095 < tau=.75.
```

Equation (17) therefore materializes `x1` in `{0,2,1}`. A point with
`c>=.75` is written once. If exactly one of the ten toy points is uncertain and
receives two additional postings, the corpus stores 12 posting IDs while
Equation (18) still guarantees no point appears more than three times.

The same state makes the shared structure accounting concrete. Ignoring file
headers and alignment, toy hidden width `H=3` gives

```text
router = 4(dH+H+HB+B) = 4(8*3+3+3*4+4) = 172 bytes,
centroids = 4Bd = 4*4*8 = 128 bytes,
postings = 4(12)+8(B+1) = 48+40 = 88 bytes.
```

The toy LRIVF method-owned core is therefore `172+128+88=388` bytes before
the external vector corpus is counted.

## 6. LRIVF query path

### 6.1 Entropy-controlled probe count

For query logits `z(q)`, Equation (15) gives `p_b(q)`. Entropy and normalized
entropy are

```text
H(q)     = -sum_b p_b(q) log p_b(q),                            (19)
H_hat(q) = H(q) / log B.                                        (20)
```

The controller maps dispersion to a bounded probe count:

```text
m_raw(q) = floor[m_base + lambda(exp(H_hat(q)) - 1)],           (21)
m(q)     = clip(m_raw(q), m_base, m_max).                       (22)
```

The balanced defaults are `m_base=5`, `lambda=10`, and `m_max=20`. The final
campaign serves three query-only schedules on the same trained index:

| Schedule | `m_base` | `lambda` | `m_max` | reachable analytical ceiling |
|---|---:|---:|---:|---:|
| economy | 3 | 5 | 11 | 11.59 |
| balanced | 5 | 10 | 20 | 22.18 |
| recall-oriented | 8 | 15 | 30 | 33.77 |

Because each cap lies below its schedule's ceiling, every knob can affect an
executed query. The sweep changes serving policy only; router weights,
centroids, postings, and PQ artifacts are shared.
Since `0 <= H_hat <= 1`,

```text
m_raw(q) <= m_base + lambda(e-1) = 5 + 10(1.718...) = 22.18.   (23)
```

The cap at 20 can therefore bind. Entropy is used as a monotone dispersion
signal: flatter bucket rankings receive no less probing than sharper rankings.

**Running example.** For query logits `z(q)=[2.0,1.5,0.5,-0.5]`,

```text
p(q)=[.5231,.3173,.1167,.0429],
H(q)=1.0891,  H_hat(q)=1.0891/log(4)=.7856.
```

Substituting the toy controller `(m_base,lambda,m_max)=(1,2,5)` into Equations
(21)–(22) gives

```text
m_raw=floor[1+2(exp(.7856)-1)]=floor(3.390...)=3,
m(q)=clip(3,1,5)=3.
```

The router order is `[0,1,2,3]`, so this query opens buckets 0, 1, and 2.

### 6.2 Candidate union

Let `Top_m(z(q))` be the selected buckets. The unique candidate IDs are

```text
C(q) = union_{b in Top_m(z(q))} L_b.                            (24)
```

Duplicate point IDs caused by Equation (17) are removed. Single-backbone
methods retain the complete union; they do not apply BLISS's repeated-index
frequency buffer.

**Running example.** Let the postings at this point be:

| Bucket | Stored IDs |
|---:|---|
| 0 | `{a,b,c,d}` |
| 1 | `{c,e,f}` |
| 2 | `{b,g,h,i}` |
| 3 (not probed) | `{j}` |

Equations (17)–(18) explain duplicates such as `b` and `c`; Equation (24)
removes them:

```text
C(q)={a,b,c,d,e,f,g,h,i},  |C(q)|=9.
```

### 6.3 Exact scoring and output

LRIVF evaluates every `x in C(q)` using the dataset's exact distance:

```text
R_k^A(q) = arg top-k smallest_{x in C(q)} D(q,x).               (25)
```

The native C++ batch kernel performs candidate collection, deduplication, exact
scoring, and ranking. One top-100 output supplies Recall@1, Recall@10, and
Recall@100. For LRIVF,

```text
raw_candidates(q) = |C(q)|,
W_eq^A(q)          = |C(q)|.                                   (26)
```

**Running example.** The full-corpus exact distances are:

| ID | `a` | `j` | `b` | `c` | `g` | `e` | `h` | `d` | `f` | `i` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D(q,x)` | .12 | .15 | .18 | .22 | .27 | .31 | .48 | .60 | .75 | .90 |

The exact top-3 is `{a,j,b}`, but `j` is absent because bucket 3 was not
probed. Exact-ranking the nine candidates returns `{a,b,c}`; Equations
(2) and (26) become

```text
Recall@3=|{a,b,c} intersect {a,j,b}|/3=2/3=.6667,
W_eq^A=|C(q)|=9.
```

## 7. LRIVF+PQ build path

LRIVF+PQ first completes Sections 5.1–5.5. It then builds a deterministic,
residual-PQ scoring representation; there is no second MLP.

### 7.1 Memory-aware subquantizer selection

For candidate subquantizer count `M`, padded dimension and block width are

```text
d_pad(M) = M ceil(d/M),
d_sub(M) = d_pad(M)/M.                                          (27)
```

With `b` bits per code, one packed code uses

```text
bytes_code(M,b) = ceil(Mb/8),                                   (28)
S_codes(M,b)    = N ceil(Mb/8),                                 (29)
S_book(M,b)     = 4 M 2^b d_sub(M) bytes.                       (30)
```

The production method uses `b=6`. Let `M_auto` be the largest divisor of `d`
not exceeding `floor(d/4)`, which targets roughly four dimensions per block.
The planner augments a fixed candidate set with `M_auto`, then keeps only
candidates satisfying

```text
M <= max(M_auto,16).                                             (31)
```

From that dimension-compatible set it selects the largest `M` satisfying the
configured cap (`M<=96`) and any explicit PQ-memory budget:

```text
M* = max {M in M_candidates : M<=96 and
                            S_codes(M,6)+S_book(M,6)<=S_budget}. (32)
```

With no explicit budget, the cap remains the constraint. This policy is
dimension- and corpus-size-aware, deterministic, and recorded in
`planner_choices.json`.

**Running example.** To keep the arithmetic hand-sized, the toy representation
instantiates Equations (27)–(30) with `d=8`, `M=2`, and `b=2`; production uses
the candidate policy in Equations (31)–(32):

```text
d_pad=2 ceil(8/2)=8,  d_sub=8/2=4,
bytes_code=ceil(2*2/8)=1 byte,
S_codes=10*1=10 bytes,
S_book=4*2*2^2*4=128 bytes.
```

The production planner follows the same accounting at larger `M` and `b=6`;
the choice is therefore traceable to corpus size, dimension, code bytes, and
codebook bytes rather than an unexplained model output.

### 7.2 Training diagnostics

The build records, rather than hides, three router/index diagnostics:

```text
E = mean_i H_hat(x_i),                                          (33)
U = mean_i 1[a_i^(final) != a_i^(initial)],                     (34)
I = clip(((max_b n_b / mean_b n_b)-1)/3, 0, 1),                (35)
D_train = clip(0.50E + 0.30U + 0.20I, 0, 1).                   (36)
```

`D_train` describes the learned partitioning regime. It is emitted for
analysis; the current planner does not perform a held-out recall sweep or use a
second learned selector.

**Running example.** If the toy build records `E=.40`, `U=.20`, and `I=.10`,
Equation (36) emits `D_train=.50(.40)+.30(.20)+.20(.10)=.28`. This describes
the learned partitioning regime but does not alter the subsequent toy query.

### 7.3 Residual PQ

Each point keeps its geometric IVF list ID `g(i)` from Equation (4), even when
the learned router materializes its point ID in other posting lists. The
residual is

```text
r_i = x_i - c_{g(i)}.                                           (37)
```

After padding, `r_i` is split into `M*` subvectors. For codebook centroid
`e_{j,l}` in subquantizer `j`, the stored code is

```text
u_{i,j} = arg min_{l in {0,...,2^b-1}} ||r_i^(j)-e_{j,l}||^2.  (38)
```

The `M*b` bits are stored in a packed byte stream, including true sub-byte
packing for six-bit codes.

**Running example.** Each residual is split into two four-dimensional blocks.
Equation (38) replaces each block by one two-bit centroid ID, so both IDs fit
in the single packed byte computed above. The geometric list ID remains
separate because Equation (45) needs its IVF centroid.

### 7.4 Prefix and reconstruction diagnostics

The prefix length is

```text
M_prefix = min(M*, 32, max(8, floor(M*/2))).                    (39)
```

For small `M*`, the implementation also clamps the result to at least one and
at most `M*`. PQ reconstruction diagnostics use

```text
delta = mean_i ||r_i-rhat_i||^2 / mean_i ||r_i||^2,             (40)
rho   = M_prefix/M*,                                            (41)
A_train = clip(0.35 delta + 0.65(1-rho), 0, 1).                (42)
```

The build-derived safe keep interval begins at `[0.30,0.88]` and becomes

```text
f_lo = min(0.55, max(0.30, 0.30 + 0.15 A_train)),              (43)
f_hi = min(0.95, max(0.88, 0.82 + 0.12 A_train)).              (44)
```

Equations (40)–(44) adapt filtering bounds using artifacts already produced by
PQ training. They require no held-out retrieval run.

**Running example.** With toy `M=2`, Equation (39)'s implementation clamp gives
`M_prefix=1`. If `delta=.20`, then `rho=.50` and
`A_train=.35(.20)+.65(.50)=.395`. The example keeps the declared hand-sized
interval `[f_lo,f_hi]=[.30,.88]` for the query calculations below.

At this point LRIVF+PQ's additional toy PQ core is fully accountable:

```text
packed codes=10 bytes, codebook=128 bytes,
geometric IDs=4N=40 bytes, dimension permutation=4d_pad=32 bytes,
additional PQ core=210 bytes.
```

Its method-owned toy total is `388+210=598` bytes.

## 8. LRIVF+PQ query cascade

### 8.1 Shared routing and candidate collection

LRIVF+PQ uses Equations (19)–(24), including the same default probe schedule
and complete deduplicated candidate union as LRIVF.

**Running example.** LRIVF+PQ therefore begins with the same three probed
buckets and the same nine IDs `C(q)={a,b,c,d,e,f,g,h,i}`. Any later reduction
comes from the scoring cascade, not a different router or hidden truncation.

### 8.2 Residual ADC table

For L2, a candidate whose geometric list is `l=g(i)` uses query residual
`q-c_l`. The ADC table is

```text
T_{l,j,u} = ||(q-c_l)^(j) - e_{j,u}||^2.                        (45)
```

The C++ kernel computes one table per unique geometric list represented in the
candidate union. Algebraically it uses

```text
T_{l,j,u} = ||(q-c_l)^(j)||^2
          + (||e_{j,u}||^2 + 2 c_l^(j) dot e_{j,u})
          - 2 q^(j) dot e_{j,u},                               (46)
```

so the middle term can be precomputed index-side and the final query/codebook
term is computed once per query. Cosine datasets are normalized before this
residual construction.

**Running example.** The nine candidates retain their geometric list IDs even
when selective multi-assignment exposed them through another posting. The
kernel builds one two-block ADC table for each geometric list represented in
the union; each packed code selects one entry per block.

### 8.3 Prefix scoring and observed ambiguity

Every candidate receives only the first `M_prefix` lookups:

```text
s_prefix(i|q) = sum_{j=1}^{M_prefix} T_{g(i),j,u_{i,j}}.        (47)
```

Let `p05`, `p50`, and `p95` be the corresponding score percentiles. Query-time
prefix ambiguity is

```text
A_q = clip(1 - (p50-p05)/(p95-p05), 0, 1).                     (48)
```

A dense best-score region has large `A_q` and is harder to prune. A flat
denominator maps to `A_q=1`; fewer than eight candidates maps to `A_q=0.5`.

**Running example.** The first-block scores are

| Candidate | `a` | `c` | `b` | `g` | `e` | `h` | `d` | `f` | `i` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s_prefix` | .10 | .13 | .15 | .18 | .20 | .40 | .55 | .70 | .80 |

The implementation's percentile indices give `p05=.10`, `p50=.20`, and
`p95=.70`, so Equation (48) yields

```text
A_q=1-(.20-.10)/(.70-.10)=.8333.
```

### 8.4 Multi-signal keep fraction

Router difficulty combines normalized entropy and realized probe expansion:

```text
P_q = (m(q)-m_base)/(m_max-m_base),                              (49)
R_q = clip(max(H_hat(q), P_q), 0, 1).                           (50)
```

Prefix ambiguity can only raise, never lower, this difficulty:

```text
D_q = clip(max[R_q, 0.70R_q + 0.30A_q + 0.15R_qA_q], 0, 1),   (51)
f(q) = f_lo + (f_hi-f_lo)D_q.                                  (52)
```

The retained count is

```text
N_keep(q) = min(N_before,
                max[N_min, k, round(N_before f(q))]),           (53)
```

where `N_before=|C(q)|` and production `N_min=256`. The smallest prefix scores
survive. Thus a query with a sharp router and well-separated prefix can retain
less, while ambiguity in either signal protects more candidates.

**Running example.** The probe expansion and router difficulty are

```text
P_q=(3-1)/(5-1)=.5,
R_q=max(.7856,.5)=.7856.
```

Equations (51)–(53) then give

```text
D_q=max[.7856,.70(.7856)+.30(.8333)+.15(.7856)(.8333)]=.8981,
f(q)=.30+(.88-.30)(.8981)=.8209,
N_keep=max[2,3,round(9(.8209))]=7.
```

The two largest prefix scores, belonging to `f` and `i`, are removed.

### 8.5 Resume ADC, shortlist, and exact rerank

Survivors continue from their existing partial sums:

```text
s_ADC(i|q) = s_prefix(i|q)
           + sum_{j=M_prefix+1}^{M*} T_{g(i),j,u_{i,j}}.        (54)
```

The prefix is not recomputed. The ADC shortlist size is

```text
N_exact(q) = min(N_keep(q), max(k,256)).                         (55)
```

The smallest ADC scores form `S(q)`, and the final result is

```text
R_k^M(q) = arg top-k smallest_{i in S(q)} D(q,x_i).             (56)
```

Collection, packed-code decoding, prefix ADC, filtering, resumed ADC, and
exact reranking execute in one batched, GIL-free C++ call. If the native module
is absent, serving fails immediately; no Python or Cython fallback may produce
paper results.

**Running example.** Resuming from the existing prefix sums orders the seven
survivors as

```text
a(.11), b(.17), c(.21), g(.24), e(.29), h(.47), d(.58).
```

The four-item ADC shortlist is `{a,b,c,g}`. Exact reranking returns `{a,b,c}`,
so LRIVF+PQ also obtains Recall@3 `=2/3`, but exact-scores four points rather
than LRIVF's nine.

### 8.6 Comparable work proxy

Raw LRIVF+PQ candidates count survivors receiving resumed ADC, while LRIVF
candidates receive full exact distances. The analytical distance-scoring-
equivalent proxy is therefore

```text
W_eq^M(q) = N_exact(q)
          + N_before(q) M_prefix/d
          + N_keep(q) [M*-M_prefix]/d.                          (57)
```

The final term charges survivors only for the remaining PQ blocks. Equation
(57) is not FLOPs: it excludes router inference, table construction, gathering,
selection, sorting, cache effects, and memory traffic. It must be paired with
measured QPS and stage timings.

**Running example.** Here `N_before=9`, `N_keep=7`, `N_exact=4`, `M=2`,
`M_prefix=1`, and `d=8`. Equation (57) becomes

```text
W_eq^M=4+9(1/8)+7((2-1)/8)=4+1.125+.875=6.0.
```

| Method | Recall@3 | Prefix-scored | Resumed ADC | Exact-scored | `W_eq` |
|---|---:|---:|---:|---:|---:|
| LRIVF | .6667 | 0 | 0 | 9 | 9.0 |
| LRIVF+PQ | .6667 | 9 | 7 | 4 | 6.0 |

This proxy describes scoring depth, not latency. The campaign separately
measures `QPS=Q/t_total`; for example, 1,000 queries in `.40 s` give 2,500 QPS
and `.40 ms/query`. Measured batch-1 and batch-256 timings remain authoritative.

## 9. Causal LRIVF+PQ ablations

Every ablation reuses byte-identical full-method router weights, IVF centroids,
and training assignments for the same dataset and seed. Only the named
mechanism changes.

| Stable ID | Intervention | Equations changed |
|---|---|---|
| `LRIVF+PQ-NoMultiAssign` | force one posting per point | Equation (17) becomes `A(x)={b_1}` |
| `LRIVF+PQ-FixedProbe` | use a frozen rounded mean from the prior balanced schedule | replace Equations (19)–(22) with fixed `m` |
| `LRIVF+PQ-NoCascade` | full ADC over the gathered union | remove Equations (47)–(53); use Equation (54) from block 1 for all candidates |
| `LRIVF+PQ-StandardCodes` | fixed `M=16`, 8-bit codes | replace planner Equations (27)–(44) with the fixed representation |

The fixed depths are GloVe 9 and SIFT/GIST/Deep1M 7. The fixed depth is written
consistently to `probe_depth`, `m_base`, and `m_max`. Checkpoint lineage and
configuration-difference tests prevent an ablation from accidentally changing
training, assignments, or an unrelated serving setting.

## 10. Measurement and storage contract

The campaign keeps the following quantities separate:

1. `avg_computations`: raw candidate meaning declared by
   `avg_computations_mode`.
2. `distance_scoring_equivalent_work`: Equation (57)'s analytical proxy.
3. `qps_batch_1` and `qps_batch_256`: median throughput after identical
   full-path warm-up under explicit batch contracts.
4. `cpu_time_ms_per_query_batch_256`: end-to-end process CPU cost.
5. `serialized_artifacts_mb`: method-owned files.
6. `external_vector_payload_mb`: raw vectors needed but not serialized inside
   the method directory.
7. `total_serving_payload_mb`: deterministic sum of serialized and external payload.
8. `canonical_vector_payload_mb`: one `4Nd` float32 corpus.
9. `incremental_structure_mb`: total payload after subtracting that corpus only
   for methods whose serving contract requires it.
10. `rss_serving_mb`: isolated resident process memory after load.

IVFPQ has no external vector payload because it returns ADC-ranked results.
IVFPQ+R and LRIVF+PQ require that payload for exact shortlist reranking, and
LRIVF requires it to exact-score its candidate union.

**Running example.** One float32 copy of the toy corpus occupies

```text
S_vectors=4Nd=4*10*8=320 bytes.
```

Both proposed methods therefore add that external payload to their method-owned
totals: toy LRIVF serves `388+320=708` bytes and toy LRIVF+PQ serves
`598+320=918` bytes under this header-free illustration. Production values use
serialized manifests and isolated RSS, not these hand-counted approximations.

## 11. Native and Python responsibilities

The online data plane is C++: candidate collection, deduplication, exact
ranking, packed-code decoding, prefix ADC, filtering, resumed ADC, and rerank.
The query loop is batched and GIL-free.

Python is the offline control plane for dataset preparation, TensorFlow router
training, experiment orchestration, provenance, validation, tables, and plots.
This is intentional. These tasks favor inspectability and ecosystem support;
they do not sit on the serving latency path.

## 12. Reproducibility and semantic-drift safeguards

- One registry owns method IDs, labels, roles, order, colors, and serving modes.
- `pipeline/plan.py` owns the cell matrix, and `make` runs it (see `docs/RUNBOOK.md`).
- Cell identity hashes dataset fingerprint, resolved config, seed, Git state,
  study, and operating point.
- Resume requires matching hashes, required artifacts, and `RUN_DONE.json`.
- Every run emits config, training/build metrics, index manifest, timing,
  candidate budget, and query-level diagnostics where applicable.
- Every figure has PDF, PNG, and source CSV; every table has CSV and TeX.
- Export-only reconstruction reuses empirical measurements and emits
  deterministic PDFs.
- `CAMPAIGN_DONE.json` appears only after strict matrix and artifact validation.

The authoritative metric details are in [`MEASUREMENTS.md`](MEASUREMENTS.md),
and the canonical commands are in the root [`README.md`](../README.md).
