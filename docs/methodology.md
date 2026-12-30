# RainForge: Methodology and Working Principles of a Retrieval-Augmented Stochastic Precipitation Generator

> **Scope of this document.** This is the detailed algorithm description of the
> RainForge generator (event extraction, typing, semi-Markov sequencing, analog
> retrieval, instantiation, evaluation). It was last revised before the v1.0
> event-sequencing conventions were frozen. RainForge v1.0 changes six
> conventions of the sequencing step (fitted dry-gap definition, the period that
> keys the gap distribution, the pairs counted by the transition matrices, the
> period of a pair, empty transition rows, and the order in which the type and
> the gap are drawn); they are described in the manuscript and listed, with
> their v1.0 and legacy values, under "sequencing options" in
> `python scripts/ensemble_eval.py --help`. The default duration mapping of the
> experimental upper-tail rule is `native` in v1.0. Where this document and the
> code defaults differ, the manuscript and the code are authoritative.

This document describes, in detail and in formal terms, the scientific principles
and algorithms underlying **RainForge**, a stochastic precipitation generator that
synthesizes spatially distributed, hourly rainfall sequences from a historical
observation record. It is intended as a reference for the *Methods* section of a
research paper. Every step below corresponds to a concrete component of the
`rainforge_core` library; module paths are given in italics for traceability.

---

## 1. Overview and design rationale

### 1.1 Problem statement

Let a historical precipitation record be a discrete space–time field

$$
R(t, y, x), \qquad t = 1,\dots,T,\quad (y,x)\in\mathcal{G},
$$

where $t$ indexes hourly time steps, $\mathcal{G}$ is a regular spatial grid of
$N_\text{cell} = N_y \times N_x$ cells, and $R \ge 0$ is the precipitation rate
(e.g. mm h⁻¹). The goal of a stochastic precipitation generator is to draw
synthetic realizations

$$
\tilde{R}(t, y, x), \qquad t = 1,\dots,T',
$$

over an arbitrary target window $[\,t_0', t_1'\,]$ that are statistically
consistent with the observed record — i.e. they reproduce the marginal intensity
distribution, the temporal persistence (wet/dry spells, autocorrelation), the
seasonal cycle, the event-scale statistics (duration, volume), and the spatial
covariance structure — while not being mere copies of the observations.

### 1.2 Core idea: event abstraction + semi-Markov sequencing + analog retrieval

RainForge decomposes the generation problem into a **two-level hierarchy** that
separates *when it rains* from *what the rain field looks like*:

1. **Macro level — event sequence.** The continuous record is abstracted into a
   discrete sequence of *precipitation events* separated by *dry gaps*. Each event
   is reduced to a small feature vector and assigned a categorical **type** (a
   "state"). The temporal grammar of these states — which type follows which, how
   long each lasts, how long the dry gap before it is — is modelled by a
   **semi-Markov chain**. Sampling this chain produces a synthetic *event
   skeleton*: an ordered list of typed events with prescribed durations and
   inter-event gaps, laid out on the target timeline.

2. **Micro level — field instantiation by analog retrieval.** Each synthetic
   event in the skeleton is a *token* described only by its type and target
   features. The actual space–time rainfall field is not generated parametrically;
   instead, it is **retrieved** from a library of real historical event slices by
   nearest-neighbour matching in feature space, then lightly **transformed**
   (time-stretched and intensity-rescaled) to match the requested target. The
   transformed fields are **stitched** onto the timeline, with dry gaps filled by
   zeros, to produce a continuous synthetic cube.

This *retrieval-augmented* (or *resampling / analog*) design is the central
methodological contribution. Its advantages are:

- **Physical realism of fields is preserved for free.** Because every wet field
  is a real observed field (only mildly rescaled), the internal spatial texture,
  cell-to-cell correlation, and sub-event temporal evolution are physically
  plausible by construction — there is no need to specify a parametric spatial
  covariance model or a storm-shape model.
- **Stochastic variability and recombination.** Novelty comes from the
  semi-Markov recombination of event *order*, *timing*, and *type frequency*,
  plus optional weighted-random selection among the top analogs, so the generator
  produces new sequences rather than replaying history.
- **Interpretability and modularity.** The event typing, the transition model,
  and the retrieval are all explicit and inspectable; each stage emits
  JSON-serializable summaries used by the application's frontend.

### 1.3 Pipeline at a glance

The end-to-end pipeline (verified by the integration test
*`tests/test_integration_e2e.py`*) consists of seven stages:

```
 (1) IO / Normalization        load + standardize the observation cube
 (2) Event extraction          segment continuous record into discrete events
 (3) State / type assignment   label each event with a categorical type
 (4) Semi-Markov fitting        learn transition, duration, gap distributions
 (5) Sequence sampling          draw a synthetic typed-event skeleton
 (6) Retrieval + instantiation  match each token to a real event, transform it
     + stitching                concatenate onto the target timeline
 (7) Evaluation                 compare obs vs. sim across multiple statistics
```

Stages (1)–(3) build a reusable **event library** and **catalog**; stages (4)–(6)
constitute the generative model; stage (7) is the validation framework.

---

## 2. Notation and the per-time-step summary

All downstream statistics derive from a **domain-level summary** computed once per
time step (*`events/summary.py`*). For each hour $t$ let $R_t(\cdot)$ denote the
spatial field. Define a per-cell *wet indicator* with intensity threshold
$\tau$ (default $\tau = 0.1$):

$$
w_t(y,x) = \mathbb{1}\!\left[\,R_t(y,x) > \tau\,\right].
$$

The summary of time step $t$ collects:

| Symbol | Definition | Meaning |
|---|---|---|
| $\bar R_t$ | $\frac{1}{N_\text{cell}}\sum_{y,x} R_t(y,x)$ | domain-mean intensity |
| $V_t$ | $\sum_{y,x} R_t(y,x)$ | domain total volume |
| $a_t$ | $\frac{1}{N_\text{cell}}\sum_{y,x} w_t(y,x)$ | wet-area fraction |
| $p_t$ | $\max_{y,x} R_t(y,x)$ | peak intensity |
| $(c^y_t, c^x_t)$ | intensity-weighted centroid of wet cells | storm location |

The centroid is computed only over wet cells, weighted by intensity:
$c^y_t = \big(\sum_{w_t=1} y\,R_t\big)\big/\big(\sum_{w_t=1} R_t\big)$, and
analogously for $c^x_t$. Means and sums use NaN-aware reductions so missing cells
are ignored.

A time step is declared **wet** when its wet-area fraction exceeds a
configurable fraction threshold $\phi$ (default $\phi = 0$, i.e. a single wet cell
suffices):

$$
W_t = \mathbb{1}\!\left[\, a_t > \phi \,\right].
$$

---

## 3. Stage 1 — Ingestion and normalization

*(`io/loader.py`, `io/normalize.py`)*

Observed data are read from netCDF (`.nc`/`.nc4`) or Zarr stores into an
`xarray.DataArray`. A user-supplied **dimension mapping** renames the source axes
(e.g. `lat`→`y`, `lon`→`x`, native time→`time`) to the canonical triple
`(time, y, x)`. Normalization enforces the following invariants, raising a
`ValidationError` otherwise:

- the array is exactly 3-D with dims `(time, y, x)`;
- the `time` coordinate is **strictly monotonically increasing** (duplicate
  timestamps are rejected);
- the variable is renamed to `precip` and an optional physical `units` attribute
  is attached.

This guarantees that all later stages operate on a single, well-defined data
contract. Hourly resolution is assumed throughout.

---

## 4. Stage 2 — Domain-level event extraction

*(`events/extraction.py`, `events/models.py`, `events/store.py`,
`events/labeling.py`)*

### 4.1 Segmentation with gap bridging

Given the binary wet/dry time series $\{W_t\}_{t=1}^{T}$, events are defined as
**maximal contiguous wet runs, after bridging short dry gaps**. The algorithm is
two-pass:

1. **Raw runs.** Identify every maximal run of consecutive $W_t = 1$ as an
   inclusive interval $[\,s_k, e_k\,]$.
2. **Gap bridging.** Two consecutive runs $[\,s_{k-1}, e_{k-1}\,]$ and
   $[\,s_k, e_k\,]$ separated by a dry gap of length
   $g = s_k - e_{k-1} - 1$ are **merged** into one event whenever
   $g \le g_\text{max}$ (default $g_\text{max} = 2$ h). This prevents a single
   meteorological storm with brief intra-storm lulls from being fragmented into
   many spurious micro-events.

### 4.2 Filtering

Each candidate event of duration $D = e - s + 1$ (hours) is retained only if it
passes two minimum-size filters:

$$
D \ge D_\text{min}, \qquad \sum_{t=s}^{e} V_t \;\ge\; V_\text{min},
$$

with defaults $D_\text{min} = 1$ h and $V_\text{min} = 0$. This removes
negligible drizzle events.

### 4.3 Event feature record

For every surviving event the generator computes a compact, interpretable
feature vector (the `EventRecord`), aggregating the per-time-step summaries over
$[s,e]$:

| Feature | Definition |
|---|---|
| `duration_hours` | $D = e - s + 1$ |
| `total_volume` | $\sum_{t=s}^{e} V_t$ |
| `peak_intensity` | $\max_{t\in[s,e]} p_t$ |
| `mean_intensity` | $\frac{1}{D}\sum_{t=s}^{e} \bar R_t$ |
| `wet_area_mean` | $\frac{1}{D}\sum_{t=s}^{e} a_t$ |
| `wet_area_max` | $\max_{t\in[s,e]} a_t$ |
| `start_hour`, `month`, `day_of_year` | calendar attributes of $s$ |
| `season` | meteorological season of the start month: DJF, MAM, JJA, SON |

The complete set of events forms the **event catalog** (`EventCatalog`), exported
as a tabular `DataFrame`. In parallel:

- **Event store** (*`events/store.py`*): the full 3-D space–time slice of each
  event, $R(t,y,x)$ for $t\in[s,e]$, is written to an individual Zarr store
  (`event_<id>.zarr`). This *library of real fields* is what the retrieval stage
  later draws from.
- **Per-time-step labels** (*`events/labeling.py`*): every hour of the record is
  tagged with its owning `event_id` (or `-1` / `"dry"`), giving a reversible map
  between the continuous record and the discrete catalog.

---

## 5. Stage 3 — Event typing (state definition)

*(`states/rules.py`, `states/cluster.py`, `states/models.py`)*

Each event is assigned a categorical **type** (the semi-Markov *state*). Two
interchangeable schemes are provided.

### 5.1 Rule-based binning (interpretable)

The label is a human-readable concatenation of the season and one-dimensional
bins of the principal features:

$$
\texttt{type} \;=\; \texttt{season}\;\Vert\;\texttt{int}b_I\;\Vert\;\texttt{dur}b_D\;[\,\Vert\;\texttt{area}b_A\,]
$$

where each bin index $b_\bullet$ is obtained by `pd.cut` with user-defined edges
(half-open intervals $(-\infty, e_1], (e_1, e_2], \dots, (e_n, \infty)$). Default
edges are: mean intensity $\{1.0, 5.0\}$, duration $\{6, 24\}$ h, optional wet
area. Example label: `JJA_int2_dur3`. This scheme yields physically meaningful,
self-describing states and gives the user direct control over the granularity of
the state space.

### 5.2 K-means clustering (data-driven)

Alternatively, a feature matrix is built from
$\{$`duration_hours`, `mean_intensity`, `peak_intensity`, `total_volume`,
`wet_area_mean`$\}$, **z-score standardized** per feature, and partitioned with
K-means (default $K=6$ clusters, `n_init = 10`, fixed `random_state = 42` for
reproducibility). Cluster centroids are inverse-transformed back to physical units
and exported (with member counts) for interpretation. This scheme discovers
natural event regimes without manual thresholds.

The choice of scheme is a trade-off between interpretability (rule-based) and
adaptivity (clustering); both produce a `event_type` column consumed identically
downstream.

---

## 6. Stage 4 — Semi-Markov sequence model

*(`models/fit.py`, `models/types.py`, `models/config.py`)*

The typed event catalog is modelled as a **semi-Markov chain**: a Markov chain
over event types, augmented with *state-dependent holding times* (event
durations) and *state-dependent dry gaps*. Unlike an ordinary Markov chain, the
time spent in each state is an explicit random variable drawn from an empirical
distribution rather than implied by a geometric self-transition. Let
$\mathcal{S} = \{s_1,\dots,s_M\}$ be the sorted set of distinct event types.

### 6.1 Transition matrix

Consecutive events (ordered by start time) define first-order transitions. The
maximum-likelihood transition matrix is the row-normalized count matrix:

$$
P_{ij} = \frac{n_{ij}}{\sum_{j'} n_{ij'}}, \qquad
n_{ij} = \#\{\,k : \texttt{type}_k = s_i,\ \texttt{type}_{k+1} = s_j\,\}.
$$

Empty rows (a state never observed as a predecessor) fall back to the **uniform**
distribution $P_{ij} = 1/M$. Optionally (`condition_on = "month"`) a **separate
transition matrix is fitted per calendar month** to capture seasonal changes in
storm sequencing; months with fewer than two events fall back to uniform, and an
unconditional `"all"` matrix is always retained as a global fallback.

### 6.2 Initial-state distribution

The starting state is drawn from the marginal type frequencies:

$$
\pi_i = \frac{\#\{k : \texttt{type}_k = s_i\}}{\sum_{i'}\#\{k : \texttt{type}_k = s_{i'}\}}.
$$

### 6.3 Holding-time (duration) distributions

For each state $s_i$, the set of observed event durations is stored as an
**empirical distribution** $\hat F^{\text{dur}}_i$ — i.e. the raw sample of
durations, resampled with replacement at generation time. No parametric family
(gamma, log-normal, …) is imposed; the empirical resampling reproduces the
observed duration distribution exactly in the limit of many draws.

### 6.4 Dry-gap distributions

The dry gap preceding event $k$ is

$$
G_k = \frac{(\text{start}_k - \text{end}_{k-1})}{1\,\text{h}},
$$

clipped at zero to absorb the small negative gaps that gap-bridging can induce.
Two modes are supported:

- **per-type** (default): a separate empirical gap distribution is keyed by the
  *preceding* event's type (with a global fallback when a type has no observed
  gaps);
- **global**: a single empirical gap distribution pooled over all events.

### 6.5 Intensity and diurnal-onset distributions

To control the synthetic *intensity* (and hence event volume) and to reproduce
the *diurnal cycle*, two further per-type empirical distributions are fitted when
the corresponding catalog columns are present:

- **Mean-intensity distribution** $\hat F^{\text{int}}_i$ — the observed
  `mean_intensity` values of all events of type $s_i$. At generation time each
  event is rescaled to a value drawn from this distribution, so that synthetic
  event volume $\approx$ (sampled intensity) $\times$ (sampled duration) follows
  the empirical joint rather than drifting with temporal stretching (see §8.4).
- **Start-hour distribution** $\hat F^{\text{hod}}_i$ — the observed hour-of-day
  (0–23) of event onsets of type $s_i$, with a pooled global fallback. This
  carries the diurnal occurrence cycle, which a gap-only sampler cannot represent
  and which shows up as the 24-hour peak of the observed autocorrelation.

The fitted model (`SemiMarkovModel`) bundles
$\{\mathcal{S}, \{P^{(m)}\}, \{\hat F^{\text{dur}}_i\}, \{\hat F^{\text{gap}}\}, \{\hat F^{\text{int}}_i\}, \{\hat F^{\text{hod}}_i\}, \pi\}$
and is fully serializable to JSON (raw samples included), so a trained model can be
saved and later reloaded to resume sampling without re-fitting. A minimum event
count (default 3) guards against fitting on too little data. The intensity and
start-hour components degrade gracefully to no-ops when their columns are absent.

---

## 7. Stage 5 — Synthetic event-sequence sampling

*(`models/sample.py`)*

Given a fitted model and a target window $[\,t_0', t_1'\,]$, a synthetic typed-event
skeleton is generated by a seeded pseudo-random walk (NumPy `default_rng(seed)`
for full reproducibility):

> **Algorithm — Sample event sequence**
> 1. Draw the initial state $s \sim \pi$. Set cursor $c \leftarrow t_0'$, $k \leftarrow 0$.
> 2. **While** $c < t_1'$:
>    1. **Gap.** If $k > 0$, draw $g \sim \hat F^{\text{gap}}(\,\cdot\mid s_{k-1})$
>       (keyed by the *preceding* event's type, consistent with fitting),
>       $g \leftarrow \max(g, 0)$; set $c_g \leftarrow c$, $c \leftarrow c + g$.
>    2. **Diurnal onset.** If diurnal conditioning is on, draw a target hour
>       $h \sim \hat F^{\text{hod}}_s$ and shift $c$ to the nearest time whose
>       hour-of-day equals $h$, never earlier than $c_g$ (forward/backward by the
>       smaller amount, preserving order and non-overlap). Recompute the realized
>       gap $g \leftarrow (c - c_g)$. If $c \ge t_1'$, stop.
>    3. **Duration.** Draw $d \sim \hat F^{\text{dur}}_s$, $d \leftarrow \max(d, 1)$ h.
>    4. **Intensity.** If available, draw a target mean intensity
>       $\bar R^* \sim \hat F^{\text{int}}_s$ (used later in §8.4).
>    5. **Emit** event $k$: type $s$, start $c$, end $c + d$, recording $d$, $g$
>       and $\bar R^*$.
>    6. Advance $c \leftarrow c + d$, $k \leftarrow k + 1$.
>    7. **Transition.** Select the transition matrix $P^{(m)}$ (monthly if
>       conditioned, else `"all"`), take row $P_{s,\cdot}$ (uniform if degenerate),
>       and draw the next state $s \sim P_{s,\cdot}$.

The output is a table of synthetic events
$\{(\text{type}_k, \text{start}_k, \text{end}_k, d_k, g_k, \bar R^*_k)\}$ that
exactly tiles the requested window. At this point the events are **tokens**:
typed, timed, and tagged with a target intensity, but carrying no actual rainfall
field. Durations are emitted with hourly rounding so that, downstream, each event
occupies an integer number of grid time steps. The diurnal-onset step is the
mechanism by which the generator reproduces the observed 24-hour cycle; it is a
no-op when the model carries no start-hour distribution.

---

## 8. Stage 6 — Analog retrieval, instantiation, and stitching

This is the *retrieval-augmented* core: every token is turned into a real
rainfall field.

### 8.1 Retrieval index

*(`retrieval/index.py`, `retrieval/models.py`)*

A `RetrievalIndex` is precomputed once from the historical catalog. The retrieval
feature set (default
$\{$`duration_hours`, `total_volume`, `peak_intensity`, `mean_intensity`,
`wet_area_mean`$\}$) is **z-score standardized** using the catalog means
$\mu_f$ and standard deviations $\sigma_f$ (with $\sigma_f \!=\! 0$ guarded to 1).
Per-feature **weights** $w_f$ (default equal) are normalized to sum to one. The
standardized matrix and the $(\mu_f, \sigma_f, w_f)$ parameters are cached so that
query-time distance evaluation is a single vectorized operation.

### 8.2 Two-stage retrieval with cascading fallback

*(`retrieval/retrieve.py`)*

For each synthetic token, candidate historical events are found in two stages:

**Stage 1 — discrete filtering.** A boolean candidate mask is built from
constraints that must match *exactly* or *within a window*:

- **event type**: exact match (optional);
- **month**: within $\pm$`month_window` using **circular** month distance,
  $\mathrm{dist}(a,b) = \min(|a-b|,\ 12 - |a-b|)$, so December and January are
  one month apart;
- **duration**: within $\pm$`duration_window` hours (optional).

**Stage 2 — continuous ranking.** Among the surviving candidates, similarity is
the **weighted standardized Euclidean distance** in feature space:

$$
\delta(\mathbf{x}, \mathbf{t}) \;=\;
\sqrt{\;\sum_{f} w_f \left(\frac{x_f - \mu_f}{\sigma_f} - \frac{t_f - \mu_f}{\sigma_f}\right)^2 \;}
$$

where $\mathbf{t}$ is the token's target feature vector and $\mathbf{x}$ a
candidate. The $k$ smallest distances are returned (partial-sort via
`argpartition`, then sorted), giving the **top-$k$ analogs**.

**Cascading fallback.** If strict filtering yields no candidate, the constraints
are progressively relaxed and the *fallback level* is recorded:

| Level | Constraints |
|---|---|
| 0 | all configured filters (type + month + duration) |
| 1 | widen month window to $\pm 3$, keep type, drop duration |
| 2 | drop type, keep month $\pm 3$ |
| 3 | no filters — rank the entire catalog by distance |

This guarantees that **every token is always instantiated**, even for rare
type/month combinations, while preferring the most specific match available. The
fallback level is surfaced as a quality/diagnostic flag.

### 8.3 Analog selection

*(`retrieval/select.py`)*

From the top-$k$ analogs a single event is chosen by one of two strategies:

- **`nearest`**: deterministically take rank 1 (the closest analog);
- **`weighted_random`**: sample stochastically with probability inversely
  proportional to distance,
  $\;p_j \propto 1/(\delta_j + \varepsilon)$ ($\varepsilon = 10^{-8}$).
  This injects controlled diversity so that repeated tokens of the same type do
  not always reuse the identical historical field, improving the variability of
  the generated ensemble.

### 8.3b Upper-tail rule: large tokens draw from a declustered pool

*(`retrieval/tail.py`, `generation/instantiator.py`)*

Under coupled attribute resampling (§6.5) a token carries the real attribute
tuple of one observed event, so its nearest analog is that event and the field
is reused verbatim. For ordinary storms that is the intended, highest-fidelity
behaviour. For the largest storms it means every synthetic extreme is one of a
handful of observed fields, and in a sparse arid library often the same one.
The tail rule changes only how *large* tokens are instantiated; the macro
layer is untouched.

1. **Magnitude and switch.** Each event carries $M$, its peak 24-h areal
   (domain-mean) accumulation (`peak24_areal`, computed at extraction from the
   same hourly domain means as every other feature). A token is *large* when
   $M > u$, with $u$ the POT threshold quantile of $M$ over the catalog
   (default the 95th percentile), the same threshold the areal-extreme
   extrapolation step (`areal_evt` in `scripts/run_pipeline.py`) uses. No new
   parameter is introduced.
2. **Pool.** The candidates are the *declustered tail set*: events with
   $M > u$, reduced to one representative (the largest) per cluster. Clusters
   are separated by dry gaps longer than a run length estimated from the
   exceedances (intervals estimator of the extremal index, Ferro and Segers
   2003: $C = \mathrm{round}(\hat\theta N)$ clusters, run length = the $C$-th
   largest gap) or given explicitly. Magnitude is a membership criterion, not
   a distance term, so a large token is never instantiated from a small storm
   scaled up.
3. **Structural similarity.** Within the pool the distance is a weighted
   standardized Euclidean distance over $\{\log$ duration, mean wet area, max
   wet area$\}$ plus a soft month term $(\Delta m/3)^2$, a soft type term
   (0.5 when the type differs) and a soft magnitude term
   $0.5\,(z_{\log M}-z^{\mathrm{tok}}_{\log M})^2$ (half the structural weight,
   so the analog's magnitude is near the token's and the factor stays near
   one; without it 23% of the arid tail tokens hit the factor bound of 2, and
   46% a bound of 1.5; with it, 9%). The
   token's own source event is excluded.
4. **Weighted pick.** Among the $k$ nearest (default 10) within a maximum
   distance (default 2.0), one analog is drawn with probability
   $\propto \exp(-d^2/2h^2)$, $h$ the median candidate distance. If fewer than
   `min_pool` lie within the distance cap, the $k$ nearest are used and the
   fallback is recorded.
5. **Day-wise resampling.** The analog is brought to the token's duration
   day by day (`duration_mode: token_daily`): target day $j$ takes source day
   $\mathrm{round}(j (n_{\mathrm{src}}-1)/(n_{\mathrm{tgt}}-1))$, the day of
   largest 24-h accumulation is forced in when compression would have skipped
   it, and within a day the hour of day is kept, with the analog's onset hour
   put back on the clock. Hourly nearest-neighbour resampling of a 300-h
   storm by a factor 0.7 would turn its internal 24-h cycle into a 17-h one
   and smear the diurnal cycle of the record; the day-wise mapping keeps it
   (Amazon diurnal RMSE 0.041 -> 0.028 against 0.026 without the rule).
   Candidates whose duration differs from the token's by more than a factor
   two (`max_duration_ratio`) are excluded first. Events shorter than a day
   fall back to the hourly mapping; `token` (hourly) and `native` (analog's
   own length, clock-aligned) remain available.
6. **Rescaling.** The field is multiplied by one factor so that its peak 24-h
   areal accumulation equals the token's $M$ (bounds $[1/2, 2]$), which
   preserves the catalog's tail magnitude distribution.

Every run reports the number of distinct and the effective number
($\exp$ of the entropy) of observed storms behind the tail tokens, the
self-match rate (zero by construction) and the fallback counts
(`summarize_instantiation`).

**Sharing the pool within a member (`draw: cycle`, the default).** The
large tokens of one synthetic member draw from the same pool, and with
independent draws the few storms nearest to many tokens are picked again and
again while others are never used. Under the default rule a candidate is
drawn only if no other candidate of the token's neighbourhood (its $k$
nearest) has instantiated fewer large tokens of the member so far (least-used
first); among those the Gaussian distance weights apply, so the pick is still
close. For one fixed neighbourhood this cycles through it; across
overlapping neighbourhoods a storm used twice is not drawn while any
alternative has been used once. There is no parameter, the draw never runs
dry (a pool smaller than the number of large tokens is simply cycled
through), and the first large token of a member draws exactly as under
independent draws. The state is per member (one run) and deterministic given
the order of the member's tokens; `draw: independent` restores the earlier
behaviour. In an ensemble of one-year members every member starts afresh, so
the rule evens out reuse within a long run, not across members.

### 8.3c Stochastic transposition within the domain

*(`generation/transpose.py`)*

A retrieved field can be shifted as a whole by an integer number of cells
$(\Delta y, \Delta x)$, the same shift at every hour, so the storm's evolution
is kept and only its position changes (no rotation, no deformation). What
leaves the domain is dropped; what enters is the field mirrored across the
new edge (`fill: reflect`, the default: a dry strip, `fill: zero`, gave a
wet-fraction bias of 2 to 3 points and a spurious edge in the spatial
statistics). The intensity factor is applied *after* the shift so it restores
the requested magnitude. Three modes: `off`, `tail` (large tokens only) and
`all` (every token).

**Default rule (one number).** Every shift of the domain is a candidate
(`radius_mode: domain`); one is drawn **uniformly** among the admissible ones
(`placement: uniform`), as classical stochastic storm transposition places a
storm uniformly within its transposition region; and a shift is admissible
when at least `min_retained_volume` = 85% of the storm's accumulation stays
inside the domain, i.e. at most 15% of the field after the shift is the
mirrored fill. The zero shift is always admissible. The reach of a storm (the
longest admissible shift) therefore follows from its own footprint: a
domain-filling storm can move a few cells, a compact one across the domain.
The climatology $C(y,x)$ (per-cell mean hourly rate of the record, smoothed
with a Gaussian of 2 cells and floored at 1% of its maximum) is not a
constraint but a **multiplier** (`climatology: multiplier`): after the shift
the field is multiplied cell by cell by $C(y,x)/C(y-\Delta y, x-\Delta x)$
(the source cell of the filled strip takes the nearest edge value), so a
storm moved onto a wetter part of the domain gets wetter there and one moved
off a ridge gets drier, the way a storm catalog is adjusted for spatial
heterogeneity in storm transposition. On a homogeneous domain the multiplier
is close to one everywhere; for tail tokens the subsequent coherent factor
restores the magnitude $M$, so the multiplier changes where the rain falls,
not how much. Its range follows the climatology: within 1.5 on the
3-degree Saudi domain, up to 4.5 on the 6-degree and 7.4 on the 9-degree
domain, where the median moved storm meets a local factor of 3 to 4;
`multiplier_bound` clips it (a bound of 2 would be the third factor-of-two
rule) and `climatology: tolerance` rejects such shifts instead (10% of the
admissible shifts on the 9-degree domain, none on the 3-degree domains).
The retained-volume number has a second side: at most $1 - 0.85$ of the
accumulation of the field after the shift may come from the fill of the
vacated strip, which keeps a compact storm from being moved so far that its
own mirror image fills a wide strip (the two sides coincide for a
domain-filling storm). Every run records, per shifted token, the shift in km, the
reach, the retained fraction, the range of the multiplier and the change of
$\ln C$ at the storm's anchor.

**Earlier rules**, kept for comparison. A radius $R$ in km (cell sizes from
the grid coordinates, 111.32 km per degree times cos(latitude) east-west):
`radius_mode: footprint`, $R=\mathrm{clip}(0.5\,r_{\mathrm{fp}}, 20, 100)$ km
with $r_{\mathrm{fp}}=\sqrt{A/\pi}$ the equivalent radius of the half-maximum
footprint (ordinary tokens in mode `all`: $0.2\,r_{\mathrm{fp}}$), or
`radius_mode: fixed`. `placement: kernel`, an isotropic zero-centred Gaussian
in km with $\sigma=R/2$ that prefers small shifts. `climatology: tolerance`,
the hard constraint that the storm's anchor (accumulation-weighted centroid
cell, or the whole footprint) lands where
$|\ln C(\text{anchor}+\Delta)-\ln C(\text{anchor})|\le\ln 1.3$. On the three
paper domains that constraint never rejected a shift the retained-volume
floor admitted (the range of $\ln C$ over a 3-degree domain is 0.3 to 0.4),
which is why it was replaced by the multiplier.

### 8.3d Geometric variants: admissible symmetries and a calibrated deformation

*(`generation/augment.py`)*

A domain-sized library holds a few dozen large storms, so a long synthetic
record reuses each of them several times. A shift moves a storm; the two
operations here change its shape while keeping everything local about it
(texture, connectivity, hourly evolution, diurnal cycle). Both are applied
before the shift and the intensity factor, the same at every hour, and both
are drawn from their own seeded streams.

- **Symmetries.** The four grid-preserving symmetries of a rectangular grid:
  identity, mirror across the x axis, mirror across the y axis, and their
  product, the 180-degree rotation (90-degree rotations would change the
  cell sizes on a latitude-longitude grid and are not used). The pool
  defines a density of motion directions and one of pattern orientations
  (von Mises kernels, each observed value with its own uncertainty). The
  motion is the volume-weighted least-squares velocity of the hourly
  centroid; its uncertainty comes from the regression and is floored at one
  cell over the track length, so a storm that barely moves has no direction
  and contributes no kernel. The orientation is the principal axis of the
  peak 24-hour depth map, with uncertainty $(\pi/2)(1-c)$ for the coherence
  $c=(\lambda_1-\lambda_2)/(\lambda_1+\lambda_2)$, so a round storm has
  no orientation. A symmetry is proposed uniformly and accepted with
  probability min(1, r), r the ratio of the density at the transformed
  direction and orientation to that at the original (`symmetry: auto`, a
  Metropolis step, so the variants keep the pool's distribution of
  directions and orientations). Hence in a domain where every large storm
  moves east, no storm is reversed, a mirror across the motion axis is
  accepted as often as proposed, and a band along a range is mirrored only
  as often as the pool contains bands in the mirrored orientation. The
  earlier coverage rule (`symmetry: cover`, admissible when any one pool
  storm covers the transformed values within its uncertainty) flattened the
  direction distribution of the variants where the pool had a preferred
  direction and is kept only for comparison. The climatology multiplier of
  Sect. 8.3c uses the symmetry too:
  the field is multiplied by $C$ at its new position over $C$ at the position
  it came from. (HMR 52 treats the design storm the same way: no adjustment
  for an orientation within 40 degrees of the preferred one.)
- **Deformation.** A smooth zero-mean random displacement field, the elastic
  distortion of image augmentation (white noise smoothed with a Gaussian of
  width equal to the pool's median half-maximum footprint radius, so that
  deformations finer than the storm cores do not occur), applied by
  nearest-neighbour resampling, so that a variant holds only values of the
  source field (bilinear interpolation halved the grid-scale variance of
  real storms and raised their lag-one spatial correlation from 0.82 to
  0.88 at any amplitude). One rule bounds it, the counterpart of the intensity bound
  of the tail rule: the local area of the storm may change by at most a
  factor of 2, i.e. the Jacobian determinant of the map stays within
  $[1/2, 2]$ everywhere (which also excludes folding). For the drawn field
  shape the largest admissible amplitude follows, and the amplitude is drawn
  uniformly between zero and it, as a shift is drawn uniformly among the
  admissible shifts (`warp: uniform`; `max` always takes the largest,
  `fixed` a given rms amplitude). The storms give no tighter bound: the
  peak-day pattern of a large storm correlates about zero with its own next
  day in all three paper domains, and block-matching the two halves of the
  peak day (`self_registration_amplitude`, reported with every run) gives
  residual displacements of 5 to 7 cells, more than the bound admits, so a
  calibration on the storm's own variability would only ever return the
  bound. The magnitude is restored afterwards by the coherent factor. Every
  record carries the symmetry, the number of admissible symmetries, the
  amplitude, the largest admissible amplitude, the scale and the Jacobian
  range.

Modes: `off`, `tail` (large tokens) and `all`; `symmetry: auto | off | all`,
`warp: uniform | max | fixed | off`. The design-storm templates of
Sect. 8.3b get the same variants.

### 8.4 Event instantiation (load → time-stretch → intensity-scale)

*(`generation/instantiate.py`)*

The selected historical event's field is loaded from its Zarr slice and
transformed to match the token's target:

1. **Temporal resampling.** To reconcile the analog's native length $L$ with the
   token's target duration $D$, frames are mapped by **nearest-neighbour
   resampling** along time: target index $j \in \{0,\dots,D-1\}$ samples source
   frame $\mathrm{round}\!\big(\frac{j}{D-1}(L-1)\big)$ (a linearly spaced index
   map). This stretches or compresses the storm's temporal evolution to fit the
   requested duration while preserving its shape (the relative rise/peak/decay
   pattern).

2. **Intensity rescaling.** To match the token's sampled target domain-mean
   intensity $\bar R^*$ (§6.5), the whole field is multiplied by a single scalar
   $\;\alpha = \mathrm{clip}\!\big(\bar R^* / \bar R_\text{src},\ 1/\alpha_{\max},\ \alpha_{\max}\big)\;$
   (with $\bar R_\text{src}$ the analog's own mean), then clipped at zero:
   $\;\tilde R = \max(\alpha R_\text{src}, 0)$. Because the scaling is a single
   multiplicative factor, the **relative spatial pattern and cell-to-cell
   structure of the real storm are preserved**; only its overall magnitude is
   adjusted. The factor is **bounded** by a cap $\alpha_{\max}$ (default 5): an
   uncapped factor lets a token whose target is far from the matched analog's own
   mean inflate the event volume into an over-heavy tail, so the cap is what keeps
   the synthetic volume distribution well-behaved. Driving the rescaling by a
   *sampled* per-type intensity (rather than leaving it free) makes synthetic
   volume $\approx \bar R^* \times D$ follow the empirical intensity–duration
   joint. Either transform is skipped when its target is unspecified.

### 8.5 Stitching and post-processing

*(`generation/stitch.py`, `generation/postprocess.py`)*

The instantiated fields are concatenated onto a continuous **hourly target axis**
spanning $[\,t_0', t_1'\,]$ inclusive (length $T' = (t_1' - t_0')/1\text{h} + 1$).
A zero-filled cube of shape $(T', N_y, N_x)$ is allocated (zeros encode the dry
gaps), the spatial grid being inherited from the events. Each event $k$ is written
at its integer time offset $\,o_k = (\text{start}_k - t_0')/1\text{h}\,$, with
source/destination index clipping so that events partially overhanging the window
boundaries are safely truncated.

Finally, post-processing (*`postprocess.py`*) cleans the stitched cube:

- **clip** to $[\,$`clip_min`$=0,\ $`clip_max`$\,]$, enforcing non-negativity (and
  an optional physical upper cap);
- **de-noise** by zeroing values below a small threshold
  (`small_value_threshold` $= 10^{-4}$), removing numerical dust introduced by the
  intensity rescaling.

The result, $\tilde R(t,y,x)$, is a physically structured, statistically
recombined synthetic precipitation cube on the requested timeline.

---

## 9. Stage 7 — Evaluation framework

*(`evaluation/`)*

Validation is **distributional**, not point-wise: a synthetic sequence is not
expected to match observations hour-by-hour, only to reproduce their statistics.
Three families of metrics are computed, each emitting paired *observed* vs.
*simulated* curves and chart-ready JSON for the frontend, augmented by
**quantitative skill scores** (§9.5) and an **ensemble protocol** (§9.6).

Two methodological principles govern the comparison and are essential for a
defensible evaluation of a *stochastic* generator:

1. **The observed reference is the full record, never a truncated slice.** Every
   metric below is length-robust (rates, densities, per-series autocorrelation,
   per-cell spatial statistics), so the synthetic run is compared against the
   complete observed climatology rather than an arbitrary equal-length window —
   pinning the baseline to one calendar year would confound model error with
   interannual variability. Event *counts* are reported as per-year rates so a
   multi-year record stays comparable to a shorter synthetic run.
2. **A stochastic generator is judged as an ensemble, not a single realization**
   (§9.6).

### 9.1 Hourly distribution and temporal-persistence metrics

*(`evaluation/distribution.py`, `evaluation/helpers.py`)*

- **Wet fraction**: $\Pr[R > \tau]$ over all $(t,y,x)$ cells.
- **Hourly intensity histogram**: density of wet-hour intensities (binned to a
  shared 99.5-percentile range so obs and sim are directly comparable).
- **Wet/dry spell-length distributions**: at the domain level, a time step is wet
  if its domain mean exceeds $\tau$; run lengths of consecutive wet (resp. dry)
  steps are histogrammed. This is the key diagnostic for **temporal persistence**.
- **Monthly climatology**: domain-mean precipitation grouped by calendar month —
  the **seasonal cycle**.
- **Temporal autocorrelation function (ACF)** of the domain-mean series, for both
  intensity and binary occurrence, up to a configurable maximum lag:
  $$
  \rho(\ell) = \frac{1}{n-\ell}\sum_{t} \frac{(z_t - \bar z)(z_{t+\ell} - \bar z)}{\widehat{\mathrm{Var}}(z)},\qquad \rho(0)=1,
  $$
  with $z_t$ the (mean-removed) domain-mean series. The occurrence ACF uses the
  binary wet/dry series. Together these check that the generator reproduces the
  **memory** of the rainfall process at multiple lags.
- **Diurnal cycle of occurrence**: mean wet-occurrence by hour-of-day (a
  length-24 vector). This is the direct diagnostic for the diurnal conditioning
  of §6.5/§7, and complements the 24-hour peak of the occurrence ACF.

### 9.2 Event-level metrics

*(`evaluation/event_metrics.py`)*

Re-extracting an event catalog from the synthetic cube and comparing it to the
observed catalog yields: **duration** and **total-volume** histograms with summary
statistics (mean, median, std, min, max), **event counts**, and **seasonal event
fractions**. These confirm that the macro-scale event structure is preserved.

### 9.3 Spatial metrics

*(`evaluation/spatial.py`)*

- **Temporal mean and variance fields**: per-cell $\overline{R}(y,x)$ and
  $\mathrm{Var}_t R(y,x)$, compared as heatmaps.
- **Spatial correlation vs. distance**: for a subsample of time steps, the
  Pearson correlation of every grid-cell pair is computed and averaged within
  great-circle (haversine) **distance bins**, producing an empirical
  *correlogram*. This verifies that the synthetic fields reproduce the observed
  **spatial decorrelation length** — a property inherited largely intact because
  wet fields are real analogs.

### 9.4 Model-level validation

*(`models/validate.py`)*

Independently of the field-level evaluation, the fitted semi-Markov model can be
checked against a **holdout** event sequence: it compares observed vs. modelled
type frequencies, per-type mean durations, mean dry gaps, and the **root-mean-square
error of the transition matrix**,
$\mathrm{RMSE} = \sqrt{\frac{1}{M^2}\sum_{i,j}(P^{\text{obs}}_{ij} - P^{\text{train}}_{ij})^2}$.
A consolidated `EvaluationReport` packages every metric and its chart payload and
persists them to disk.

### 9.5 Quantitative skill scores

*(`evaluation/scores.py`)*

Visual obs-vs-sim curves are reduced to single numbers suitable for a results
table, so claims of agreement are quantitative rather than by-eye:

- **Two-sample Kolmogorov–Smirnov statistic** $D = \sup_x |F^{\text{obs}}(x) - F^{\text{sim}}(x)|$
  (with its $p$-value) for comparing two empirical *distributions* — applied to
  wet-hour intensities, wet/dry spell lengths, and event durations/volumes.
- **First-order Wasserstein (earth-mover) distance**
  $W_1 = \int |F^{\text{obs}}(x) - F^{\text{sim}}(x)|\,dx$, in the physical units of
  the variable, a magnitude-aware complement to KS.
- **Percent bias** of scalar/aggregate statistics,
  $\mathrm{PBIAS} = 100\,(\,\text{sim} - \text{obs}\,)/\text{obs}$ (e.g. wet
  fraction), with sign indicating over/under-estimation.
- **(N)RMSE between aligned curves** — autocorrelation profiles, the monthly
  climatology, the diurnal cycle, and the spatial correlogram, optionally
  normalized by the observed range.

All scores are length-robust, so they are computed against the full observed
record.

### 9.6 Ensemble evaluation protocol

*(`evaluation/ensemble.py`, `scripts/ensemble_eval.py`)*

A single synthetic realization carries no information about the generator's
sampling distribution, and comparing one synthetic year to one observed year
confounds model error with interannual variability. The ensemble protocol
addresses both:

1. **Generate an ensemble** of $N$ independent realizations (recommended
   $N \ge 24$), differing only in random seed, over the target window.
2. For every statistic, aggregate across members into an **ensemble band** — the
   mean and a percentile envelope (default 5th–95th).
3. Compare against the **observed climatology** (full record) *and*, for
   interannually variable statistics (annual wet fraction, monthly climatology,
   the diurnal cycle, per-year event counts), the **observed interannual band**
   obtained by recomputing the statistic year-by-year.
4. Report the skill scores of §9.5 **per member** and aggregate them to a
   mean$\pm$band.

The headline acceptance check is whether the observed value/curve lies inside the
synthetic ensemble band (and vice-versa), i.e. whether the generator's spread is
consistent with observed variability rather than matching any single year. This
is the protocol that should underpin the paper's quantitative results.

---

## 10. Properties, assumptions, and limitations

For an honest *Methods*/*Limitations* discussion, the following design
assumptions are worth stating explicitly:

1. **Hourly, regular-grid, single-variable.** The pipeline assumes hourly time
   steps on a fixed `(time, y, x)` grid and operates on precipitation alone; no
   covariates (temperature, large-scale circulation indices) are used.
2. **First-order, semi-Markov memory.** The event-sequence model is first-order in
   *type*; longer-range dependence between events beyond the holding-time and
   one-step transition structure is not represented (optionally mitigated by
   month-conditioning).
3. **Empirical (non-parametric) durations and gaps.** Resampling reproduces
   observed marginals but, like any bootstrap, **cannot extrapolate beyond the
   observed support** — no event longer than the longest historical event of its
   type can be drawn.
4. **Analog instantiation is bounded by the library.** Every wet field is a
   transformed real event; the diversity of generated fields is therefore limited
   by the richness of the historical event store. Severe out-of-sample targets are
   handled only approximately, via the cascading fallback and simple
   stretch/scale transforms.
5. **Mild, magnitude-only field transforms.** Temporal resampling is
   nearest-neighbour (no interpolation/smoothing) and intensity rescaling is a
   single bounded global multiplier (§8.4), so an event's spatial *pattern* is
   never reshaped — a deliberate choice that protects physical realism at the cost
   of not being able to synthesize genuinely novel storm morphologies.
6. **Domain-level event definition.** Events are segmented from domain-aggregate
   wetness, so spatially disjoint simultaneous storms are treated as one event;
   the method targets domains where this aggregation is meteorologically sensible.
7. **Approximate diurnal conditioning.** The diurnal cycle is imposed by snapping
   each event *onset* to the nearest preferred hour drawn from the empirical
   distribution (§7). This recovers the correct diurnal **phase** (the occurrence
   peak hour) and a substantial fraction of its **amplitude**, a clear improvement
   over a gap-only sampler that has no diurnal mechanism at all; however, because
   events span several hours their occurrence smears the onset signal, so the
   diurnal amplitude (and the 24-h autocorrelation peak) remains partly
   under-estimated. Snapping also slightly perturbs the realized dry-gap relative
   to the sampled gap — gap and diurnal timing cannot both be honoured exactly,
   and onset timing is given priority.
8. **Residual wet-fraction (dry) bias in the mean.** Under the ensemble protocol
   the generator reproduces durations, spell lengths, short-lag autocorrelation,
   the diurnal cycle, the spatial correlogram, and per-year event counts within
   the observed interannual band; the observed climatological wet fraction falls
   inside the synthetic 5–95% ensemble band, but the **ensemble mean under-produces
   total wet fraction by ~20%** (PBIAS, central estimate). The bias is in the mean
   rather than a band mismatch, and is a natural target for future calibration,
   e.g. an occurrence inflation factor or a wet-area-preserving instantiation.

---

## 11. Reproducibility and software architecture

- **Determinism.** Every stochastic step (K-means, sequence sampling,
  weighted-random selection, spatial-correlation subsampling) is driven by an
  explicit seed, so a given (model, seed, window) triple reproduces an identical
  synthetic sequence. Models serialize to JSON with raw samples, enabling exact
  reconstruction.
- **Separation of concerns.** `rainforge_core` is a pure, side-effect-free Python
  library (the entire methodology above). It is fronted by a FastAPI service
  (`apps/api`) and a background worker (`apps/worker`) for long-running jobs, with
  a React/TypeScript web frontend (`apps/web`) and a Tauri desktop shell
  (`apps/desktop`). This lets the same scientific core run as a desktop
  application, a web service, or a scripted library.
- **Validation.** The full chain — IO → events → states → models → retrieval →
  generation → evaluation — is exercised end-to-end by
  *`packages/core/tests/test_integration_e2e.py`* on a synthetic record with a
  known event structure, asserting catalog size, sequence validity, time-axis
  continuity, the presence of dry gaps, non-negativity, and report generation.

---

## 12. Summary of the generative model in one paragraph

RainForge abstracts an observed hourly precipitation field into a catalog of
discrete, feature-typed rain events plus a library of their real space–time
slices. A semi-Markov chain — transition matrix over event types, empirical
state-dependent duration and dry-gap distributions, optionally conditioned on
calendar month — captures the temporal grammar of the event sequence. To
synthesize, the chain is sampled to produce a typed, timed event skeleton over the
target window; each token is matched to its nearest historical analogs by a
weighted standardized Euclidean distance under a two-stage filter-then-rank
retrieval with cascading fallback; the chosen analog is time-stretched and
intensity-rescaled to the token's target and stitched, with zero-filled dry gaps,
onto a continuous hourly grid. The synthetic cube thus combines the *statistical
recombination* of a stochastic event model with the *physical realism* of real
observed rainfall fields, and is validated against observations across intensity,
persistence, seasonal, event-scale, and spatial-correlation statistics.
