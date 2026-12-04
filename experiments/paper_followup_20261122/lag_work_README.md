# Archived certification lag and operation-count evidence

This supplement answers the adviser's lag-versus-price and auxiliary-check requests using existing logs. It does not run a solver, robot, simulator, or new timing campaign. It keeps the three experimental populations separate.

From the repository root:

```sh
MPLCONFIGDIR=/tmp/paces-matplotlib python -B -m experiments.paper_followup_20261122.lag_work
python -B -m experiments.paper_followup_20261122.lag_work --check
```

The first command writes `data/lag_work_*.json/csv/tex` and `figures/lag_work.pdf/png`. The second recomputes the data and compares every generated data/caption/table file byte for byte; no image or data output is rewritten. The JSON retains SHA-256 hashes of all eleven source files. Matplotlib and NumPy are needed only when drawing the figure; the data extraction uses the Python standard library and the existing trace audit.

## Positive-price lag

`experiments/scaling/data/design.csv` and `traces.csv.gz` contain 72 base affine systems, four caps and four prices. For the three positive prices there are 864 settings, 288 per price. Settings sharing a base system are dependent, so the plotted quartiles describe this design; they are not confidence intervals.

The script invokes the existing rational trace audit in memory and checks every resulting row against `experiments/certification_lag/lag_cells.csv` and every positive-price aggregate against `lag_summary.json`. It checks the pointwise cap-aware bound

\[
K-T^\star\leq\min\{N-T^\star,\max(0,\lceil e^\star/w\rceil-1)\}.
\]

Every one of the 864 lags is bounded. Equality holds in 204 cases, including nine whose optimum is already at the cap; 195 equalities have positive room. At prices 0.001 / 0.03 / 0.3, observed lag medians are 11 / 5 / 5 steps and medians of the individual bounds are 36 / 6 / 5.5 steps. The IQR bars are computed separately for the observed lag and each case's own bound. They are not a single formula evaluated at an average terminal excess, and no smooth “theory curve” is fitted between the three tested prices.

This exact-rational audit starts from **previously rounded decimal trace values**. It does not reconstruct the exact original model coefficients or provide an outward numerical certificate for all original solves. The positive-price trace minimizers and stopping indices match the logged production values. Zero-price minimizers are deliberately not reinterpreted through this audit.

The 288 zero-price production records are outside panel (a): 98 stop before their cap and 190 reach it. No division-by-zero bound is evaluated and zero price is not labelled infinite lag or inevitable enumeration. Separate constructed controls in `weak_price_control.csv` also show both outcomes at zero price: with running state cost (`q=1`) the prefix stops at step 3, while `q=0` reaches each cap; both select horizon 2. These controls are not added to the 864-case denominator.

## Strict-hover operation distributions

Panel (b) reads the previous verified extraction in `experiments/paper_revision_20261122/data/summary.json` and `counts.csv`, cross-checking their distributions. It uses the Gold 6430 strict affine motor-box frozen replay: seven horizons `{30,35,40,45,50,55,60}`, 144 registered records (120 unique hashes), six passes and 864 requests per method. It does **not** use 55 candidate solves.

PACES candidate-QP and upper-check counts are each 1 on 852 requests and 2 on 12. Lower-check counts are 1:294, 2:216, 3:66, 6:12, 7:276. Constructed-witness counts are 0:294, 1:216, 2:66, 5:12, 6:276. Full makes seven candidate QPs and seven upper checks on every request, with no lower calls or constructed witnesses. First/later distributions are retained in the output JSON/CSV even though the compact panel shows all requests.

All four operation types have different computational costs. Neither their sum nor the 14.5% candidate-call ratio is a total-runtime ratio. Witness/proposal work, interval validation, scheduling, nonlinear SQP and recovery must still be charged under their registered timer boundaries. The count table illustrates work, not a universal latency budget.

## Separate 55-candidate rotor cohort

The phrase “all 55 solves” is supported by `experiments/persson_ldl`, not by the strict-hover replay. Its protocol evaluates the native recursive-LDL solver on horizons 6–60, with 24 physical rotor starts (12 mild / 12 demanding), two prices (0.05 / 0.20) and four counterbalanced timing repetitions. These form 48 state/price inputs.

The standalone generated LaTeX table counts the first repetition once per input and verifies that all four repetitions have the same counts. Full, prefix PACES and strengthened PACES use 2,640 / 2,243 / 2,167 candidate QPs. All 55 are evaluated on 48/48 inputs for Full and 24/48 for either PACES variant. All 24 demanding state/price inputs exhaust all 55 under all methods. The counts are checked against both `data/per_request.csv` and `data/summary.csv`.

This native LDL experiment uses guarded stopping and a different solver, horizon domain and workload. Its 55-candidate exhaustion must not be plotted as the worst case of the strict seven-candidate interval-hover study or used as a proof of that study's work-budget theorem.

## Manuscript placement

Keep the existing Fig. 2 purple/blue/peach palette and serif typography. The new 7.16-inch, two-panel figure and the independent rotor table belong in the supplement; a short main-text cross-reference preserves the six-page Letter. `data/lag_work_caption.tex` contains the complete `\caption{...}` command: input it directly inside the figure, without wrapping it in another caption. `data/lag_work_tables.tex` contains the rotor table. Existing main-text and supplement sources are not edited by this script.
