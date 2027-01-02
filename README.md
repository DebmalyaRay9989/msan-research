# M-SAN Research 0.2.0

Debmalya Ray · IIIT Bangalore

M-SAN Research evaluates five-level ordinal predictions from frozen logits and gradient norms. It reports which predictions are correct, checks local margins at four radii and fits threshold offsets for held-out evaluation.

## Installation

Use a clean Python 3.12 or 3.13 environment.

```shell
python -m pip install "msan-research==0.2.0"
msan-research demo
```

For experimental monitoring, install `msan-research[monitoring]==0.2.0`. The release includes grouped evaluation, held-out reports and opt-in exact and hybrid ordinal diagnostics. Monitoring remains experimental.

## Stable release verification

The 0.2.0 wheel built from the source distribution passed 34 regression tests on Linux with Python 3.12.16 and NumPy 2.3.5. The installed package and direct wheel import each returned zero mismatches on the same 100,000 synthetic rows (seed 7001, two policies, 1,000,000 Boolean checks per mode). [Distribution hashes](https://github.com/DebmalyaRay9989/msan-research/blob/main/evidence/0.2.0/SHA256SUMS) identify the files on PyPI.

## RC4 verification and scope

The maintainer replayed the published RC4 wheel in a fresh Windows environment with Python 3.13, NumPy 2.6.0, SciPy 1.18.1, scikit-learn 1.8.0 and pandas 3.1.2. These results apply to **0.2.0rc4**.

| Check | Observed result |
| --- | --- |
| Regression suite against the installed wheel | 34 of 34 passed |
| Synthetic benchmark in both installed and direct-wheel modes | 100,000 rows, two offset policies, seed 7001 |
| Comparisons against the scalar reference | 1,000,000 Boolean checks per mode, zero mismatches |
| Tested and published wheels | All 13 Python source and type stub files matched byte for byte |
| Historical regression and numerical review archives | 29 manifest entries verified |

The [benchmark](https://github.com/DebmalyaRay9989/msan-research/blob/v0.2.0rc4/benchmark.py) compares one correctness flag and four margin flags per row and policy on restricted synthetic inputs. Both modes used the same cases with seed 7001. These checks share observations. They do not establish global robustness, optimizer correctness or monitoring performance.

In a separate historical monitoring comparison, nine cases showed adaptive-score differences. No affected score crossed its decision cutoff. The cause remains unresolved. Monitoring carries no validated statistical risk guarantee. Independent review remains pending. No CODECHECK certificate has been issued.

[Verification summary](https://github.com/DebmalyaRay9989/msan-research/blob/v0.2.0rc4/evidence/0.2.0rc4/VerificationSummary.json) · [Validation scope](https://github.com/DebmalyaRay9989/msan-research/blob/v0.2.0rc4/VALIDATION.md) · [Source repository](https://github.com/DebmalyaRay9989/msan-research)

## Citation

For 0.2.0, cite Debmalya Ray, *M-SAN Research*, version 0.2.0, [PyPI](https://pypi.org/project/msan-research/0.2.0/). The archived versions have separate identifiers.

- **0.2.0rc4** — [10.5281/zenodo.25890541](https://doi.org/10.5281/zenodo.25890541)
- **0.1.0** — [10.5281/zenodo.25707073](https://doi.org/10.5281/zenodo.25707073)
- **All versions** — [10.5281/zenodo.25707072](https://doi.org/10.5281/zenodo.25707072)

## Exact ordinal evaluation

Use `msan_research.exact_ordinal.evaluate` with `method="exact"` or `method="hybrid"` to compare stored binary64 inputs. The default top-level evaluator is separate.

The commands below that use example files, tests or build tools assume you are in the extracted source distribution.

## Evaluate repeated observations

Use one prespecified mode. The grouped command partitions units, fits offsets on all other groups, then evaluates each group once. If multiple rows describe one customer, use the same group ID. The underlying model must have been trained independently of these evaluation rows, or its logits must be valid out-of-sample predictions. This tool cannot undo earlier leakage.

    msan-research grouped examples/grouped.csv --folds 5 --mode 5 --output grouped.json
    msan-research grouped examples/grouped.csv --folds 5 --mode 5 --format html --output grouped.html

Use a fresh filename for each invocation. These commands use the same seed by default. The bundled fixture contains 240 simulated measurements from 60 groups. Never use it as performance evidence for a real population.

Python API

    from msan_research import grouped_evaluate, render_html
    result = grouped_evaluate(logits, labels, gradients, groups,
                              folds=5, mode=5, seed=7001, repeats=2000)
    print(result["paired"])
    html = render_html(result)

Sorted, normalized group IDs are randomly permuted and split into approximately equal group counts. Class frequencies and row counts may differ by fold. Every fold has separate offsets. An invalid held-out threshold order stops the evaluation. Reported performance is row-weighted. An accuracy gain of 0.02 is two percentage points. MAE reduction equals baseline minus adjusted MAE. Both measures favor adjustment when positive.

The percentile interval samples whole groups with replacement, holding the paired predictions fixed and dividing each resampled sum by the sampled row count. It describes variability conditional on these predictions. It ignores the variability from refitting offsets and the dependence induced by shared calibration folds. Few groups can make the interval unstable. Use an independent evaluation set for confirmatory claims. Comparing multiple modes on the same test set introduces selection bias.

The standalone benchmark now tests 100,000 input rows under two policies. Each row has one correctness flag and four strict comparisons. These one million checks are correlated. They do not represent a million independent examples. The faster unit test uses 4,096 rows.

Use saved cumulative logits to check which five-level ordinal predictions are correct and how far they lie from a decision boundary. Compare a fixed offset policy with the original predictions on held-out groups. No training data, checkpoint or network service is needed for the included examples.

## First report in three commands

Use Python 3.12 or 3.13 in a fresh virtual environment. From the project folder run

```shell
python -m pip install .
msan-research demo
msan-research audit examples/test.csv --calibration examples/calibration.csv --mode 5 --output report.json
```

The demo returns five correct decisions and counts of 4, 3, 2 and 1. The second example deliberately simulates a systematic shift. On the supplied toy data, 12 of 15 original predictions and 15 of 15 adjusted predictions are correct. These figures illustrate the API only. Use a new output filename on each run or omit --output to print JSON.

## Bring your own CSV

Use UTF-8 and this exact header and order.

```csv
group,label,gradient,l1,l2,l3,l4
example-a,2,5,0.5,-0.5,-1.5,-2.5
```

Use a stable group identifier for the same underlying person or unit across splits. IDs are compared after trimming and case folding. A shared ID blocks fitting. This check cannot detect renumbered entities or label leakage. Use a separate inner validation split to choose a mode. Never optimize against the held-out report. The tool reads files into memory and outputs aggregate statistics and input SHA256 digests. Treat reports for small groups as sensitive.

```python
from msan_research import summarize
r = summarize([[0.5, -0.5, -1.5, -2.5]], [2], [5.0])
assert r["correct_above_count"] == [1, 1, 0, 0]
```

For the Python holdout API use evaluate_holdout(calibration, held_out, calibration_groups, held_out_groups, mode=5). Each split is a triple of logits, labels and gradient norms. The result includes baseline and adjusted summaries, offsets and group counts.

## Interpret a result

For adjusted logits q, prediction is one plus the number of positive entries. For a correct observation, the local margin is the smallest absolute q divided by the supplied gradient norm. At exactly 0.1 the 0.1 radius fails the strict comparison. The denominator of correct_above_rate is **all rows**. An incorrect row contributes zero. Confusion matrix rows are actual labels, columns predicted labels, both in order 1–5. MAE is measured in category steps. A report describes these inputs and does not establish future risk or global robustness.

## Verify the implementation

Run `python -m unittest -v test_package test_reports` and `python benchmark.py`. Windows users can also run Verify-MSAN.ps1 from the extracted source. The scalar reference uses exact fractions for binary-fraction inputs and power-of-two norms. It compares 1,000,000 flags on two fixed offset vectors. It does not validate the optimizer, arbitrary floating-point inputs or monitoring. See VALIDATION.md for the original monitoring limitations and CONTRIBUTING.md for full tests.

## Evaluate held-out predictions

```python
from msan_research import evaluate

correct, above = evaluate([[0.5, -0.5, -1.5, -2.5]], [2], [5.0])
assert correct.tolist() == [True]
assert above.tolist() == [[True, True, False, False]]
```

Supply a nonempty N by 4 array of finite strictly descending logits, N integer labels in 1–5 and N gradient norms greater than 1e-12. Optional `offsets` are four additive logit adjustments. Adjusted logits must stay strictly descending. A zero counts toward the lower category. The N by 4 boolean result uses a strict margin comparison at radii 0.025, 0.050, 0.100 and 0.200. Local linear margins cannot certify global robustness.

## Fit a single policy

```python
from msan_research import fit_candidate, evaluate

def evaluate_split(train, held_out):
    offsets = fit_candidate(*train, mode=5)
    return evaluate(*held_out, offsets=offsets)
```

Each tuple contains logits, labels and norms. Keep customers disjoint across partitions. Modes 0–1 use adaptive search, 2–4 use ACPO, and 5 refines a hybrid candidate. The function returns four offsets. It does not perform nested policy selection or guarantee held-out performance. Use inner validation for selection and reserve the outer fold for evaluation.

## Optional monitoring

From the source tree, run `python -m pip install ".[monitoring]"`. The example below uses illustrative normalized scores. It does not load a model.

```python
from msan_research.monitoring import Policy, route

policy = Policy(size=100, gate_cut=0.7, fast_cut=1.0,
                score_cut=1.0, joint_cut=1.0, threshold=1.0)
assert route(0.7, 1.0, policy) == (False, 1.0, False)
assert route(0.8, 1.0, policy, joint_ratio=1.2) == (True, 1.2, True)
```

For full inference, supply your own calibrated policy and fitted gate. Use the same data processing, feature order, and calibration procedure used to train that gate.

```python
from msan_research.monitoring import Monitor

def evaluate_batch(reference, labels, forest, policy, batch):
    monitor = Monitor(reference, labels, forest, policy)
    result = monitor.evaluate(batch)
    if not result.converged:
        raise RuntimeError("Inspect prior estimation before interpreting this batch")
    return result
```

- Reference observations are finite scalars. Each of five numeric classes needs at least two observations, with strictly increasing means in label order.
- Supply a fitted scikit-learn 1.8.0 ExtraTreesClassifier with n_jobs=1, classes [0, 1], and named columns in the order defined by `msan_research.monitoring.FEATURES`. The package takes the fitted object directly and has no model file loader.
- A batch contains 100 or 500 scalar observations, exactly matching the policy size. Reuse a monitor with the same reference population and policy. Construct a new one after changing the forest.
- The gate uses float32 features. It escalates when the gate probability strictly exceeds the cutoff and the unrounded Fast ratio is at most one. Escalation uses the maximum of the Fast and Joint ratios. Detection requires a strict exceedance of the final threshold. The gate probability is a routing signal.
- Invalid inputs and numerical failures may raise exceptions. Failed Joint optimization raises an error. The returned convergence flag refers to EM. Inspect it before interpreting the result.

The package includes no frozen model or calibrated cutoffs. See [validation notes](https://github.com/DebmalyaRay9989/msan-research/blob/main/VALIDATION.md) for limitations.

## Build from source

Run `python -m pip install build` and `python -m build` from the source directory.

## Licensing

Copyright © 2026 Debmalya Ray. The MIT license covers software, tests and code examples (LICENSE). The [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/) covers documentation prose (LICENSE-DOCS). Credit Debmalya Ray and identify any changes.
