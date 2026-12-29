# M-SAN Research 0.2.0rc1

Debmalya Ray · IIIT Bangalore

**Release candidate for research evaluation.** The NumPy core evaluates five-level ordinal predictions and fits candidate offsets. The optional monitoring module evaluates distribution shifts in batches of scalar observations. Each module uses different inputs and has its own interpretation.

The monitoring module remains experimental. A historical replay found nine cases with numerical differences in the adaptive score. The current package has no validated statistical risk guarantee.

## Install and run


From this directory in a clean Python 3.12 or 3.13 environment run

```shell
python -m pip install .
python -m unittest -v test_package
msan-research demo
```

The demo uses five synthetic observations. Expected counts are five correct and 4, 3, 2, 1 above the respective radii.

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

The archived 0.1.0 DOI below applies only to the ordinal release. The candidate includes no frozen model or calibrated cutoffs. See [validation notes](https://github.com/DebmalyaRay9989/msan-research/blob/main/VALIDATION.md) for limitations.

## Build from source

Run `python -m pip install build` and `python -m build` from the source directory.

## Licensing

Copyright © 2026 Debmalya Ray. The MIT license covers software, tests and code examples (LICENSE). The [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/) covers documentation prose (LICENSE-DOCS). Credit Debmalya Ray and identify any changes.

<!-- BEGIN MSAN ZENODO DOI -->

## Archived release and citation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25707073.svg)](https://doi.org/10.5281/zenodo.25707073)

M-SAN Research version 0.1.0 is archived on Zenodo.

- Version-specific DOI: https://doi.org/10.5281/zenodo.25707073
- Concept DOI: https://doi.org/10.5281/zenodo.25707072
- Python distribution: https://pypi.org/project/msan-research/0.1.0/
- Conda distribution: https://anaconda.org/debmalya.ray9989/msan-research
- Citation metadata: [CITATION.cff](https://github.com/DebmalyaRay9989/msan-research/blob/main/CITATION.cff)
- BibTeX citation: [ZENODO_CITATION.bib](https://github.com/DebmalyaRay9989/msan-research/blob/main/ZENODO_CITATION.bib)
- Archive and licensing details: [ZENODO_PUBLICATION.md](https://github.com/DebmalyaRay9989/msan-research/blob/main/ZENODO_PUBLICATION.md)

For reproducible research, cite the version-specific DOI
corresponding to the software version used.

<!-- END MSAN ZENODO DOI -->
