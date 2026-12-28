# M-SAN Research 0.1.0

Debmalya Ray · IIIT Bangalore

M-SAN Research evaluates five-level ordinal predictions and fits candidate threshold offsets using frozen logits and gradient norms. The package includes the adaptive, ACPO and hybrid search routines from stage 6F.6B.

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
- Citation metadata: [CITATION.cff](CITATION.cff)
- BibTeX citation: [ZENODO_CITATION.bib](ZENODO_CITATION.bib)
- Archive and licensing details: [ZENODO_PUBLICATION.md](ZENODO_PUBLICATION.md)

For reproducible research, cite the version-specific DOI
corresponding to the software version used.

<!-- END MSAN ZENODO DOI -->
