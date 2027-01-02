# Release notes

## 0.2.0

- Promote the RC4 implementation without changes to its algorithms.
- Update installation, verification, licensing and citation guidance.
- Keep shift monitoring experimental.

## 0.2.0rc4

### Additional RC4 verification evidence

- Record Windows source and installed-wheel regression results.
- Record the synthetic benchmark and evidence fingerprints.
- Document numerical implementation audit preparation.
- Clarify the limits of maintainer-reported verification.
- Preserve existing algorithms and candidate version.


- Add grouped evaluation and holdout reports with synthetic CSV examples.
- Add experimental exact and hybrid comparisons of stored binary64 scores. The top-level evaluator keeps its existing behavior.
- Add tests for strict equality, sub-ULP offsets, threshold crossing and overflow. Include the source verification script and type information.

## 0.2.0rc1 · Unreleased

- Adds an optional five-component monitoring API with a caller-supplied, fitted binary forest, size-specific policy, and conditional Joint calculation.
- Retains the five ordinal modules, command-line demo, and six tests from 0.1.0.
- Includes no trained model, frozen policy, calibration data, or private observations.

The monitoring API is experimental. Nine historical cases had small differences in the adaptive score. Exact numerical equivalence remains unresolved. See VALIDATION.md for scope and limits.

## 0.1.0

Ordinal margin evaluation and candidate fitting. [Archived software](https://doi.org/10.5281/zenodo.25707073).

