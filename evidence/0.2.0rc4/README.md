# M-SAN Research 0.2.0rc4 verification evidence

This directory records maintainer-reported local verification
results for the identified candidate commit.

## Results

- Source regression: 34/34 tests passed.
- Installed-wheel regression: 34/34 tests passed.
- Synthetic benchmark: 100,000 rows, two policies.
- Boolean checks: 1,000,000.
- Observed mismatches: zero.
- Windows Python 3.13.11 and NumPy 2.6.0.
- Numerical source inventory: seven Python files and 24 functions.

## Provenance

VerificationSummary.json identifies the tested source commit,
environment and SHA256 fingerprints of the local evidence
archives and tested wheel.

The original archives are retained by the maintainer and are
not included in this public directory. Their fingerprints
identify the archived bytes but do not independently establish
the correctness of the underlying scientific results.

## Limitations

The benchmark covers a restricted synthetic domain.
The Boolean checks are not independent experiments.

The numerical implementation audit remains pending.
These results do not establish global model robustness,
complete mathematical correctness or independent reproducibility.

No CODECHECK certification is claimed.