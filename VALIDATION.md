# Validation scope

## Historical comparison

The author's Windows checks on 29 December 2026 used 480 development cases. The RC1 wheel matched the previous replay on probability, adaptive score, escalation, detection, convergence and, for escalated cases, the Joint ratio. The historical G6 comparison used that replay as the intermediate reference.

Across 12,960 historical rows, detection, escalation and convergence agreed. Nine cases had different adaptive scores across 162 repeated comparisons (81 each for Native and Packed). Each affected case appeared in three runs, three repetitions and two methods. All nine escalated and the Joint ratio determined the adaptive score. The maximum absolute difference was 3.953 × 10⁻¹⁴ rounded upward. The nearest affected score was more than 0.4327 from its decision cutoff. No affected score crossed the cutoff.

The packaged routing function passed 294 probes with the frozen policy. Exact G6 score equality failed. Raw Joint scores were not directly compared, the cause is unresolved and no tolerance was relaxed. These results describe this development sample only.

## Candidate checks

Run the following in a clean Python 3.12 or 3.13 environment.

```shell
python -m pip install ".[monitoring]" pandas
python -m unittest -v test_package test_monitoring
msan-research demo
```

The public tests cover ordinal behavior, synthetic inference, threshold equality, invalid inputs, Joint escalation, skipped Joint work, and optimizer failure. They require no private files. They do not establish frozen-model equivalence, calibrated risk bounds, throughput, or cross-machine reproducibility.

Before a stable monitoring release, investigate the source of the Joint score differences, document prospective numerical acceptance criteria and independently validate statistical performance. Retain the failed exact result alongside any new evaluation.

## RC4 additional Windows verification

The candidate source and installed wheel each passed
34 regression tests in an isolated Python 3.13.11
environment with NumPy 2.6.0.

The synthetic benchmark used seed 7001, 100,000 rows
and two policies, producing 1,000,000 Boolean checks
with zero observed mismatches.

The RC4-R1B evidence archive contains 15 fingerprinted
files. RC4-R2A prepared 11 numerical review targets,
including seven Python files and 24 functions.

The numerical source inventory and syntax checks
do not constitute a mathematical correctness audit.

See [public evidence](evidence/0.2.0rc4/README.md).

Independent CODECHECK review remains pending.
