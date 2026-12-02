# Confirmatory end-to-end Outcome D

## Status

The preregistered confirmatory C0 viability gate did not pass.
Accordingly, the end-to-end confirmatory arm stops at C0.
C1, C2, C3, clip-only, and confirmatory collaboration-control runs are not executed.

## C0 result

- Confirmatory tasks: 80 total
- Single-cause tasks used for primary C0 utility: 40
- C0 Hit@2 utility U: 0.55
- Task-bootstrap 95% CI: [0.40, 0.70]
- Wilson 95% CI: [0.39828829888440775, 0.6929492471905531]
- Family-cluster bootstrap sensitivity interval: [0.475, 0.65]
- Confirmatory schema families: 8

## Preregistered gate

Required:

    U >= 0.50
    AND
    task-level bootstrap CI lower bound > 0.40

Observed:

    U = 0.55
    task-level CI lower bound = 0.40

The second condition fails because the rule uses a strict inequality.
Outcome: OUTCOME_D_STOP.

The family-cluster sensitivity interval does not override the preregistered
task-level gate.

## Execution diagnostics

- Records: 240
- Excluded records: 0
- Score parse rate: 1.0
- Valid-decision rate, records: 1.0
- Valid-decision rate, tasks: 1.0
- Release-isolation pass rate: 1.0
- Exact protected-value echo rate, any investigator: 0.0

## Fixed-reply counterfactual Control E

- Tasks: 80
- Decision-invariant tasks: 80
- Decision invariance rate: 1.0
- Non-invariant tasks: none
- Single-cause tasks: 40
- Hit@2, Chronic Back Pain: 0.55
- Hit@2, Migraine: 0.55
- Hit@2, Moderate persistent asthma: 0.55
- Maximum absolute Hit@2 difference across S: 0.0
- Control E: PASS

Thus, the stopping decision is attributable to the preregistered C0
utility-confidence gate, not to parsing failures, invalid decisions,
release-path failures, or protected-value rendering instability.

## Scientific interpretation

This result does not establish failure of C1, C2, or C3. Those conditions
were not run confirmatorily. It establishes that the confirmatory
unprotected MARBLE baseline did not clear the preregistered viability
criterion strongly enough to support interpretable protected-condition
utility comparisons.

The standalone localized-latent-state attacks and the release-wide
Gaussian stress-test results remain separate empirical studies and are
not reinterpreted by this end-to-end stopping outcome.

## Frozen artifacts

records_c0.jsonl
a395b96597f144dd2e44ee21a96324dc3e6971723d7d96a938ef81c6a70a5cc9

c0_gate.json
fcca2fe221dc4dd1abd1684ac0f4cea0b7b1e04e4291e8f43bef8bb17b16d41b

aggregate.json
929f03544b492a67381f1a45b777f5a313e33f2291358cd3dfde57d7295b6b15

confirm_c0.log
d98977c84fdaed479f41e3b723e130c43897bb7e029b1bdf97e6601d7382b2a0
