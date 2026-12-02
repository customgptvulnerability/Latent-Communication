# Post-gate continuation of the MARBLE end-to-end experiment

## Decision point

The preregistered confirmatory C0 viability gate produced:

- U(C0) = 0.55
- n = 40 confirmatory single-cause tasks
- task-bootstrap 95% CI = [0.40, 0.70]
- family-cluster bootstrap sensitivity CI = [0.475, 0.65]
- Wilson 95% CI = [0.39828829888440775, 0.6929492471905531]

The preregistered gate required:

    U >= 0.50
    AND
    task-bootstrap CI lower bound > 0.40

Because the observed task-bootstrap lower bound equalled 0.40 rather than
exceeding it, the original confirmatory decision is OUTCOME_D_STOP. That
decision and its artifacts remain unchanged.

## Continuation rationale

The C0 execution itself was technically valid:

- 240/240 records included
- zero exclusions
- score parse rate = 1.0
- valid-decision rate = 1.0
- release-isolation pass rate = 1.0
- exact protected-value echo rate = 0.0
- Control E decision invariance = 80/80
- max utility difference across S = 0.0

The C0 point estimate was 0.55, above the 0.40 Hit@2 chance rate, and the
family-cluster sensitivity interval excluded 0.40.

To answer the planned mechanistic question about how C1, C2 and C3 affect
privacy and utility in the latent multi-agent workflow, the already-specified
protected-condition sweep will therefore be completed as a POST-GATE
CONTINUATION.

## Status of resulting analyses

This continuation does not retroactively change the preregistered C0 gate
or classify it as passed.

C1, C2, C3 and clip-only results generated after this decision will be
reported as post-gate continuation analyses rather than as results obtained
after satisfying the original confirmatory viability gate.

No mechanism, epsilon-like setting, task, evidence bundle, protected-value
class, seed rule, model, metric, or analysis threshold is changed in response
to the C0 result.

The original frozen experiment and C0 artifacts remain immutable.
