# Development Amendment 4: role-specific Gaussian release seeds

Date: 2026-09-29
Status: prospective, recorded before protocol freeze and before any
confirmatory protected-condition run.

## Issue identified

Pre-freeze inspection showed that the current Gaussian seed key is

    sha256(phase | task | rendering | epsilon)

although each task/rendering produces five distinct investigator releases.
Consequently, I1-I5 would reuse the same pseudorandom stream for a given
epsilon.

No protected confirmatory condition has been run and FROZEN.json does not
exist.

## Amendment

The release seed key is changed prospectively to

    sha256(phase | task | rendering | role | epsilon)

where role is the investigator index I1-I5.

Thus:
- different investigator releases use distinct deterministic random streams;
- repeated execution remains reproducible and order-independent;
- C2(epsilon) and C3(epsilon) for the SAME investigator release reuse the
  identical Gaussian draw, preserving the paired C2/C3 construction;
- the Gaussian mechanism, clipping radius, sigma values, epsilon-like grid,
  delta, calibration and all analysis rules are unchanged.

This amendment affects only C2/C3 random-stream identity. C0 and C1 are
unchanged, so the completed development C0/Control-E validation is unaffected.
