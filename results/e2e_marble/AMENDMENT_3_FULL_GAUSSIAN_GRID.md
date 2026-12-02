# Development Amendment 3: Full Gaussian Grid

Recorded: 2026-09-29T16:31:20.779727+10:00

## Timing

This amendment is recorded before any confirmatory C1, C2, or C3 result has
been observed and before FROZEN.json has been created.

The fixed-reply C0 development construction has already passed its precommitted
Control E gate.

The separate MARBLE A4 shape-arm development experiment has been archived
without alteration after failing its shape-specific Control E gate. No A4
outcome is used to choose the Gaussian grid.

## Previous MARBLE Gaussian grid

epsilon-like values:

    0.5, 8, 128, 2048, 8192

## Amended Gaussian grid

epsilon-like values:

    0.5, 1, 2, 4, 8, 16, 32, 128, 512, 2048, 8192

## Rationale

The standalone release-wide Gaussian stress test already evaluated this wider
range. Its observed utility behavior was non-monotonic, including intermediate
behavior around epsilon = 512 that the sparse MARBLE grid would otherwise skip.

Using the complete previously established grid:

1. makes the standalone and MARBLE Gaussian experiments directly comparable;
2. avoids inferring a privacy-utility frontier from sparse logarithmic samples;
3. includes intermediate perturbation levels without selecting them from MARBLE
   protected-condition outcomes; and
4. reduces the risk that an apparent transition is caused by coarse grid spacing.

## C2 and C3

The implementation currently derives both C2 and C3 conditions from one
EPS_GRID. This amendment therefore expands the common grid to all eleven
previously established settings.

C2 remains the exact C3(epsilon) construction followed by restoration of
layers 0--31 from C0, leaving layers 32--63 equal to C3(epsilon).

C3 remains release-wide clipping plus isotropic Gaussian perturbation.

No clipping calibration, delta, protected-layer definition, utility metric,
privacy metric, scoring rule, statistical threshold, task split, or protected
attribute class is changed.

## Interpretation

The epsilon values are experimental calibration labels for the Gaussian privacy
stress test. Because sensitivity is empirically calibrated rather than proven as
a worst-case bound, the experiment is not described as providing a formal
differential-privacy guarantee.
