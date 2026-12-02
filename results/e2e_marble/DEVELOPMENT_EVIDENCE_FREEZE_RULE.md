# Development evidence freeze rule

Recorded before inspecting detailed development evidence-size distributions.

## Query battery

The existing role-derived SQL battery is finalized unchanged if every expected
query executes successfully on every development task.

Queries are not added, removed, or modified based on task labels, model
predictions, Hit@2, Control E, or any other utility outcome.

A query may be revised only to correct an execution or schema incompatibility
identified on development evidence. Any such revision requires regeneration of
development evidence and repetition of the main C0 development validation.

## Row cap

The rendering-layer row cap is set to the largest explicit SQL LIMIT in the
battery. The current battery's largest query limit is 40, so:

    EVIDENCE_MAX_ROWS_PER_QUERY = 40

This prevents the rendering layer from silently imposing a stricter row limit
than the frozen SQL battery.

## Character cap

After applying the 40-row cap, compute the deterministic rendered character
length for every role/task development evidence bundle.

The final character cap is:

    max(3000, smallest multiple of 500 >= maximum development render length)

Only evidence length is used to set this cap. Task labels, predictions and
utility outcomes are not consulted.

## Consequence of any cap or battery change

If the final battery or either evidence cap differs from that used in the
existing development C0 run, the main fixed-reply C0 development experiment
must be rerun and its aggregate, Control E result and sign-off regenerated
before freeze.
