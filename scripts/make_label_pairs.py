"""Label-column twins from nspond-tables as train rows.

usage: PYTHONPATH=<nspond-tables worktree>/src python make_label_pairs.py N OUT.jsonl
Each seed gives two tables with the same rows and columns: one whose label column names results
(contrasts, tasks, groups, measures, effectors, covariates: one analysis per label) and one whose label
column names lobes or hemispheres (kept: one analysis, named by the caption). Rows have every train_v23
field except n_tokens (added on beast by add_tokens.py). table_id is labelpair-<seed>-<split|lobes|hemispheres>,
source synth-label-pair, origin generated.
"""
import json, sys
from nspond_tables.synth import build_label_pair
from nspond_tables.synth.trainset import Example, add_context, set_space_from_what_is_visible

n, out = int(sys.argv[1]), sys.argv[2]
examples = []
for s in range(n):
    for t in build_label_pair(seed=s):
        twin = t.notes["label_column"]
        notes = dict(t.notes, source="synth-label-pair", table_id="labelpair-%d-%s" % (s, twin),
                     kind="coordinates")
        examples.append(Example(table=t.grid.render(), target=t.truth.as_target(),
                                caption=t.caption, footer=t.footer, origin="generated",
                                notes=notes))
examples = set_space_from_what_is_visible(add_context(examples, seed=25))
with open(out, "w") as f:
    for ex in examples:
        f.write(json.dumps(ex.as_training_row(), ensure_ascii=False) + "\n")
print(len(examples))
