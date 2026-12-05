"""A label column whose value changes down the rows: results to split, or places to keep together.

Many tables name each row's result in a column of its own: `Contrast | Region | x | y | z`,
with "Anger > neutral" over two rows and "Fear > neutral" over three. Each value is a
separate result, so each run of rows is its own analysis. The same column can instead hold
where the peaks are (`Lobe`: Frontal, Parietal; `Hemisphere`: Left, Right), and then every
row belongs to the one result the caption names. Only the column's header, its values and
the caption tell the two apart.

The 27B record found nu-v23 merging such runs into one analysis (record-regrouping census,
2026-12-04: 3,898 partitioned sets, of which a hand sample of 60 found 17 with a changing
label column), and the generator never printed the layout: `label_cols.py` on train_v23
found it in 13 of 14,543 generated coordinate tables, against 1,223 real ones
(2026-12-05).

`build_label_pair(seed)` returns two readings of one plan: the same regions, coordinates,
statistics and column layout. The split twin's label column names results (contrasts,
conditions, groups, measures, effectors, covariates) and the target has one analysis per
label; the keep twin's names lobes (two thirds of the pairs) or hemispheres (the rest), and
the target has one analysis named by the caption. The label is printed as a rowspan cell,
on every row, or on the first row of its run only, the same way in both twins.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from ..grid import Cell, Grid
from . import vocab
from .build import (Table, Truth, TruthAnalysis, TruthPoint, _axis_names, _coord, _divider, _fmt,
                    _names_space, _stat_value)
from .weights import DEFAULT, Weights

#: Result labels by kind: (column headers, label sets, captions).
RESULT_LABELS = {
    "contrast": (["Contrast", "Comparison", "Condition"],
                 [("Anger > neutral", "Fear > neutral", "Happy > neutral"),
                  ("Go > baseline", "NoGo > baseline"), ("Words > rest", "Pictures > rest"),
                  ("Encoding > fixation", "Retrieval > fixation"), ("Incongruent > congruent", "Switch > repeat"),
                  ("Faces > houses", "Houses > faces"), ("Gain > loss", "Loss > gain", "Gain > neutral")],
                 ["Peak activations for each contrast", "Regions activated in each contrast",
                  "Whole-brain results for the task contrasts"]),
    "task": (["Task", "Condition", "Paradigm"],
             [("Tone", "Listen", "Speak"), ("Naming", "One-back"), ("Reading", "Listening", "Writing"),
              ("Imagery", "Execution"), ("Pursuit", "Saccade")],
             ["Activation peaks in each task", "Regions active during each condition"]),
    "group": (["Group", "Sample"],
              [("Patients", "Controls"), ("Patients", "Relatives", "Controls"), ("Adolescents", "Adults"),
               ("Experts", "Novices"), ("Early blind", "Late blind", "Sighted")],
              ["Within-group activations", "Regions activated in each group"]),
    "measure": (["Measure", "Metric", "Modality"],
                [("FA", "MD", "RD"), ("Cortical thickness", "Surface area", "Volume"),
                 ("ALFF", "ReHo"), ("Grey matter", "White matter"), ("fMRI", "MEG")],
                ["Group differences in each measure", "Clusters for each imaging measure"]),
    "effector": (["Effector", "Hand", "Movement"],
                 [("Right hand", "Left hand"), ("Fingers", "Lips", "Tongue"), ("Hand", "Foot"),
                  ("Right index finger", "Left index finger")],
                 ["Somatotopic peaks for each movement", "Activations for each effector"]),
    "covariate": (["Covariate", "Regressor", "Correlation with"],
                  [("Age", "Symptom severity"), ("IQ", "Reaction time", "Accuracy"),
                   ("Anxiety", "Depression"), ("Positive correlation", "Negative correlation")],
                  ["Regions correlated with each covariate", "Brain-behaviour correlations"]),
}
LOBE_NAMES = {"frontal": ["Frontal lobe", "Frontal"], "parietal": ["Parietal lobe", "Parietal"],
              "temporal": ["Temporal lobe", "Temporal"], "occipital": ["Occipital lobe", "Occipital"],
              "subcortical": ["Subcortical", "Subcortical regions"], "cerebellum": ["Cerebellum"],
              "limbic": ["Limbic lobe", "Limbic"]}
LOBE_HEADERS = ["Lobe", "Anatomical division", "Division", "Location"]
HEMISPHERE_NAMES = [("Left hemisphere", "Right hemisphere"), ("Left", "Right"), ("LH", "RH")]
HEMISPHERE_HEADERS = ["Hemisphere", "Side"]
#: The one result a keep twin's caption names.
KEEP_RESULTS = ["Patients > controls", "Task > rest", "Faces > houses", "Working memory load",
                "Negative > neutral pictures", "Reward anticipation", "Stop > go", "Words > pseudowords",
                "Positive correlation with age", "Main effect of group"]
#: A packed coordinate column's header, by the space the table is in (None: names no space).
PACKED_HEADERS = {None: ["x, y, z", "Coordinates (x, y, z)", "Peak coordinates"],
                  "MNI": ["MNI (x, y, z)", "MNI coordinates", "x, y, z"],
                  "TAL": ["Talairach (x, y, z)", "Talairach coordinates", "x, y, z"]}
STYLES = ["rowspan", "every_row", "first_row"]


def _plan(seed: int, w: Weights) -> dict:
    """Everything the twins share: the row runs, their regions and coordinates, and the layout."""
    rng = random.Random("label-pair-plan-%d" % seed)
    keep = "hemispheres" if rng.random() < 1 / 3 else "lobes"
    kind = rng.choice(sorted(RESULT_LABELS))
    labels = list(rng.choice(RESULT_LABELS[kind][1]))
    if keep == "hemispheres":
        labels = labels[:2] if len(labels) > 2 else labels
        runs = [("L" if i == 0 else "R", None) for i in range(len(labels))]
    else:
        lobes = rng.sample([l for l in LOBE_NAMES if sum(r.lobe == l for r in vocab.REGIONS) >= 2],
                           len(labels))
        runs = [(None, lobe) for lobe in lobes]
    rows = []
    for side, lobe in runs:
        if side:
            pool = [r for r in vocab.REGIONS if not r.midline]
        else:
            pool = [r for r in vocab.REGIONS if r.lobe == lobe]
        n = rng.choice([1, 2, 2, 3, 3, 4])
        run = []
        for region in rng.sample(pool, min(n, len(pool))):
            s = side or (None if region.midline else rng.choice(["L", "R"]))
            run.append((region, s, _coord(rng, region.sided(s), w)))
        rows.append(run)
    stat_kind = "T" if rng.random() < w.statistic_is_t else rng.choice(["Z", "F"])
    space = rng.choice(["MNI", "TAL"]) if rng.random() < (w.space_in_table + w.space_in_context_only) else None
    axes = _axis_names(rng, w, space)
    space = _names_space(axes) or space
    packed = rng.random() < 0.3
    extent = rng.choice([("Voxels", "voxels"), ("k", "voxels"), ("Cluster size", "voxels"),
                         ("Volume (mm3)", "mm^3")]) if rng.random() < 0.5 else None
    return {"keep": keep, "kind": kind, "labels": labels, "rows": rows,
            "stat_kind": stat_kind, "stat_header": rng.choice(vocab.STAT_HEADERS[stat_kind]),
            "stats": [[_stat_value(rng, stat_kind) for _ in run] for run in rows],
            "extents": [[float(rng.randint(3, 900)) if (extent and i == 0) else None
                         for i, _ in enumerate(run)] for run in rows],
            "has_stat": rng.random() < 0.85, "extent": extent, "space": space, "axes": axes,
            "packed": packed, "packed_header": rng.choice(PACKED_HEADERS[space]),
            "lobe_form": rng.randrange(2),
            "region_header": rng.choice(vocab.REGION_HEADERS), "side_column": rng.random() < 0.4,
            "style": rng.choice(STYLES), "table_no": rng.randint(1, 6),
            "keep_result": rng.choice([k for k in KEEP_RESULTS        # names none of the split labels
                                       if not any(l.lower() in k.lower() for l in labels)]),
            "banner": rng.random() < 0.25}


def _header(plan: dict, label_header: str) -> List[Cell]:
    cells = [Cell(label_header, header=True), Cell(plan["region_header"], header=True)]
    if plan["side_column"]:
        cells.append(Cell("Side", header=True))
    if plan["packed"]:
        cells.append(Cell(plan["packed_header"], header=True))
    else:
        cells += [Cell(a, header=True) for a in plan["axes"]]
    if plan["has_stat"]:
        cells.append(Cell(plan["stat_header"], header=True))
    if plan["extent"]:
        cells.append(Cell(plan["extent"][0], header=True))
    return cells


def _row(plan: dict, region: vocab.Region, side: Optional[str], xyz, stat, extent) -> List[Cell]:
    name = region.name[0].upper() + region.name[1:]
    cells = [Cell(name if (plan["side_column"] or not side) else "%s %s" % (side, name))]
    if plan["side_column"]:
        cells.append(Cell(side or "B"))
    if plan["packed"]:
        cells.append(Cell(", ".join(_fmt(v) for v in xyz)))
    else:
        cells += [Cell(_fmt(v)) for v in xyz]
    if plan["has_stat"]:
        cells.append(Cell(_fmt(stat)))
    if plan["extent"]:
        cells.append(Cell(_fmt(extent)))
    return cells


def _table(seed: int, plan: dict, w: Weights, twin: str) -> Table:
    rng = random.Random("label-pair-%d-%s" % (seed, twin))
    if twin == "split":
        headers, _, captions = RESULT_LABELS[plan["kind"]]
        label_header, values = rng.choice(headers), plan["labels"]
        head = rng.choice(captions)
    elif twin == "hemispheres":
        label_header, values = rng.choice(HEMISPHERE_HEADERS), list(rng.choice(HEMISPHERE_NAMES))
        head = "Regions activated for %s" % plan["keep_result"]
    else:
        label_header = rng.choice(LOBE_HEADERS)
        names = [LOBE_NAMES[run[0][0].lobe] for run in plan["rows"]]
        values = [n[min(plan["lobe_form"], len(n) - 1)] for n in names]
        head = "Regions activated for %s" % plan["keep_result"]
    caption = "Table %d. %s." % (plan["table_no"], head)
    if plan["space"]:
        caption += " Coordinates are in %s space." % ("Talairach" if plan["space"] == "TAL" else "MNI")
    grid = Grid()
    header = _header(plan, label_header)
    grid.add(header)
    width = len(header)
    banner = plan["keep_result"] if (twin != "split" and plan["banner"]) else None
    if banner:
        grid.add(_divider(rng, banner, width, w))
    measure = plan["extent"][1] if plan["extent"] else None
    truth = Truth(space=plan["space"])
    whole = TruthAnalysis(name=plan["keep_result"], measure=measure)
    for value, run, stats, extents in zip(values, plan["rows"], plan["stats"], plan["extents"]):
        per_label = TruthAnalysis(name=value, measure=measure)
        for i, ((region, side, xyz), stat, extent) in enumerate(zip(run, stats, extents)):
            cells = _row(plan, region, side, xyz, stat, extent)
            if plan["style"] == "rowspan":
                if i == 0:
                    cells = [Cell(value, rowspan=len(run))] + cells
            elif plan["style"] == "every_row" or i == 0:
                cells = [Cell(value)] + cells
            else:
                cells = [Cell("")] + cells
            grid.add(cells)
            point = TruthPoint(*xyz, statistic_type=plan["stat_kind"] if plan["has_stat"] else None,
                               statistic_value=stat if plan["has_stat"] else None, extent=extent)
            (per_label if twin == "split" else whole).points.append(point)
        if twin == "split":
            truth.analyses.append(per_label)
    if twin != "split":
        truth.analyses.append(whole)
    return Table(grid=grid, truth=truth, caption=caption, footer="",
                 notes={"label_column": twin, "label_kind": plan["kind"] if twin == "split" else twin,
                        "labels": values, "runs": [len(run) for run in plan["rows"]],
                        "style": plan["style"], "packed": plan["packed"],
                        "layout": ["label", "region"] + (["side"] if plan["side_column"] else [])
                        + (["xyz"] if plan["packed"] else ["x", "y", "z"])})


def build_label_pair(seed: int = 0, weights: Weights = DEFAULT) -> Tuple[Table, Table]:
    """(split twin, keep twin) of one plan. The keep twin's column holds lobes for two thirds of
    the seeds and hemispheres for the rest."""
    plan = _plan(seed, weights)
    return _table(seed, plan, weights, "split"), _table(seed, plan, weights, plan["keep"])
