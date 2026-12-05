"""A label column whose value changes down the rows: results to split, or places to keep together.

Many tables name each row's result in a column of its own: `Contrast | Region | x | y | z`,
with "Pain>ctl" over two rows and "Ctl>pain" over three. Each value is a separate result, so
each run of rows is its own analysis. The same column can instead hold where the peaks are
(`Lobe`: Frontal, Parietal; `Hemisphere`: Left, Right), and then every row belongs to the one
result the caption names. Only the column's header, its values and the caption tell the two
apart.

The 27B record found nu-v23 merging such runs into one analysis (record-regrouping census,
2026-12-04: 3,898 partitioned sets, of which a hand sample of 60 found 17 with a changing
label column), and the generator never printed the layout: `label_cols.py` on train_v23
found it in 13 of 14,543 generated coordinate tables, against 1,223 real ones
(2026-12-05).

`build_label_pair(seed)` returns two readings of one plan: the same regions, coordinates,
statistics and column layout. The split twin's label column is a real table's result column
(its header, its labels and its caption, from `label_vocab.RESULT_SETS`) and the target has
one analysis per label. The keep twin's column names lobes (two thirds of the pairs) or
hemispheres (the rest), in forms and under headers real tables print (`LOBE_FORMS`,
`LOBE_SETS`, `SIDE_SETS`), and its caption and analysis name are a real one-result table's
(`KEEP_CAPTIONS`). The label is printed as a rowspan cell, on every row, or on the first row
of its run only, the same way in both twins. Every string comes from training tables;
`scripts/harvest_label_vocab.py` says which.
"""

from __future__ import annotations

import collections
import random
import re
from typing import List, Optional, Tuple

from ..grid import Cell, Grid
from . import label_vocab, vocab
from .build import (Table, Truth, TruthAnalysis, TruthPoint, _axis_names, _coord, _divider, _fmt,
                    _names_space, _stat_value)
from .weights import DEFAULT, Weights

#: A caption that names a space would contradict the plan's.
_SPACE = re.compile(r"\bMNI\b|talairach", re.I)
RESULT_SETS = [r for r in label_vocab.RESULT_SETS if not _SPACE.search(r[2])]
KEEP_CAPTIONS = [k for k in label_vocab.KEEP_CAPTIONS if not _SPACE.search(k[0])]
#: Lobes with at least two vocab regions to print under them.
LOBES = sorted(lobe for lobe in label_vocab.LOBE_FORMS
               if sum(r.lobe == lobe for r in vocab.REGIONS) >= 2)
LOBE_HEADERS = collections.Counter(h for h, _ in label_vocab.LOBE_SETS)
PACKED_HEADERS = {None: ["x, y, z", "Coordinates (x, y, z)", "Peak coordinates"],
                  "MNI": ["MNI (x, y, z)", "MNI coordinates", "x, y, z"],
                  "TAL": ["Talairach (x, y, z)", "Talairach coordinates", "x, y, z"]}
STYLES = ["rowspan", "every_row", "first_row"]


def _weighted(rng: random.Random, counts: dict) -> str:
    keys = sorted(counts)
    return rng.choices(keys, weights=[counts[k] for k in keys])[0]


def _style(form: str) -> Tuple[str, str]:
    """A lobe form's suffix and case: "Frontal lobe" -> ("lobe", "first"), "PARIETAL" -> ("", "upper")."""
    words = form.split()
    case = "upper" if form.isupper() else ("title" if all(w[:1].isupper() for w in words) and
                                           len(words) > 1 else "first")
    return " ".join(words[1:]).lower(), case


def _lobe_forms(rng: random.Random, lobes: List[str]) -> List[str]:
    """One real form per lobe, all in one style: the first drawn by how often real tables print
    it, the others the form of their lobe in the same style where a table prints one."""
    first = _weighted(rng, label_vocab.LOBE_FORMS[lobes[0]])
    style = _style(first)
    out = [first]
    for lobe in lobes[1:]:
        forms = label_vocab.LOBE_FORMS[lobe]
        same = {f: n for f, n in forms.items() if _style(f) == style}
        out.append(_weighted(rng, same) if same else max(forms, key=forms.get))
    return out


def _plan(seed: int, w: Weights) -> dict:
    """Everything the twins share: the row runs, their regions and coordinates, and the layout."""
    rng = random.Random("label-pair-plan-%d" % seed)
    keep = "hemispheres" if rng.random() < 1 / 3 else "lobes"
    pool = [r for r in RESULT_SETS if len(r[1]) == 2] if keep == "hemispheres" else \
        [r for r in RESULT_SETS if len(r[1]) <= len(LOBES)]
    result_header, labels, result_caption = rng.choice(pool)
    labels = list(labels)
    if keep == "hemispheres":
        side_header, left, right = rng.choice(label_vocab.SIDE_SETS)
        runs = [("L", None), ("R", None)]
        keep_values, keep_header = [left, right], side_header
    else:
        lobes = rng.sample(LOBES, len(labels))
        runs = [(None, lobe) for lobe in lobes]
        keep_values, keep_header = _lobe_forms(rng, lobes), _weighted(rng, LOBE_HEADERS)
    rows = []
    for side, lobe in runs:
        regions = [r for r in vocab.REGIONS if not r.midline] if side else \
            [r for r in vocab.REGIONS if r.lobe == lobe]
        run = []
        for region in rng.sample(regions, min(rng.choice([1, 2, 2, 3, 3, 4]), len(regions))):
            s = side or (None if region.midline else rng.choice(["L", "R"]))
            run.append((region, s, _coord(rng, region.sided(s), w)))
        rows.append(run)
    low = [label.lower() for label in labels]
    keep_caption, keep_name = rng.choice([k for k in KEEP_CAPTIONS        # names none of the labels
                                          if not any(l in k[0].lower() for l in low)])
    stat_kind = "T" if rng.random() < w.statistic_is_t else rng.choice(["Z", "F"])
    space = rng.choice(["MNI", "TAL"]) if rng.random() < (w.space_in_table + w.space_in_context_only) else None
    axes = _axis_names(rng, w, space)
    space = _names_space(axes) or space
    extent = rng.choice([("Voxels", "voxels"), ("k", "voxels"), ("Cluster size", "voxels"),
                         ("Volume (mm3)", "mm^3")]) if rng.random() < 0.5 else None
    return {"keep": keep, "labels": labels, "result_header": result_header, "result_caption": result_caption,
            "keep_values": keep_values, "keep_header": keep_header, "keep_caption": keep_caption,
            "keep_name": keep_name, "rows": rows,
            "stat_kind": stat_kind, "stat_header": rng.choice(vocab.STAT_HEADERS[stat_kind]),
            "stats": [[_stat_value(rng, stat_kind) for _ in run] for run in rows],
            "extents": [[float(rng.randint(3, 900)) if (extent and i == 0) else None
                         for i, _ in enumerate(run)] for run in rows],
            "has_stat": rng.random() < 0.85, "extent": extent, "space": space, "axes": axes,
            "packed": rng.random() < 0.3, "packed_header": rng.choice(PACKED_HEADERS[space]),
            "region_header": rng.choice(vocab.REGION_HEADERS),
            "side_column": keep != "hemispheres" and rng.random() < 0.4,   # not a second side column
            "style": rng.choice(STYLES), "table_no": rng.randint(1, 6), "banner": rng.random() < 0.25}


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
    split = twin == "split"
    label_header = plan["result_header"] if split else plan["keep_header"]
    values = plan["labels"] if split else plan["keep_values"]
    caption = "Table %d. %s." % (plan["table_no"], (plan["result_caption"] if split else plan["keep_caption"]).rstrip("."))
    if plan["space"]:
        caption += " Coordinates are in %s space." % ("Talairach" if plan["space"] == "TAL" else "MNI")
    grid = Grid()
    header = _header(plan, label_header)
    grid.add(header)
    if not split and plan["banner"]:
        grid.add(_divider(rng, plan["keep_name"], len(header), w))
    measure = plan["extent"][1] if plan["extent"] else None
    truth = Truth(space=plan["space"])
    whole = TruthAnalysis(name=plan["keep_name"], measure=measure)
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
            (per_label if split else whole).points.append(point)
        if split:
            truth.analyses.append(per_label)
    if not split:
        truth.analyses.append(whole)
    return Table(grid=grid, truth=truth, caption=caption, footer="",
                 notes={"label_column": twin, "label_header": label_header, "labels": values,
                        "runs": [len(run) for run in plan["rows"]], "style": plan["style"],
                        "packed": plan["packed"],
                        "layout": ["label", "region"] + (["side"] if plan["side_column"] else [])
                        + (["xyz"] if plan["packed"] else ["x", "y", "z"])})


def build_label_pair(seed: int = 0, weights: Weights = DEFAULT) -> Tuple[Table, Table]:
    """(split twin, keep twin) of one plan. The keep twin's column holds lobes for two thirds of
    the seeds and hemispheres for the rest."""
    plan = _plan(seed, weights)
    return _table(seed, plan, weights, "split"), _table(seed, plan, weights, plan["keep"])
