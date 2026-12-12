"""Deterministic extraction from a rendered grid.

The header names the columns; the columns hold the values. Where that holds, no
model is needed: find the cell whose text is `x`, take its resolved column
index, and read straight down. Measured over 240 tables re-serialised from
source, this is exactly right on 61.7% of them and partly right on 74.2%
(evalkit/ser_modes.py). Against the previous serialiser the same reader scored
30.4% and 43.8%, and the whole difference is the grid work in `grid.py`.

What it deliberately does not do:

* guess. A field the table does not state comes back None, because a target that
  invents one teaches a model to invent them.
* group. Which rows belong to which analysis is the judgement this pipeline
  keeps a model for; `sections` only reports the banner rows it can see.
"""

from __future__ import annotations

import collections
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import fields
from .grid import Cell, Grid, Placed, as_number, is_header_row, parse

AXES = ("x", "y", "z")
# Generous bounds on a human head in MNI/Talairach millimetres. A triple outside
# them is not a coordinate, whatever column it sits in: a model-specification
# table yielded (22, 961, 706) and a features table (31, 112, 641), both of which
# a bound check rejects and nothing else does.
LIMITS = {"x": 90, "y": 126, "z": 108}
# `x`, `x (mm)`, `X coor`, `x coordinate`, `y (Talairach)`. The trailing part
# has to be a unit or the word coordinate, never a statistic: `Z score` must
# not read as the z axis.
_AXIS = {a: re.compile(
    r"^\(?\s*%s\s*\)?\s*"
    r"(?:\(?\s*(?:mm|cm|coord(?:inate)?s?|coor|mni|tal(?:airach)?|voxels?)\s*\)?\s*)*$"
    % a, re.I) for a in AXES}
# A header carries a footnote marker as often as a value does: `X (mm)d`,
# `x*`, `z a`. The marker is a letter that does not continue a word -- it
# follows a bracket, a digit or a space -- or one of the usual symbols.
# `Z-maxc` keeps its `c`, because it follows a letter, and so goes on failing
# to be the z axis, which is what it is not.
_MARKER_ON_HEADER = re.compile(
    r"(?:(?<=[)\]\d\s])[a-h]|[*\u2020\u2021\u00b6\u00a7]{1,3})\s*$")


def _unmarked(text: str) -> str:
    return _MARKER_ON_HEADER.sub("", text or "").strip()
_AXIS_SUFFIX = {a: re.compile(r"[.\s\-]%s$" % a, re.I) for a in AXES}
_EXTENT = re.compile(
    r"cluster\s*(?:size|extent)|extent|\bsize\b|\bvoxels?\b|\bn\s*vox|\bk\b|\bke\b|mm\s*\^?3",
    re.I)
# "Values shown are T statistics", "T values are given for the peak voxel".
# Deliberately narrow: a threshold sentence must not match.
_VALUES_ARE = re.compile(
    r"values?\s+(?:shown\s+)?(?:are|is|represent\w*)\s+(?:the\s+)?([A-Za-z]{1,6})\b"
    r"|\b([A-Za-z]{1,6})\s+values?\s+(?:are\s+)?(?:given|shown|reported|listed)",
    re.I)
# A sign may be written apart from its digits (`- 50`) and a positive
# coordinate is often printed with its plus (`+68 -16 34`, `-44 -90 + 12`).
# Both forms are common enough in elsevier tables to matter, and neither
# parsed.
_SIGNED = r"[-+\u2212\u2013]?\s*\d{1,3}(?:\.\d+)?"
_TRIPLE = re.compile(r"^\s*(%s)[\s,;]+(%s)[\s,;]+(%s)\s*$" % ((_SIGNED,) * 3))
# Several peaks reported on one row, one per sub-value: `-8/12//-6`.
_SPLIT = re.compile(r"[/|]+")
# `(-51, 20, 24)`, `[-51 20 24]` -- the brackets are decoration.
_WRAPPED = re.compile(r"^\s*[\(\[\{]\s*(.*?)\s*[\)\]\}]\s*$", re.S)
# `-10-42 16` is three numbers: a minus straight after a digit starts a new one.
_RUN_ON = re.compile(r"[-+\u2212\u2013]?\s*\d{1,3}(?:\.\d+)?")
# One cell, several peaks: `-16, -54, 46; -22, -54, 52`.
_PEAK_SPLIT = re.compile(r"[;/]|\band\b", re.I)
_BRACKETED_GROUP = re.compile(r"[\(\[\{]([^\)\]\}]*)[\)\]\}]")


def _looks_like_a_coordinate(v: Optional[float]) -> bool:
    """A coordinate is a millimetre count, so it is whole or nearly whole.

    This is the one judgement the reader makes about a number, because no
    paper reports a peak to five decimal places and reading `0.051118` as a
    millimetre is a parse error rather than a close call. Everything else the
    reader finds is a candidate, and rejecting candidates is the gate's job.
    """
    return v is not None and abs(round(v, 2) - v) < 1e-9


def triples_in(text: str, pairs: bool = False) -> List[Tuple[float, float, float]]:
    """Every coordinate triple a single cell states, in order.

    Handles the four forms the corpus actually uses: `-42 -55 -18`,
    `(-42, -55, -18)`, `-42-55 -18` with the signs run together, and several
    peaks in one cell separated by a semicolon. With `pairs`, for a column whose header names
    coordinates (`names_coordinates`), every bracketed triple; otherwise the first.
    """
    def one(part):
        wrapped = _WRAPPED.match(part)
        if wrapped:
            part = wrapped.group(1)
        nums = [as_number(m.group()) for m in _RUN_ON.finditer(part)]
        if len(nums) != 3 or not all(_looks_like_a_coordinate(v) for v in nums):
            return None
        trio = tuple(nums)
        return trio if in_head(trio) else None

    # The whole cell first. A semicolon separates several peaks in one cell,
    # but it also separates the axes of a single one -- `10.2; 20.5; 19.5` --
    # and splitting before trying the cell whole lost those.
    whole = one(str(text or ""))
    if whole:
        return [whole]

    # A statistic and then its peak: `9.91 [3, 15, 51]`, `6.34 [-3, 12, 54]`.
    # Four numbers, so the cell as a whole is not a triple, and the bracket is
    # what says which three are the coordinate.
    #
    # This is also what tells a peak from an interval, which is the shape
    # behind most of the reader's false positives: a bracket holding three
    # numbers is a coordinate, a bracket holding two -- `1.5 (0.3-7.8)`,
    # `58 (43-63)` -- is an estimate's range.
    #
    # A cell may bracket several peaks: `(37, -6, 50) - (-42, -4, 48)` for a left and right
    # homologue (mvi7r2dhhfmz), `5.6 (-33, -55, -16)/6.3 (36, -56, -16)`; each is one. Read only
    # under a header naming coordinates (`pairs`): elsewhere brackets of three hold
    # hyperparameters (dbean32jo3pv), ranges (cakz5ucjsir4), fuzzy numbers (bvewvxbe3wfl),
    # colours (e2gjqvtz7aew) and ARIMA orders (6v5wtugz3ciu). Even there, only whole millimetres
    # with nothing but numbers and separators between them, and a bracket that mixes `;` and `,`
    # is an interval with decimal commas (7a4yl5xh7smm). A pair's `(0,0,0)` is a hemisphere with
    # no peak (`10.6(-50,-63,22)/-999.0(0,0,0)`, djsz4epf3gou).
    bracketed = [trio for m in _BRACKETED_GROUP.finditer(str(text or ""))
                 for trio in [one(m.group(1))] if trio]
    if bracketed:
        prose = re.search(r"[^\d\s.,;:/+\-\u2013\u2212]", _BRACKETED_GROUP.sub(" ", str(text or "")))
        whole = (all(float(v).is_integer() for trio in bracketed for v in trio)
                 and not any(";" in m.group(1) and "," in m.group(1)
                             for m in _BRACKETED_GROUP.finditer(str(text or ""))))
        if not (pairs and whole and not prose):
            return bracketed[:1]
        return [trio for trio in bracketed if any(trio)] if len(bracketed) > 1 else bracketed

    # A triple with a note after it: `-56 -30 28 (OP1)`, `12 -44 8 (BA 40)`.
    # The note names the region or the Brodmann area and is not part of the
    # coordinate, so what is outside the bracket is tried on its own.
    outside = _BRACKETED_GROUP.sub(" ", str(text or ""))
    if outside.strip() != str(text or "").strip():
        trio = one(outside)
        if trio:
            return [trio]
    out = []
    for part in _PEAK_SPLIT.split(str(text or "")):
        trio = one(part)
        if trio:
            out.append(trio)
    return out
_NUMBERS = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


@dataclass
class Point:
    x: float
    y: float
    z: float
    statistic_type: Optional[str] = None
    statistic_value: Optional[float] = None
    extent: Optional[float] = None
    row: int = -1
    label: str = ""

    def as_tuple(self) -> Tuple:
        return (self.x, self.y, self.z, self.statistic_type,
                self.statistic_value, self.extent)


@dataclass
class Result:
    points: List[Point] = field(default_factory=list)
    space: Optional[str] = None
    measure: Optional[str] = None
    sections: List[Tuple[int, str]] = field(default_factory=list)
    axis_columns: Optional[Dict[str, int]] = None
    packed_columns: List[int] = field(default_factory=list)
    sign_disagreements: int = 0

    @property
    def located_by(self) -> str:
        if self.axis_columns:
            return "header"
        if self.packed_columns:
            return "packed cell"
        return "none"


def numbers_in(text: str) -> List[float]:
    """Every number in a cell, for composite forms like `t(79)=6.24`.

    Curated labels read values out of these, so a reader that only accepts a
    bare float disagrees with them on 4.63% of values.
    """
    out = []
    s = str(text).replace("−", "-").replace("–", "-")
    s = re.sub(r"(?<=\d)[,  ](?=\d{3}(?!\d))", "", s)
    for m in _NUMBERS.finditer(s):
        try:
            out.append(float(m.group()))
        except ValueError:
            pass
    return out


def _prints_numbers(row: Sequence[Placed]) -> bool:
    """Whether a row prints a number or a whole triple in a cell, so is no header row.

    A triple packed in one cell (`-64,-16,12`) is no single number; without it, a table of
    packed coordinates under a marked header was read as all header (jjmbo5oyh6kk).
    """
    return any(as_number(p.cell.text) is not None or triples_in(p.cell.text) for p in row)


def header_cells(grid: Grid) -> List[Placed]:
    """Header cells, or the leading text rows when the table marks none.

    Three of the seventeen real coordinate tables in the uncertain band write
    their header in <td>. The axis row is right there and reads exactly as it
    would in <th>, so the only thing standing between the reader and the
    coordinates is a tag the publisher chose. Rows before the first number,
    and at most three of them, stand in when there is nothing else -- banners
    excepted, since a banner spans every column and would otherwise put its
    text into all of them.
    """
    rows = grid.resolve()
    marked = [p for row in rows for p in row if p.cell.header]
    if marked:
        # A publisher may mark the first header row and not the second, which
        # is where the axis names usually are: `<3:Individual ROIs` over
        # `ROI | x | y | z`. A row directly under a marked one, holding no
        # numbers and not a banner, is part of the header too.
        marked_rows = {i for i, row in enumerate(rows)
                       if any(p.cell.header for p in row)}
        width = grid.width()
        extra = []
        for i, row in enumerate(rows):
            if i in marked_rows or (i - 1) not in marked_rows:
                continue
            if _prints_numbers(row):
                continue
            if is_section(row, width) or not any(p.cell.text.strip() for p in row):
                continue
            extra.extend(row)
            marked_rows.add(i)
        return marked + extra
    stand_in = []
    width = grid.width()
    for row in rows[:3]:
        if _prints_numbers(row):
            break
        # A banner is not a header. It spans every column, so taking it as one
        # appends its text to every column: `t-value` under a section reading
        # "Positive correlation" was read as an R rather than a T.
        if is_section(row, width):
            continue
        stand_in.extend(row)
    return stand_in


def axis_columns(grid: Grid) -> Optional[Dict[str, int]]:
    """Column index of x, y and z, from the header.

    Accepts a bare axis name and a qualified one -- Docling's DataFrame export
    writes `MNI.x`, and papers write `x (mm)`.

    The three must be *consecutive*, which is not a nicety. A Z-statistic column
    sits beside a z coordinate in a great many real tables, and its header `Z`
    matches the axis name exactly. Taking the first match per axis picked the
    statistic column and read the statistic as the z coordinate on 4.2% of
    generated tables. Requiring x, y and z to be adjacent resolves it without
    needing to know which column is which kind.
    """
    candidates: Dict[str, List[int]] = {a: [] for a in AXES}
    for placed in header_cells(grid):
        text = _unmarked(placed.cell.text)
        for axis in AXES:
            if _AXIS[axis].match(text) or _AXIS_SUFFIX[axis].search(text):
                if placed.col not in candidates[axis]:
                    candidates[axis].append(placed.col)
    for x in sorted(candidates["x"]):
        if x + 1 in candidates["y"] and x + 2 in candidates["z"]:
            return {"x": x, "y": x + 1, "z": x + 2}
    # No adjacent triple: accept one unambiguous candidate each, in order.
    if all(len(candidates[a]) == 1 for a in AXES):
        cols = [candidates[a][0] for a in AXES]
        if len(set(cols)) == 3 and cols == sorted(cols):
            return dict(zip(AXES, cols))
    return None


# `Location` and `Peak voxel` head the coordinate columns in real papers as
# often as `Coordinates` does, and neither says the word. The body check is
# what makes accepting them safe: a `Location` column holding region names is
# one column wide and never reaches here.
_SPANS_COORDS = re.compile(
    r"coord|\bMNI\b|talairach|\bTAL\b|stereotax|\bpeak\b|\bloc(?:ation|us)\b"
    r"|\bvoxel\b|\bsite\b|x\s*[,/ ]\s*y\s*[,/ ]\s*z", re.I)


def spanned_axis_columns(grid: Grid) -> Optional[Dict[str, int]]:
    """Three columns under one `MNI coordinates` header that names no axes.

    Six of the seventeen real tables in the uncertain band head their
    coordinates once, spanning three columns, and never write x, y and z at
    all. The span says which columns they are; the body says whether the
    reading is sane, so the columns are only accepted when most rows put three
    numbers there and those numbers fit in a head.
    """
    for placed in header_cells(grid):
        if placed.cell.colspan != 3 or not _SPANS_COORDS.search(placed.cell.text):
            continue
        cols = list(placed.cols)
        if _columns_hold_coordinates(grid, cols):
            return dict(zip(AXES, cols))
    return None


def _columns_hold_coordinates(grid: Grid, cols: Sequence[int]) -> bool:
    """Whether three columns actually read as coordinates in the body.

    A header row that spans, followed by a sub-header row with only the spanned
    cells in it, lands those sub-headers at the left edge instead of under the
    span: `x | y | z` registers at columns 0, 1, 2, where column 0 is the
    region name. The axis names are then found in the wrong place and the
    reader quietly returns nothing. The body settles it.
    """
    good = total = 0
    for row in grid.body_rows():
        by_col = {c: pl.cell for pl in row for c in pl.cols}
        vals = [as_number(by_col.get(c, Cell()).text) for c in cols]
        if all(v is None for v in vals):
            continue
        total += 1
        if all(v is not None for v in vals) and in_head(vals):
            good += 1
    return bool(total) and good >= 1 and good >= 0.5 * total


def packed_columns(grid: Grid, blanks: frozenset = frozenset()) -> list[int]:
    """Every column whose cells each hold a whole coordinate triple.

    A cell whose text, lowercased, is in `blanks` counts as empty: a contrast
    with no peak in a region prints `-` or `n.s.` where its triple would be.

    47% of pdf tables and ~5% elsewhere write coordinates this way. A column
    qualifies when most of its non-empty body cells parse as a triple.

    Several at once is a real shape, not a curiosity: a table may give each
    brain region or each contrast a column and put a whole triple in every
    cell, so one row holds a peak per column. Taking only the leftmost lost
    every other column of 157 tables that the old filter kept.
    """
    hits: Dict[int, int] = {}
    total: Dict[int, int] = {}
    for row in grid.body_rows():
        # A row with no numbers anywhere is a header or a banner, whatever it
        # is tagged. Counting one against the column's total meant a table with
        # a single peak and an unmarked header never cleared the ratio.
        if not any(as_number(p.cell.text) is not None or triples_in(p.cell.text)
                   for p in row if not p.cell.is_filler):
            continue
        for placed in row:
            if placed.cell.is_filler or not placed.cell.text.strip():
                continue
            if placed.cell.text.strip().lower() in blanks:
                continue
            total[placed.col] = total.get(placed.col, 0) + 1
            if triples_in(placed.cell.text):
                hits[placed.col] = hits.get(placed.col, 0) + 1
    # Two rows of evidence, unless the column's own header names coordinates:
    # a single triple under `Talairach coordinates (mm)` is not a coincidence,
    # and a table with one peak in it is a table papers write.
    best = [c for c, n in hits.items()
            if n >= 0.6 * total.get(c, 1)
            and (n >= 2 or _SPANS_COORDS.search(_column_header_text(grid, c)))]
    return sorted(best)


#: What a cell prints where a contrast has no peak.
_NO_PEAK = frozenset({"-", "–", "—", "−", "n.s.", "ns", "n.s", "n/a", "na"})
# Coordinate words a column of triples may be headed by. `x, y, z` alone is not
# one: `Direction (x, y, z)` heads unit vectors.
_COORD_WORDS = re.compile(
    r"coord|\bMNI\b|talairach|\bTAL\b|stereotax|\bpeak\b|\bloc(?:ation|us)\b"
    r"|\bvoxel\b|\bsite\b", re.IGNORECASE)


def coordinate_blocks(grid: Grid) -> list[tuple[int, int]]:
    """Every block of coordinate columns in the table, as (first, last) column, left to right.

    `extract` reads one block; a table that prints two contrasts side by side has
    two, and a consumer that numbers them needs every one. The blocks are a
    function of the table alone -- its header and its body -- never of what was
    read from it, so a block's number is the same in every reading of the table.

    A block is, in this order of precedence where two would overlap:

    * three columns the header names x, y and z (the x column first, the z
      column last, so a header cell spanning two columns widens the block). A
      header row placed one column left of its columns -- a sub-header with no
      cell under the label column -- is read one column right;
    * a header spanning three columns with a word for coordinates (six for two
      blocks, and so on), or the columns right of it when the span is placed one
      column left;
    * three adjacent columns outside those, which the header does not name,
      whose body prints whole-millimetre coordinates there and a negative x
      somewhere: the statistics left of a block (BA, k) are never negative, and
      in most tables some x is;
    * one column of whole triples that read as millimetres (`_packs_millimetres`),
      `-` and `n.s.` counting as empty. Beside any
      of the above, or beside a column of triples whose header says coordinates,
      such a column needs a header that says coordinates too: a Brodmann column
      prints `39/40/7`, and a region label `(-42, 18, 6)`, as triples.

    Every three-column block holds millimetre-like values in a head in most rows
    that print numbers there (`_holds_millimetres`). Empty when the table has none.
    """
    spanned = set()
    for placed in header_cells(grid):
        width = placed.cell.colspan
        if width % 3 or not _SPANS_COORDS.search(placed.cell.text):
            continue
        for col in (placed.col, placed.col + 1):
            starts = range(col, col + width, 3)
            if all(_holds_millimetres(grid, range(x, x + 3)) for x in starts):
                spanned.update((x, x + 2) for x in starts)
                break
    axes = axis_columns(grid)
    listed = []
    if axes and _holds_millimetres(grid, list(axes.values())):
        listed.append((axes["x"], axes["z"]))
    triples: list[tuple[int, int]] = []
    for candidates in (sorted(_named_triples(grid)), sorted(spanned), listed):
        for block in candidates:
            if not any(_overlap(block, other) for other in triples):
                triples.append(block)
    triples += _body_triples(grid, triples)
    packed = [c for c in packed_columns(grid, _NO_PEAK)
              if not any(first <= c <= last for first, last in triples)
              and _packs_millimetres(grid, c)]
    words = [c for c in packed if _COORD_WORDS.search(_column_header_text(grid, c))]
    if triples or words:
        packed = words
    elif any(_SPANS_COORDS.search(_column_header_text(grid, c)) for c in packed):
        packed = [c for c in packed if _SPANS_COORDS.search(_column_header_text(grid, c))]
    return sorted(triples + [(c, c) for c in packed])


def block_points(row: Sequence[Placed], block: tuple[int, int], width: Optional[int] = None,
                 pairs: bool = False) -> List[Tuple[float, float, float]]:
    """The coordinates one body row prints in one of `coordinate_blocks`' blocks.

    A one-column block holds whole triples (`triples_in`, with `pairs` as its header allows); a
    wider one holds three cells, the x, y and z values, whatever columns each spans. A row that
    leaves any of the three empty or not a number, or whose three lie outside a head
    (`in_head`: a cluster size read as x, s2p276vspvr4), prints no point there. Given the table's `width`, a row one cell short whose values
    sit one column left is read there.
    """
    first, last = block
    if first == last:
        return [t for p in row if p.col == first and not p.cell.is_filler
                for t in triples_in(p.cell.text, pairs)]
    values = _block_values(row, first, last)
    if width is not None and first > 0 and not _whole_point(values):
        # A row one cell short of the table, its values one column left (tnxm67bvypkq:
        # `Left IFG | -45 | 9 | 6 | -0.66 | ` under `| Voxels | x | y | z | r`; yijphkvvhclv, whose
        # cells span two columns). Not when one column right holds a point too: there the row is
        # off by half a cell and either could be it (4ursrs45vjit, where left reads Voxels | x | y).
        filled = [p.col for p in row if not p.cell.is_filler and p.cell.text.strip()]
        left = _block_values(row, first - 1, last - 1)
        right = _block_values(row, first + 1, last + 1)
        if filled and max(filled) < width - 1 and _whole_point(left) and not _whole_point(right):
            values = left
    return [tuple(values)] if len(values) == 3 and None not in values and in_head(values) else []


def _block_values(row: Sequence[Placed], first: int, last: int) -> list:
    return [as_number(p.cell.text) for p in row if first <= p.col <= last]


def _whole_point(values: Sequence[Optional[float]]) -> bool:
    return (len(values) == 3 and None not in values
            and all(float(v).is_integer() for v in values) and in_head(values))


def printed_points(grid: Grid) -> List[Tuple[float, float, float]]:
    """Every coordinate the table prints: each body row's points in each block, top to bottom."""
    blocks, width = coordinate_blocks(grid), grid.width()
    pairs = {b: b[0] == b[1] and names_coordinates(grid, b[0]) for b in blocks}
    return [point for row in grid.body_rows() for block in blocks
            for point in block_points(row, block, width, pairs[block])]


def _packs_millimetres(grid: Grid, col: int) -> bool:
    """Whether a column's triples read as millimetres: mostly whole, or some 10 or more.

    A statistic cell can print three numbers: `4.59; 2.96 (0.42)` (max; mean (SD))
    and `1.02 (0.94-1.11)` (an odds ratio and its interval) both read as triples,
    and so does a unit vector, `(0.32,-0.71,-0.47)`. None is whole, none reaches 10.
    """
    trios = [trio for row in grid.body_rows() for placed in row if placed.col == col
             for trio in triples_in(placed.cell.text)]
    whole = sum(all(float(v).is_integer() for v in trio) for trio in trios)
    return bool(trios) and (
        whole >= 0.5 * len(trios) or any(abs(v) >= 10 for trio in trios for v in trio))


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def axis_blocks(grid: Grid) -> list[tuple[int, int, int]]:
    """The x, y and z columns of every block the header names, body aside, left to right.

    x, y and z in adjacent cells of one header row: adjacent cells, not adjacent columns, since
    an axis cell may span two columns (`x | <2:y | <2:z`, 4cifdvj3yabt's supplement). A block
    no row fills is still named: a contrast with no peaks prints its header and nothing under it.
    """
    by_row: dict[int, list[Placed]] = {}
    for placed in header_cells(grid):
        by_row.setdefault(placed.row, []).append(placed)
    out = []
    for cells in by_row.values():
        cells = sorted(cells, key=lambda p: p.col)
        named = [next((axis for axis in AXES if _AXIS[axis].match(_unmarked(p.cell.text))
                       or _AXIS_SUFFIX[axis].search(_unmarked(p.cell.text))), None) for p in cells]
        out += [tuple(p.col for p in cells[i:i + 3]) for i in range(len(cells) - 2)
                if named[i:i + 3] == list(AXES)
                and cells[i + 1].col == cells[i].col + cells[i].cell.colspan
                and cells[i + 2].col == cells[i + 1].col + cells[i + 1].cell.colspan]
    return sorted(set(out))


def _named_triples(grid: Grid) -> set[tuple[int, int]]:
    """`axis_blocks` where the body holds coordinates, as (x column, z column)."""
    starts = axis_blocks(grid)
    held = {axes for axes in starts if _holds_millimetres(grid, axes)}
    moved = {tuple(c + 1 for c in axes) for axes in starts
             if _holds_millimetres(grid, [c + 1 for c in axes])}
    # A header row placed one column left is read one column right, only when that places
    # every block it names.
    if len(held) < len(starts) and len(moved) == len(starts):
        held = moved
    return {_settled(grid, axes) for axes in held}


def _settled(grid: Grid, axes: Sequence[int]) -> tuple[int, int]:
    """A named block's (x, z) columns, one column over when the header sits one column off its
    data: the named columns then print a statistic (`4.99`, `6.13`) where a millimetre count goes,
    and exactly one neighbouring window prints whole millimetres (pppra223j7gf, ljcuwdwfr55n).
    Columns of half millimetres stay where the header puts them (te3ohim2elrh)."""
    if _holds_millimetres(grid, axes, whole=True) or _half_millimetres(grid, axes):
        return axes[0], axes[2]
    shifts = [d for d in (-1, 1) if min(axes) + d >= 0
              and _holds_millimetres(grid, [c + d for c in axes], whole=True)]
    d = shifts[0] if len(shifts) == 1 else 0
    return axes[0] + d, axes[2] + d


def _body_triples(grid: Grid, taken: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Columns outside `taken` printing whole coordinates, some x negative, left to right."""
    out: list[tuple[int, int]] = []
    for x in range(max(0, grid.width() - 2)):
        block = (x, x + 2)
        if any(_overlap(block, other) for other in [*taken, *out]):
            continue
        if (_holds_millimetres(grid, range(x, x + 3), whole=True) and _negative_somewhere(grid, x)
                and not _spanned_within(grid, range(x, x + 3))):
            out.append(block)
    # A block of one hemisphere prints no negative x. Beside a block found above, it is one when
    # the three columns left of it hold what the three left of that block hold, not all whole
    # numbers, and its own values are a hemisphere's: x of one sign, mostly two digits
    # (owlax3d66mof: `L | 12 | 3.34 | x | y | z | R | 38 | -2.13 | x | y | z`). Columns of small
    # counts beside counts (j73sjuwddj7o, oi4xam7i5lgt) are no block.
    for x in range(3, max(0, grid.width() - 2)):
        block = (x, x + 2)
        if any(_overlap(block, other) for other in [*taken, *out]):
            continue
        left = [_column_kind(grid, x - j) for j in (1, 2, 3)]
        if (left != ["whole"] * 3 and _one_hemisphere(grid, x)
                and _holds_millimetres(grid, range(x, x + 3), whole=True)
                and not _spanned_within(grid, range(x, x + 3))
                and any(b[0] >= 3 and b[1] - b[0] == 2 and
                        [_column_kind(grid, b[0] - j) for j in (1, 2, 3)] == left for b in out)):
            out.append(block)
    return sorted(out)


def _one_hemisphere(grid: Grid, x: int) -> bool:
    """Whether a block's x column, in two rows or more, is all of one sign and its values mostly
    two digits or more (a legend row in a sheet's margin, jxztb2a2rwwn, is none)."""
    values = [as_number(p.cell.text) for row in grid.body_rows() for p in row
              if x <= p.col <= x + 2 and not p.cell.is_filler]
    values = [v for v in values if v is not None]
    xs = [as_number(p.cell.text) for row in grid.body_rows() for p in row
          if p.col == x and not p.cell.is_filler]
    xs = [v for v in xs if v]
    return (len(xs) >= 2 and (all(v > 0 for v in xs) or all(v < 0 for v in xs))
            and sum(abs(v) >= 10 for v in values) >= 0.5 * len(values))


def _column_kind(grid: Grid, col: int) -> str:
    """What most body cells in a column print: `whole`, `decimal`, `text` or `empty`."""
    kinds = collections.Counter()
    for row in grid.body_rows():
        for placed in row:
            if placed.col == col and not placed.cell.is_filler:
                text = placed.cell.text.strip()
                v = as_number(text)
                kinds["empty" if not text else "text" if v is None
                      else "whole" if float(v).is_integer() else "decimal"] += 1
    kinds.pop("empty", None)
    return kinds.most_common(1)[0][0] if kinds else "empty"


def _spanned_within(grid: Grid, cols: Sequence[int]) -> bool:
    """Whether a body cell covers two of these columns: they then print fewer than three values,
    and reading them as x, y, z reads one value twice."""
    return any(sum(c in placed.cols for c in cols) > 1
               for row in grid.body_rows() for placed in row)


def _negative_somewhere(grid: Grid, col: int) -> bool:
    for row in grid.body_rows():
        for placed in row:
            if placed.col == col:
                v = as_number(placed.cell.text)
                if v is not None and v < 0:
                    return True
    return False


def _holds_millimetres(grid: Grid, cols: Sequence[int], whole: bool = False) -> bool:
    """Whether most body rows printing numbers in these columns print a coordinate there.

    `whole` asks for whole millimetres, which a Z or t column never prints.

    Stricter than `_columns_hold_coordinates`, which `extract` uses only after the
    header names the axes: a `Peak` or `Voxel level` header spans Z and p columns,
    and `4.80 | <0.001 | 0.03` fits in a head but is no millimetre count.
    """
    good = total = 0
    for row in grid.body_rows():
        by_col = {c: placed.cell for placed in row for c in placed.cols}
        values = [as_number(by_col[c].text) if c in by_col else None for c in cols]
        if all(v is None for v in values):
            continue
        total += 1
        good += (all(_looks_like_a_coordinate(v) and (not whole or float(v).is_integer())
                     for v in values) and in_head(values))
    return good > 0 and good >= 0.5 * total


def _half_millimetres(grid: Grid, cols: Sequence[int]) -> bool:
    """Whether every body row printing numbers in these columns prints a coordinate in half
    millimetres, some of them halves (te3ohim2elrh: `12 | -19.5 | -2.5`). Every row: a column
    of t scores lands on a half often enough to pass for most (sswdr3hqwqc4)."""
    rows = []
    for row in grid.body_rows():
        by_col = {c: placed.cell for placed in row for c in placed.cols}
        values = [as_number(by_col[c].text) if c in by_col else None for c in cols]
        if any(v is not None for v in values):
            rows.append(values)
    return bool(rows) and all(
        None not in values and in_head(values) and all(float(2 * v).is_integer() for v in values)
        for values in rows) and any(not float(v).is_integer() for values in rows for v in values)


def names_coordinates(grid: Grid, col: int) -> bool:
    """Whether a column's header names coordinates (`MNI (x, y, z)`, `Peak MNI coordinates`,
    `Max t value locations`)."""
    text = _column_header_text(grid, col)
    return bool(_SPANS_COORDS.search(text) or re.search(r"\blocations\b", text, re.I))


def _column_header_text(grid: Grid, col: int) -> str:
    """Every header cell covering a column, outermost first.

    A column under `#<3:MNI coordinates` and `#x` belongs to both, and the unit
    or the statistic name usually sits in the outer one.

    Uses the same stand-in as `header_cells`, so a table whose header is
    written in <td> still has one. Reading only marked headers meant the
    statistic named in `T-stat` was invisible on exactly those tables.
    """
    parts = []
    for placed in header_cells(grid):
        if col in placed.cols and placed.cell.text.strip():
            parts.append(placed.cell.text.strip())
    return " ".join(parts)


def _statistic_columns(grid: Grid, skip: Sequence[int],
                       context: str = "") -> List[Tuple[int, str]]:
    """Columns holding a statistic, and which one.

    The header names it on 44% of real tables. Another 4% name it only in a
    footnote -- "Values shown are T statistics" -- and for those the column is
    still identifiable: it is the numeric column left over once the coordinates
    and the extent are claimed. Reading the footnote recovers the type without
    guessing, so it is done here rather than left to a model.
    """
    numeric = set(_numeric_columns(grid, skip))
    out = []
    for col in range(grid.width()):
        if col in skip or col not in numeric:
            continue
        kind = fields.statistic_type(_column_header_text(grid, col))
        if kind:
            out.append((col, kind))
    if out or not context:
        return out
    # Only a sentence that says what the VALUES are counts. "The statistical
    # threshold was set at p<0.05" names a threshold, not the column's
    # statistic, and reading it as one both invented a P type and claimed the
    # cluster-size column as the statistic, losing the extent with it.
    kind = claimed_statistic(context)
    if not kind:
        return out
    for col in _numeric_columns(grid, skip):
        if _EXTENT.search(_column_header_text(grid, col)):
            continue
        return [(col, kind)]
    return out


def _unnamed_value_column(grid: Grid, skip: Sequence[int]) -> Optional[int]:
    """A leftover numeric column holding a statistic of unstated kind.

    Papers head these "Value", or leave them blank, on roughly half of real
    tables. The number is printed, so a reader can report it; what it cannot do
    is name it. Reporting the value with a null type is the honest answer, and
    it is what the curated labels do.
    """
    cols = [c for c in _numeric_columns(grid, skip)
            if not _EXTENT.search(_column_header_text(grid, c))]
    return cols[0] if len(cols) == 1 else None


def claimed_statistic(context: str) -> Optional[str]:
    """The statistic a footnote says the values ARE, or None.

    Narrow on purpose. "The statistical threshold was set at p<0.05" names a
    threshold, and a footer often carries both that and a real claim, so a
    reader that takes any statistic mention picks the wrong one.
    """
    claim = _VALUES_ARE.search(context or "")
    if not claim:
        return None
    named = next((g for g in claim.groups() if g), None)
    return fields.statistic_type(named) if named else None


def _numeric_columns(grid: Grid, skip: Sequence[int]) -> List[int]:
    """Columns whose body cells are mostly numbers, left to right."""
    hits: Dict[int, int] = {}
    total: Dict[int, int] = {}
    for row in grid.body_rows():
        for placed in row:
            if placed.cell.is_filler or not placed.cell.text.strip():
                continue
            total[placed.col] = total.get(placed.col, 0) + 1
            if as_number(placed.cell.text) is not None:
                hits[placed.col] = hits.get(placed.col, 0) + 1
    return [c for c in sorted(hits)
            if c not in skip and hits[c] >= 0.6 * total.get(c, 1)]


def _extent_column(grid: Grid, skip: Sequence[int]) -> Optional[int]:
    for col in range(grid.width()):
        if col in skip:
            continue
        if _EXTENT.search(_column_header_text(grid, col)):
            return col
    return None


def _row_label(row: Sequence[Placed], skip: Sequence[int]) -> str:
    """The row's own name, inheriting through a rowspan.

    A row whose region cell is covered from above belongs to that region, so a
    filler resolves to the text covering it rather than to nothing.
    """
    for placed in row:
        if placed.col in skip:
            continue
        text = placed.cell.covers if placed.cell.is_filler else placed.cell.text
        if text.strip() and as_number(text) is None:
            return text.strip()
    return ""


def is_section(row: Sequence[Placed], width: int) -> bool:
    """A banner row: one piece of text and nothing else on the row.

    Both renderings count -- a lone full-width cell, and a partial span with the
    rest of the row empty or filled. The second form is 1% of real tables and
    the synthetic generator never produced it.
    """
    texts = [p for p in row if not p.cell.is_filler and p.cell.text.strip()]
    if len(texts) != 1:
        return False
    cell = texts[0].cell
    if as_number(cell.text) is not None:
        return False
    # A row whose region, side and statistic are all blank but whose
    # coordinate cell is filled has exactly one piece of text, and that text
    # is not a number -- so it looked like a banner and its point was lost.
    if triples_in(cell.text):
        return False
    return cell.colspan > 1 or len(row) == 1 or all(
        p.cell.is_filler or not p.cell.text.strip() for p in row if p is not texts[0])


def extract(text_or_grid, caption: str = "", footer: str = "",
            abstract: str = "") -> Result:
    """Everything the table itself determines. Grouping is left to a model."""
    grid = parse(text_or_grid) if isinstance(text_or_grid, str) else text_or_grid
    res = Result()
    res.space = fields.visible_space(grid.render(), caption, footer, abstract)

    # The named columns win unless a spanning header disagrees and the body
    # sides with the span. Checking the named columns on their own would
    # reject thirteen tables that read correctly, so the check only settles a
    # disagreement.
    axes = axis_columns(grid)
    spanned = spanned_axis_columns(grid)
    if axes and spanned and axes != spanned \
            and not _columns_hold_coordinates(grid, list(axes.values())):
        axes = spanned
    axes = axes or spanned
    packed = [] if axes else packed_columns(grid)
    res.axis_columns, res.packed_columns = axes, packed
    paired = {c for c in packed if names_coordinates(grid, c)}
    coord_cols = list(axes.values()) if axes else list(packed)
    if not coord_cols:
        return res

    stat_cols = _statistic_columns(
        grid, coord_cols, " ".join([caption or "", footer or ""]))
    ext_col = _extent_column(grid, coord_cols + [c for c, _ in stat_cols])
    if not stat_cols:
        loose = _unnamed_value_column(
            grid, coord_cols + ([ext_col] if ext_col is not None else []))
        if loose is not None:
            stat_cols = [(loose, None)]
    res.measure = fields.cluster_measure(
        _column_header_text(grid, ext_col)) if ext_col is not None else None

    width = grid.width()
    all_header = grid.all_header_rows()
    for r, row in enumerate(grid.resolve()):
        if is_header_row(row) and not all_header:
            continue
        if all_header and not any(as_number(p.cell.text) is not None for p in row):
            continue
        if is_section(row, width):
            label = next(p.cell.text.strip() for p in row
                         if not p.cell.is_filler and p.cell.text.strip())
            res.sections.append((r, label))
            continue
        by_col: Dict[int, Cell] = {}
        for placed in row:
            for c in placed.cols:
                by_col.setdefault(c, placed.cell)
        triples = _coords_from_row(by_col, axes, packed, paired)
        if not triples:
            continue
        stat_type = stat_val = None
        for col, kind in stat_cols:   # kind is None for an unnamed value column
            v = as_number(by_col.get(col, Cell()).text)
            if v is None:
                nums = numbers_in(by_col.get(col, Cell()).text)
                v = nums[-1] if nums else None
            if v is not None:
                stat_type, stat_val = kind, v
                break
        extent = as_number(by_col.get(ext_col, Cell()).text) if ext_col is not None else None
        label = _row_label(row, coord_cols)
        for xyz in triples:
            point = Point(*xyz, statistic_type=stat_type, statistic_value=stat_val,
                          extent=extent, row=r, label=label)
            if fields.sign_agrees(point.x, label) is False:
                res.sign_disagreements += 1
            res.points.append(point)
    return res


def in_head(xyz: Sequence[float]) -> bool:
    """Whether a triple could be a brain coordinate at all."""
    return all(abs(v) <= LIMITS[a] for a, v in zip(AXES, xyz))


def _coords_from_row(by_col: Dict[int, Cell], axes, packed,
                     paired: frozenset = frozenset()) -> List[Tuple[float, float, float]]:
    """Every coordinate the row states -- usually one, sometimes several.

    A cluster with more than one peak is written `-8/12//-6 | 56/48/52 |
    38/48/30`: one row, three points, the axes still in their own columns.
    Reading only the whole cell lost all three.
    """
    if axes:
        parts = []
        for axis in AXES:
            cell = by_col.get(axes[axis])
            if cell is None:
                return []
            vals = [as_number(t) for t in _SPLIT.split(cell.text) if t.strip()]
            if not vals or any(v is None for v in vals):
                return []
            parts.append(vals)
        if len({len(v) for v in parts}) != 1:
            return []
        out = [tuple(v[i] for v in parts) for i in range(len(parts[0]))]
        return [xyz for xyz in out if in_head(xyz)]
    out = []
    for col in (packed or []):
        cell = by_col.get(col)
        if cell is not None:
            out.extend(triples_in(cell.text, col in paired))
    return out
