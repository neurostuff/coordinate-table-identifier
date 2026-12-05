"""Harvest the label-column twins' vocabulary from real training tables.

usage: PYTHONPATH=src python scripts/harvest_label_vocab.py OUT.py TRAIN.jsonl...

Reads only training rows (origin not "generated", source not synthetic) of the files given -- pass the
training pool, never an eval or benchmark set: a harvested string in a synthetic table would leak a
held-out paper into training. Writes a Python module of:

* RESULT_SETS: (header, labels, caption) of real tables whose target splits on a label column;
* LOBE_SETS: (header, ((form, lobe), ...)) of real tables whose label column names lobes and whose
  target keeps its runs in one analysis;
* LOBE_FORMS: {lobe: {form: count}}, every way a real table prints a lobe as a label cell or a section
  banner (the commoner form) -- the twins print these in a column;
* SIDE_SETS: (header, left form, right form) the same for hemispheres;
* KEEP_CAPTIONS: (caption, name) of real one-analysis tables whose analysis is named from the caption.

Filters drop what a reader cannot use: a caption with a glued run of words, a label cut short (a prefix of
another), a result header naming a place (a region column splits nothing unless it names seeds, ROIs or
networks), a side or lobe header that does not say side, hemisphere, lobe or location, and a one-word
caption name.

A label column: not a coordinate column, not numeric, 2-4 distinct values in contiguous runs over the
peak rows ("~" and a blank continue the value above), each value 2-40 characters with a letter.
"""
import collections
import json
import re
import sys

from nspond_tables import read

ANAT = re.compile(r"lobe|cortex|gyr|sulc|hemisph|cerebell|subcortic|frontal|pariet|tempor|occipit|limbic|"
                  r"insul|thalam|striat|cingul|precuneus|cuneus|amygdal|hippocamp|caudate|putamen|nucle|"
                  r"midbrain|pons|brain ?stem|region|white matter|gr[ae]y matter|fusiform|lingual|angular|"
                  r"precentral|postcentral|operculum|pole|lobule|\bba\s*\d|basal gangli|area\b", re.I)
SIDE = re.compile(r"^\s*(left|right|l|r|lh|rh)\b(\s*hemisphere|\s*side|\s*\([lr]\))?\s*$", re.I)
LOBES = [("subcortical", r"subcortic|basal ganglia"), ("cerebellum", r"cerebell"), ("limbic", r"limbic"),
         ("frontal", r"^\s*(pre)?frontal"), ("parietal", r"^\s*pariet"), ("temporal", r"^\s*tempor"),
         ("occipital", r"^\s*occipit")]
PACKED = re.compile(r"\(?\s*[-−–]?\d+(?:\.\d+)?\s*[,;\s]\s*[-−–]?\d+(?:\.\d+)?\s*[,;\s]\s*[-−–]?\d+(?:\.\d+)?\s*\)?")
NUM = re.compile(r"[-+−–]?\d+(?:\.\d+)?")
MARK = re.compile(r"(\^\{[^}]*\}|_\{[^}]*\}|[*†‡§¶]+|(?<=[a-z\)])[a-d]$)")


def clean(text):
    return re.sub(r"\s+", " ", MARK.sub("", text or "")).strip(" :;,")


LOBE_FORM = re.compile(r"(frontal|parietal|temporal|occipital|limbic|subcortical|cerebellum|cerebellar)"
                       r"( (lobe|lobes|cortex|regions?|areas?|structures?|system|clusters?))?", re.I)


def lobe_of(value):
    """The lobe a label names, when it is only a lobe word and a plain suffix ("Frontal lobe",
    "Subcortical regions", "CEREBELLUM"); None for anything more specific or mixed."""
    if not LOBE_FORM.fullmatch(value.strip()):
        return None
    hits = [lobe for lobe, pat in LOBES if re.search(pat, value.lower())]
    return hits[0] if len(hits) == 1 else None


def caption_head(caption):
    c = re.sub(r"^[\s|]*(supplementa\w*\s+)?(table|tab\.)\s*(s?\d+[a-z]?|[ivx]+)\s*[.:|-]?\s*", "",
               caption or "", flags=re.I)
    c = re.split(r"(?<=[a-z0-9)])\.\s", c.strip(" |"))[0].strip().rstrip(".")
    if not c or len(c) > 160 or re.search(r"supplementary (file|material)|\.pdf|\.docx|\S{26,}", c, re.I):
        return None
    return c


RESULT_HEADER_PLACE = re.compile(r"region|area|location|structure|anatom|lobe|hemi|side", re.I)
RESULT_HEADER_OK = re.compile(r"roi|seed|network|subregion|node", re.I)
PLACE_HEADER = re.compile(r"hemi|side|lat|l/r|left/right|lobe|location|anatom|division|region|area", re.I)
TASK_HEADER = re.compile(r"hand|foot|finger|stim|task|cond|contrast|group|field|identity|gyrus|vs\.?", re.I)


def cut_short(labels):
    """A label that is the start of another label's word: text cut at a cell edge."""
    low = [v.lower() for v in labels]
    return any(a != b and b.startswith(a) and len(a) >= 3 for a in low for b in low)


def banner_lobes(grid, found):
    """Lobes printed as a section banner: a row whose only text is one lobe."""
    for row in grid:
        texts = [clean(p.cell.text) for p in row if clean(p.cell.text) not in ("", "~")]
        if len(set(texts)) == 1 and not any(p.cell.header for p in row):
            lobe = lobe_of(texts[0])
            if lobe:
                found["lobe_forms"][lobe][texts[0]] += 1


def number(text):
    t = text.replace("−", "-").replace("–", "-").replace(" ", "")
    return float(t) if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", t) else None


def coordinate_rows(body):
    """{row index: [(column, (x, y, z))]} for adjacent numeric cells and packed cells."""
    out = collections.defaultdict(list)
    for i, row in enumerate(body):
        vals = [number(p.cell.text) for p in row]
        for j in range(len(vals) - 2):
            if None not in vals[j:j + 3]:
                out[i].append((j, tuple(round(v, 1) for v in vals[j:j + 3])))
        for j, p in enumerate(row):
            if PACKED.fullmatch(p.cell.text.strip()):
                out[i].append((j, tuple(round(float(v.replace("−", "-").replace("–", "-")), 1)
                                        for v in NUM.findall(p.cell.text))))
    return out


def harvest(r, found):
    grid = read.parse(r["table_serialised"]).resolve()
    banner_lobes(grid, found)
    head = [row for row in grid if row and all(p.cell.header for p in row)]
    body = [row for row in grid if row and not all(p.cell.header for p in row)]
    target = json.loads(r["target_json"])
    caption = caption_head(r["caption"])
    if len(target["analyses"]) == 1 and caption:
        name = clean(target["analyses"][0]["name"])
        if 3 <= len(name) <= 60 and name.lower() in caption.lower() and \
                (len(name.split()) >= 2 or re.search(r"[<>]|\bvs\b", name)):
            found["keep_captions"].add((caption, name))
    coords = coordinate_rows(body)
    if not coords or not head:
        return
    row_of = {}
    for i, hits in coords.items():
        for _, xyz in hits:
            row_of.setdefault(xyz, i)
    point_rows = [(ai, row_of.get(tuple(round(float(v), 1) for v in p[:3])))
                  for ai, a in enumerate(target["analyses"]) for p in a["points"]]
    point_rows = [(ai, i) for ai, i in point_rows if i is not None]
    if not point_rows:
        return
    coord_cols = {c for hits in coords.values() for j, xyz in hits for c in (j, j + 1, j + 2)}
    width = max(len(row) for row in body)
    for j in range(width):
        if j in coord_cols:
            continue
        values, last = {}, None
        for i, row in enumerate(body):
            text = clean(row[j].cell.text) if j < len(row) else ""
            if text in ("", "~"):
                text = last
            last = text
            if i in coords:
                values[i] = text
        seq = [values[i] for i in sorted(values)]
        if not seq or seq[0] is None:
            continue
        runs = [v for k, v in enumerate(seq) if k == 0 or v != seq[k - 1]]
        labels = list(dict.fromkeys(runs))
        if not 2 <= len(labels) <= 4 or len(runs) != len(labels) or len(seq) < len(labels) + 1:
            continue
        if any(not (2 <= len(v) <= 40) or not re.search(r"[A-Za-z]", v) or NUM.fullmatch(v) for v in labels):
            continue
        header = clean(head[-1][j].cell.text) if j < len(head[-1]) else ""
        if not (1 <= len(header) <= 30) or re.search(r"\b[xyz]\b|coordinat|mni|talairach", header, re.I):
            continue
        per = collections.defaultdict(set)
        for ai, i in point_rows:
            per[ai].add(values[i])
        split = not any(len(s) >= 2 for s in per.values())
        if split:
            if caption and not any(ANAT.search(v) or SIDE.match(v) for v in labels) and not cut_short(labels) \
                    and (not RESULT_HEADER_PLACE.search(header) or RESULT_HEADER_OK.search(header)):
                found["result_sets"].add((header, tuple(labels), caption))
            continue
        # The target keeps the column's runs together: a place column, if its header says so.
        if not PLACE_HEADER.search(header) or TASK_HEADER.search(header):
            continue
        if all(SIDE.match(v) for v in labels) and len(labels) == 2:
            left, right = sorted(labels, key=lambda v: not v.lower().startswith("l"))
            if left.lower().startswith("l") and right.lower().startswith("r"):
                found["side_sets"].add((header, left, right))
        else:
            lobes = [lobe_of(v) for v in labels]
            if None not in lobes and len(set(lobes)) == len(lobes):
                found["lobe_sets"].add((header, tuple(zip(labels, lobes))))
                for v, lobe in zip(labels, lobes):
                    found["lobe_forms"][lobe][v] += 1


def main():
    out, files = sys.argv[1], sys.argv[2:]
    found = collections.defaultdict(set)
    found["lobe_forms"] = collections.defaultdict(collections.Counter)
    seen = 0
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if r.get("kind") != "coordinates" or r.get("origin") == "generated" or \
                    str(r.get("source", "")).startswith(("synth", "generated")):
                continue
            seen += 1
            try:
                harvest(r, found)
            except Exception:       # a table the reader cannot resolve gives no vocabulary
                continue
    names = {"result_sets": "RESULT_SETS", "lobe_sets": "LOBE_SETS", "side_sets": "SIDE_SETS",
             "keep_captions": "KEEP_CAPTIONS"}
    forms = {lobe: dict(c.most_common()) for lobe, c in sorted(found.pop("lobe_forms").items())}
    lines = ['"""Harvested by scripts/harvest_label_vocab.py from %d real training tables in %s.\n\n'
             'Do not edit by hand: rerun the harvester."""\n' % (seen, ", ".join(f.split("/")[-1] for f in files))]
    for key, name in names.items():
        items = sorted(found[key])
        lines.append("%s = [\n%s]\n" % (name, "".join("    %r,\n" % (x,) for x in items)))
    lines.append("LOBE_FORMS = %r\n" % forms)
    open(out, "w").write("\n".join(lines))
    print({k: len(v) for k, v in found.items()}, "from", seen, "tables")


if __name__ == "__main__":
    main()
