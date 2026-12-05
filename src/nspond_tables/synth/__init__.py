"""Synthetic tables built as Grids, so they render through the real serialiser."""

from .build import Table, Truth, TruthAnalysis, TruthPoint, build
from .column_groups import build_group_pair
from .empty import build_empty
from .label_columns import build_label_pair
from .mix import build_mixed
from .seeds import build_seed_pair
from .trainset import EMPTY_TARGET, Example, build_trainset, census, write_jsonl
from .weights import DEFAULT, Weights

__all__ = ["Table", "Truth", "TruthAnalysis", "TruthPoint", "build",
           "build_empty", "build_group_pair", "build_label_pair", "build_mixed", "build_seed_pair", "build_trainset", "census",
           "write_jsonl", "Example", "EMPTY_TARGET", "DEFAULT", "Weights"]
