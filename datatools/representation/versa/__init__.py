"""Implementation of the VERSA language."""

__all__ = [
    "config",
    "VERSASchema",
    "add_names",
    "add_simplified_names",
    "play_left_to_right",
    "statsbomb",
    "condition",
    "config",
    "handler",
    "schema",
    "validator",
]

from . import config, statsbomb, bepro, wyscout
from .config import actiontypes_df, priority_map, actiontypes, results, simplify_versa_map, simply_actiontypes, field_length, field_width, simply_actiontypes_df
from .schema import VERSASchema
from .validator import Validator
from .utils import add_names, add_simplified_names, play_left_to_right

try:
    from . import kloppy
except ImportError:
    pass
