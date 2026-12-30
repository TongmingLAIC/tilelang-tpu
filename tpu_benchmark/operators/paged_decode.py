"""Grouped-query decode over the valid rows of a paged key-value cache."""
from .paged_device import run_paged as run

OPERATORS = {"paged_decode": run}
