"""Faults with a known answer in tool results: the rules and the changes.

The public home of what ``agentverify.cassette.mutate`` holds::

    from agentverify.faults import ToolResultMutation, mutate_cassette, set_field, swap_fields

Provisional until 1.1: names and shapes may still change in a 1.x release.
"""

from agentverify.cassette.mutate import (
    AppliedMutation,
    Change,
    ToolResultMutation,
    drop_field,
    duplicate_item,
    error_as_success,
    mutate_cassette,
    replace_field,
    replace_text,
    set_field,
    shift_time,
    swap_fields,
)

__all__ = [
    "AppliedMutation",
    "Change",
    "ToolResultMutation",
    "drop_field",
    "duplicate_item",
    "error_as_success",
    "mutate_cassette",
    "replace_field",
    "replace_text",
    "set_field",
    "shift_time",
    "swap_fields",
]
