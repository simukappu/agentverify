"""Old names kept for a while, with a warning that names the new one."""

from __future__ import annotations

import warnings


def deprecated(old: str, new: str, stacklevel: int = 3) -> None:
    warnings.warn(f"{old} is deprecated; use {new} instead. The old name will be removed in a future release.", DeprecationWarning, stacklevel=stacklevel)
