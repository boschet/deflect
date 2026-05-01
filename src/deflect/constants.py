"""String constants. PEFT uses ``enum.Enum``; we use ``str`` constants for parity
without the import overhead. Names mirror :class:`peft.PeftType` and
:class:`peft.TaskType` so config strings are typo-safe.
"""

from __future__ import annotations

from typing import Final


class DeflectType:
    TRANSPORT: Final[str] = "TRANSPORT"


class TaskType:
    DETECTION: Final[str] = "DETECTION"
    FEATURE_EXTRACTION: Final[str] = "FEATURE_EXTRACTION"
