"""Base config class. Mirrors :class:`peft.PeftConfig`.

Filename divergence: PEFT writes ``adapter_config.json``; we write
``deflect_config.json`` so a deflect adapter and a peft adapter can coexist
in the same directory.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .constants import CONFIG_NAME, TaskType


@dataclass
class DeflectConfig:
    """Base configuration for all DEFLECT methods.

    Mirrors :class:`peft.PeftConfig`. Concrete tuners subclass this and add
    method-specific fields (see :class:`deflect.TransportConfig`).

    Field semantics:

    * ``target_blocks``: deflect-specific. Block indices or strategy keyword
      (``'all'`` / ``'early'`` / ``'middle'`` / ``'late'``). Used by tuners
      that adapt whole transformer blocks.
    * ``target_modules``: PEFT-style submodule selector for sub-block tuners.
      Currently reserved (Transport tuner uses ``target_blocks`` instead).
    * ``layers_to_transform``: PEFT alias for ``target_blocks``. If both are
      set, ``target_blocks`` wins. Honored by Transport.
    * ``modules_to_save``: extra submodule names (matched on the base model)
      kept trainable beyond the adapter modules. Honored by ``DeflectModel``.
    * ``rank_pattern`` / ``alpha_pattern``: per-layer rank / scale overrides
      keyed by block index as string (``{"0": 8, "1": 16}``). Honored by
      Transport for ``rank_pattern``; ``alpha_pattern`` is reserved.
    * ``inference_mode``: when True, all adapter parameters are frozen after
      injection. Honored by ``DeflectModel``.
    * ``layers_pattern``: reserved for future hierarchical-backbone tuners.
    """

    deflect_type: str | None = None
    base_model_name_or_path: str | None = None
    revision: str | None = None
    task_type: str | None = None
    inference_mode: bool = False

    target_blocks: list[int] | str | None = field(
        default=None,
        metadata={"help": "Block indices to deflect, or a strategy keyword (e.g. 'early', 'all')."},
    )
    target_modules: list[str] | str | None = field(
        default=None,
        metadata={"help": "Submodule names/regex inside each block (reserved for sub-block tuners)."},
    )
    modules_to_save: list[str] | None = field(
        default=None,
        metadata={"help": "Submodule names on the base model to keep trainable beyond the adapters."},
    )
    layers_to_transform: list[int] | int | None = field(
        default=None,
        metadata={"help": "PEFT-compatible alias for target_blocks. target_blocks wins if both set."},
    )
    layers_pattern: str | None = field(
        default=None,
        metadata={"help": "Reserved for hierarchical-backbone tuners."},
    )
    rank_pattern: dict[str, int] = field(
        default_factory=dict,
        metadata={"help": "Per-block rank overrides keyed by block index as string."},
    )
    alpha_pattern: dict[str, float] = field(
        default_factory=dict,
        metadata={"help": "Reserved per-block scaling overrides."},
    )

    # ------------------------------------------------------------------ validation

    def __post_init__(self) -> None:
        if isinstance(self.modules_to_save, str):
            self.modules_to_save = [self.modules_to_save]
        self._validate_task_type()

    def _validate_task_type(self) -> None:
        if self.task_type is None:
            return
        valid = {v for k, v in vars(TaskType).items() if not k.startswith("_") and isinstance(v, str)}
        if self.task_type not in valid:
            msg = f"Unknown task_type {self.task_type!r}. Known: {sorted(valid)}"
            raise ValueError(msg)

    # ------------------------------------------------------------------ I/O

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_pretrained(self, save_directory: str | Path) -> None:
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)
        with (save_directory / CONFIG_NAME).open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path) -> DeflectConfig:
        path = Path(pretrained_model_name_or_path) / CONFIG_NAME
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeflectConfig:
        from .mapping import DEFLECT_TYPE_TO_CONFIG_MAPPING  # noqa: PLC0415 - mapping imports config (cycle)

        deflect_type = data.get("deflect_type")
        target_cls = DEFLECT_TYPE_TO_CONFIG_MAPPING.get(deflect_type, cls)
        valid_fields = {f.name for f in fields(target_cls)}
        unknown = [k for k in data if k not in valid_fields]
        if unknown:
            warnings.warn(
                f"Dropping unknown config fields for {target_cls.__name__}: {sorted(unknown)}",
                stacklevel=2,
            )
        return target_cls(**{k: v for k, v in data.items() if k in valid_fields})
