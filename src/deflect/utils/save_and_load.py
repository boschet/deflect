"""Adapter-only state dict + safetensors I/O. Mirrors :mod:`peft.utils.save_and_load`.

Filename divergence from PEFT (deliberate, for sibling-package coexistence):

    deflect_model.safetensors  (peft: adapter_model.safetensors)
    deflect_model.bin          (peft: adapter_model.bin)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

# Naming follows PEFT's convention: ``WEIGHTS_NAME`` is the .bin (torch) file,
# ``SAFETENSORS_WEIGHTS_NAME`` is the safetensors file.
WEIGHTS_NAME = "deflect_model.bin"
SAFETENSORS_WEIGHTS_NAME = "deflect_model.safetensors"
# Back-compat alias for code that imported the old name (deprecated).
WEIGHTS_NAME_PT = WEIGHTS_NAME

if TYPE_CHECKING:
    from ..deflect_model import DeflectModel


class _IncompatibleKeys(NamedTuple):
    missing_keys: list[str]
    unexpected_keys: list[str]


def get_deflect_model_state_dict(
    model: DeflectModel,
    state_dict: dict[str, Any] | None = None,
    adapter_name: str | None = None,
) -> dict[str, Any]:
    """Return only adapter parameters for the given (or active) adapter.

    If ``state_dict`` is provided, filter it down to keys belonging to the
    adapter (mirrors PEFT, where the caller may pass a pre-collected dict).
    """
    name = adapter_name or model.active_adapter
    own = model._tuners[name].state_dict(prefix=f"{name}.")
    if state_dict is None:
        return own
    return {k: v for k, v in state_dict.items() if k in own}


def set_deflect_model_state_dict(
    model: DeflectModel,
    state_dict: dict[str, Any],
    adapter_name: str | None = None,
) -> _IncompatibleKeys:
    """Load adapter weights. Returns missing/unexpected keys (PEFT parity).

    Tolerates a state dict saved under a different adapter name: the leading
    ``<saved_name>.`` prefix is rewritten to the active adapter's prefix.
    """
    name = adapter_name or model.active_adapter
    rewritten = _rewrite_adapter_prefix(state_dict, name)
    missing, unexpected = model._tuners[name].load_state_dict(rewritten, prefix=f"{name}.")
    return _IncompatibleKeys(missing, unexpected)


def save_deflect_weights(
    state_dict: dict[str, Any],
    save_directory: str | Path,
    safe_serialization: bool = True,
) -> None:
    save_directory = Path(save_directory)
    save_directory.mkdir(parents=True, exist_ok=True)
    if safe_serialization:
        try:
            from safetensors.torch import save_file

            save_file(state_dict, str(save_directory / SAFETENSORS_WEIGHTS_NAME))
            return
        except ImportError:
            pass
    torch.save(state_dict, save_directory / WEIGHTS_NAME)


def load_deflect_weights(model: DeflectModel, path: str | Path, adapter_name: str) -> _IncompatibleKeys:
    path = Path(path)
    safetensors_path = path / SAFETENSORS_WEIGHTS_NAME
    pt_path = path / WEIGHTS_NAME
    if safetensors_path.exists():
        from safetensors.torch import load_file

        sd = load_file(str(safetensors_path))
    elif pt_path.exists():
        sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    else:
        msg = f"No adapter weights found at {path}"
        raise FileNotFoundError(msg)
    return set_deflect_model_state_dict(model, sd, adapter_name)


def _rewrite_adapter_prefix(state_dict: dict[str, Any], new_name: str) -> dict[str, Any]:
    """Rewrite ``<old>.<rest>`` → ``<new_name>.<rest>`` for the leading prefix only."""
    out: dict[str, Any] = {}
    for k, v in state_dict.items():
        _, sep, tail = k.partition(".")
        out[f"{new_name}.{tail}" if sep else k] = v
    return out
