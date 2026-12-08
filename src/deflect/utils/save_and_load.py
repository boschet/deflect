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
# modules_to_save params are stored under ``<adapter>.modules_to_save.<module>.<param>``.
_MODULES_TO_SAVE = "modules_to_save"

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import nn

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

    With ``state_dict=None`` (the common case) the adapter's own values are
    returned under adapter-scoped keys (``<adapter>.<key>``, see
    :meth:`BaseTuner.adapter_modules`).

    If ``state_dict`` is provided it is treated like PEFT's: a *full model*
    state dict (the kind ``nn.Module.state_dict()`` produces, keyed by module
    path) from which the adapter params are extracted — useful when the caller
    collected weights through a different path (e.g. DeepSpeed). An already
    adapter-scoped dict is also accepted.

    Base submodules named in ``modules_to_save`` are persisted too, under
    ``<adapter>.modules_to_save.<module>.<param>`` keys read live from the model.
    """
    name = adapter_name or model.active_adapter
    items = list(model.tuners[name].adapter_modules())
    saved = _modules_to_save_state_dict(model, name)
    if state_dict is None:
        return {**scoped_state_dict(items, prefix=f"{name}."), **saved}

    # Look each adapter value up under its real module path in a full
    # ``model.state_dict()``, falling back to the adapter-scoped key.
    module_paths = {id(m): p for p, m in model.named_modules()}
    out: dict[str, Any] = dict(saved)
    for key, module in items:
        for sub_key in module.state_dict():
            adapter_key = f"{name}.{key}.{sub_key}"
            full_key = f"{module_paths[id(module)]}.{sub_key}"
            value = state_dict.get(full_key, state_dict.get(adapter_key))
            if value is not None:
                out[adapter_key] = value
    return out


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
    marker = f"{name}.{_MODULES_TO_SAVE}."
    tuner_sd = {k.removeprefix(f"{name}."): v for k, v in rewritten.items() if not k.startswith(marker)}
    saved_sd = {k: v for k, v in rewritten.items() if k.startswith(marker)}
    missing, unexpected = load_scoped_state_dict(model.tuners[name].adapter_modules(), tuner_sd)
    saved_missing, saved_unexpected = _load_modules_to_save(model, name, saved_sd, marker)
    return _IncompatibleKeys(
        [f"{name}.{k}" for k in missing] + saved_missing,
        [f"{name}.{k}" for k in unexpected] + saved_unexpected,
    )


def scoped_state_dict(modules: Iterable[tuple[str, nn.Module]], prefix: str = "") -> dict[str, Any]:
    """The state dicts of ``(key, module)`` pairs, each under ``<prefix><key>.``."""
    out: dict[str, Any] = {}
    for key, module in modules:
        out.update(module.state_dict(prefix=f"{prefix}{key}."))
    return out


def load_scoped_state_dict(
    modules: Iterable[tuple[str, nn.Module]], state_dict: dict[str, Any]
) -> tuple[list[str], list[str]]:
    """Inverse of :func:`scoped_state_dict` (without prefix): load each module from its scope.

    Returns ``(missing, unexpected)`` keys: a module's keys absent from
    ``state_dict``, and ``state_dict`` keys that no module consumed.
    """
    missing: list[str] = []
    consumed: set[str] = set()
    for key, module in modules:
        scope = f"{key}."
        sub = {k.removeprefix(scope): v for k, v in state_dict.items() if k.startswith(scope)}
        result = module.load_state_dict(sub, strict=False)
        missing.extend(f"{scope}{k}" for k in result.missing_keys)
        consumed.update(f"{scope}{k}" for k in sub if k not in result.unexpected_keys)
    return missing, [k for k in state_dict if k not in consumed]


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


def _modules_to_save_modules(model: DeflectModel, name: str) -> list[tuple[str, Any]]:
    """``(module_name, submodule)`` pairs the adapter marks trainable via ``modules_to_save``."""
    configured = model.peft_config[name].modules_to_save or []
    modules = dict(model.base_model.named_modules())
    return [(n, modules[n]) for n in configured if n in modules]


def _modules_to_save_state_dict(model: DeflectModel, name: str) -> dict[str, Any]:
    """Live values of the adapter's ``modules_to_save`` submodules, adapter-scoped."""
    out: dict[str, Any] = {}
    for module_name, module in _modules_to_save_modules(model, name):
        scope = f"{name}.{_MODULES_TO_SAVE}.{module_name}."
        for param_key, value in module.state_dict().items():
            out[f"{scope}{param_key}"] = value
    return out


def _load_modules_to_save(
    model: DeflectModel, name: str, state_dict: dict[str, Any], marker: str
) -> tuple[list[str], list[str]]:
    """Copy ``modules_to_save`` values into the live base submodules.

    Returns ``(missing, unexpected)`` keys, consistent with the tuner loader.
    """
    consumed: set[str] = set()
    missing: list[str] = []
    modules = dict(model.base_model.named_modules())
    for module_name, _ in _modules_to_save_modules(model, name):
        scope = f"{marker}{module_name}."
        sub = {k.removeprefix(scope): v for k, v in state_dict.items() if k.startswith(scope)}
        if not sub:
            continue
        consumed.update(f"{scope}{k}" for k in sub)
        result = modules[module_name].load_state_dict(sub, strict=False)
        missing.extend(f"{scope}{k}" for k in result.missing_keys)
    unexpected = [k for k in state_dict if k not in consumed]
    return missing, unexpected
