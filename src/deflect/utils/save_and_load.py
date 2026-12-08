"""Adapter-only state dict + safetensors I/O. Mirrors :mod:`peft.utils.save_and_load`.

An adapter's state dict covers exactly the modules saved with it, each under
``<adapter>.<section>.<path>``:

* ``layers.<block path>.<module>`` — what each swapped-in layer owns, plus the
  pretrained submodules its config unfreezes (``BaseTuner.adapter_modules``);
* ``aux.<name>`` — the tuner's auxiliary modules;
* ``modules_to_save.<module path>`` — base-model submodules named in
  ``modules_to_save``.

Filename divergence from PEFT (deliberate, for sibling-package coexistence):

    deflect_model.safetensors  (peft: adapter_model.safetensors)
    deflect_model.bin          (peft: adapter_model.bin)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from .other import modules_to_save

# Naming follows PEFT's convention: ``WEIGHTS_NAME`` is the .bin (torch) file,
# ``SAFETENSORS_WEIGHTS_NAME`` is the safetensors file.
WEIGHTS_NAME = "deflect_model.bin"
SAFETENSORS_WEIGHTS_NAME = "deflect_model.safetensors"
# Back-compat alias for code that imported the old name (deprecated).
WEIGHTS_NAME_PT = WEIGHTS_NAME
MODULES_TO_SAVE = "modules_to_save"
ADAPTER_SECTIONS = ("layers", "aux", MODULES_TO_SAVE)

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
    returned under adapter-scoped keys (see the module docstring).

    If ``state_dict`` is provided it is treated like PEFT's: a *full model*
    state dict (the kind ``nn.Module.state_dict()`` produces, keyed by module
    path) from which the adapter params are extracted — useful when the caller
    collected weights through a different path (e.g. DeepSpeed). An already
    adapter-scoped dict is also accepted.
    """
    name = adapter_name or model.active_adapter
    items = _adapter_items(model, name)
    if state_dict is None:
        return scoped_state_dict(items, prefix=f"{name}.")

    # Look each adapter value up under its real module path in a full
    # ``model.state_dict()``, falling back to the adapter-scoped key.
    module_paths = {id(m): p for p, m in model.named_modules()}
    out: dict[str, Any] = {}
    for key, module in items:
        for sub_key in module.state_dict():
            adapter_key = f"{name}.{key}.{sub_key}"
            value = state_dict.get(f"{module_paths[id(module)]}.{sub_key}", state_dict.get(adapter_key))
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

    Raises:
        ValueError: if a key uses a section other than those in the module
            docstring, e.g. a checkpoint written by deflect 0.1.x.
    """
    name = adapter_name or model.active_adapter
    scope = f"{name}."
    rewritten = {k.removeprefix(scope): v for k, v in _rewrite_adapter_prefix(state_dict, name).items()}
    _check_sections(rewritten)
    missing, unexpected = load_scoped_state_dict(_adapter_items(model, name), rewritten)
    return _IncompatibleKeys([scope + k for k in missing], [scope + k for k in unexpected])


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
    """Write ``state_dict`` as safetensors (if requested and installed), else as a torch ``.bin``."""
    save_directory = Path(save_directory)
    save_directory.mkdir(parents=True, exist_ok=True)
    if safe_serialization:
        try:
            from safetensors.torch import save_file
        except ImportError:
            pass
        else:
            save_file(_without_aliases(state_dict), str(save_directory / SAFETENSORS_WEIGHTS_NAME))
            return
    torch.save(state_dict, save_directory / WEIGHTS_NAME)


def load_deflect_weights(model: DeflectModel, path: str | Path, adapter_name: str) -> _IncompatibleKeys:
    """Load the adapter weights in ``path`` (safetensors preferred) into ``adapter_name``."""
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


def _adapter_items(model: DeflectModel, name: str) -> list[tuple[str, nn.Module]]:
    """``(key, module)`` for every module saved with adapter ``name``, keyed by section."""
    tuner = model.tuners[name]
    saved = ((f"{MODULES_TO_SAVE}.{path}", module) for path, module in modules_to_save(model.base_model, tuner.config))
    return [*tuner.adapter_modules(), *saved]


def _check_sections(state_dict: dict[str, Any]) -> None:
    """Reject adapter keys outside the known sections, naming the 0.2.0 layout change."""
    unknown = sorted(k for k in state_dict if k.partition(".")[0] not in ADAPTER_SECTIONS)
    if unknown:
        msg = (
            f"Unrecognized adapter checkpoint keys, e.g. {unknown[:3]}. deflect 0.2.0 stores adapter "
            f"weights under the sections {list(ADAPTER_SECTIONS)}; checkpoints written by deflect 0.1.x "
            "use the old layout and cannot be loaded. See 'Migrating from 0.1' in the README."
        )
        raise ValueError(msg)


def _without_aliases(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Clone tensors whose storage an earlier entry already uses (safetensors refuses aliasing).

    ``shared=True`` ties one HR projection across blocks, so its tensors appear
    under several keys. Loading writes each copy back into the same tied module.
    Mirrors PEFT's alias handling before a safetensors save.
    """
    seen: set[tuple[torch.device, int]] = set()
    out: dict[str, Any] = {}
    for key, tensor in state_dict.items():
        storage = (tensor.device, tensor.untyped_storage().data_ptr())
        out[key] = tensor.clone() if storage in seen else tensor
        seen.add(storage)
    return out


def _rewrite_adapter_prefix(state_dict: dict[str, Any], new_name: str) -> dict[str, Any]:
    """Rewrite ``<old>.<rest>`` → ``<new_name>.<rest>`` for the leading prefix only."""
    out: dict[str, Any] = {}
    for k, v in state_dict.items():
        _, sep, tail = k.partition(".")
        out[f"{new_name}.{tail}" if sep else k] = v
    return out
