"""Base classes for DEFLECT tuners. Mirrors :mod:`peft.tuners.tuners_utils`.

**Off-tree adapter constraint.** Tuner subclasses MUST inject their adapter
modules into the base model's submodule tree (e.g. swap into
``base_model.blocks[i]``). ``DeflectModel.parameters()`` and ``.to(device)``
walk the base model — adapter modules held *only* in ``self._injected`` would
not be discovered. ``BaseTuner`` itself is not an ``nn.Module``: this is a
deliberate simplification, valid only because every tuner satisfies the
in-tree-injection contract. Document deviations explicitly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Iterator

import torch.nn as nn

if TYPE_CHECKING:
    from ..config import DeflectConfig


class BaseTunerLayer(nn.Module):
    """Base for adapter modules attached to a single layer / block.

    Mirrors :class:`peft.tuners.tuners_utils.BaseTunerLayer`: the adapted module
    is kept as ``base_layer``. Subclasses set ``adapter_layer_names`` to the
    submodule paths that constitute the adapter; save/load uses them to filter the
    state dict.
    """

    adapter_layer_names: tuple[str, ...] = ()

    def __init__(self, base_layer: nn.Module) -> None:
        super().__init__()
        # The adapted module, frozen and registered so it stays in the module tree.
        self.base_layer = base_layer.requires_grad_(False)
        # Submodules of ``base_layer`` the adapter trains and saves alongside its own.
        self.trainable_base_names: tuple[str, ...] = ()
        self._enabled = True

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled

    # PEFT parity: layer-level merge hooks. No-ops by default; activation-space
    # tuners (Transport) cannot fuse into base weights.

    def merge(self, safe_merge: bool = False) -> None:
        del safe_merge

    def unmerge(self) -> None:
        return

    def get_base_layer(self) -> nn.Module:
        """Return the original (pre-adaptation) module."""
        return self.base_layer


class BaseTuner(ABC):
    """Owns adapter modules for one named adapter inside a wrapped base model.

    Mirrors :class:`peft.tuners.tuners_utils.BaseTuner`. Concrete tuners
    implement ``_inject``, ``remove``, and (optionally) ``merge``. Adapter
    modules MUST be reachable through the wrapped base model (see module
    docstring).
    """

    # Whether ``merge`` can fuse this adapter into the base weights. Activation-space
    # tuners (Transport) cannot, so ``DeflectModel.merge_and_unload`` refuses rather
    # than silently returning an un-adapted model. Weight-space tuners set this True.
    mergeable: bool = False

    def __init__(self, model: nn.Module, config: DeflectConfig, adapter_name: str) -> None:
        self.model = model
        self.config = config
        self.adapter_name = adapter_name
        self.enabled = True
        self._injected: dict[str, nn.Module] = {}
        self._aux_holder = nn.ModuleDict()
        self._inject()
        if config.inference_mode:
            self._set_requires_grad(False)

    def aux_module_holder(self) -> nn.Module:
        """Return an ``nn.Module`` holding aux adapter modules that don't live
        in the base model tree (e.g. T_map, hr_cls). The wrapper registers it as
        an ``nn.Module`` child so ``parameters()`` / ``.to(device)`` / DDP find them.
        """
        for name, m in self._injected.items():
            if isinstance(m, nn.Module) and name not in self._aux_holder:
                # Only register modules that are NOT already in the base model tree.
                # Sentinel: layer subclasses of BaseTunerLayer are typically swapped in-place;
                # bare Module / Sequential / Identity holders are not.
                if not isinstance(m, BaseTunerLayer):
                    self._aux_holder[name] = m
        return self._aux_holder

    # ------------------------------------------------------------------ API

    @abstractmethod
    def _inject(self) -> None:
        """Wrap target blocks/modules with adapter layers in-place."""

    @abstractmethod
    def remove(self) -> None:
        """Restore the base model to its pre-injection state."""

    def merge(self) -> None:
        """Optional: fuse adapter weights into base. No-op by default."""

    def unmerge(self) -> None:
        """Reverse of :meth:`merge`. No-op by default."""

    # ------------------------------------------------------------------ state

    def set_active(self, active: bool) -> None:
        for m in self._injected.values():
            if isinstance(m, BaseTunerLayer):
                m.set_enabled(active)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self.set_active(enabled)

    def _set_requires_grad(self, value: bool) -> None:
        for p in self.parameters():
            p.requires_grad = value

    def parameters(self) -> Iterator[nn.Parameter]:
        # Dedup shared parameters (``shared=True`` reuses one ``hr_qkv`` across
        # blocks): yielding it once keeps optimizer param groups and trainable
        # counts correct. Mirrors ``nn.Module.parameters``' memoization.
        seen: set[int] = set()
        for m in self._injected.values():
            for p in m.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    yield p

    def state_dict(self, prefix: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, m in self._injected.items():
            sub_sd = _filter_adapter_state(m)
            for k, v in sub_sd.items():
                out[f"{prefix}{name}.{k}"] = v
        return out

    def load_state_dict(self, state_dict: dict[str, Any], prefix: str = "") -> tuple[list[str], list[str]]:
        """Load adapter weights. Returns ``(missing_keys, unexpected_keys)`` per PEFT."""
        missing: list[str] = []
        unexpected: list[str] = list(state_dict.keys())
        for name, m in self._injected.items():
            scope = f"{prefix}{name}."
            sub = {k.removeprefix(scope): v for k, v in state_dict.items() if k.startswith(scope)}
            for k in sub:
                unexpected.remove(f"{scope}{k}")
            if sub:
                result = m.load_state_dict(sub, strict=False)
                missing.extend(f"{scope}{k}" for k in result.missing_keys)
        return missing, unexpected


def _filter_adapter_state(module: nn.Module) -> dict[str, Any]:
    """Filter ``state_dict`` to genuinely-adapter parameters.

    Two conditions union into the keep-set:
      1. submodule attribute is named in ``adapter_layer_names`` (the new module
         introduced by the adapter — e.g. ``UntangledAttention``);
      2. the parameter is currently ``requires_grad=True`` (covers users who
         call ``unfreeze=['norm2']`` to mark borrowed submodules trainable).
    """
    sd = module.state_dict()
    if not isinstance(module, BaseTunerLayer) or not module.adapter_layer_names:
        return sd
    declared = tuple(f"{n}." for n in module.adapter_layer_names) + module.adapter_layer_names
    trainable_keys = {n for n, p in module.named_parameters() if p.requires_grad}
    return {k: v for k, v in sd.items() if k.startswith(declared) or k in trainable_keys}
