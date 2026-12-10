"""Base classes for DEFLECT tuners. Mirrors :mod:`peft.tuners.tuners_utils`.

**Module-tree contract.** Everything an adapter creates is reachable through
``nn.Module`` traversal, so ``parameters()``, ``.to()``/``.double()``, DDP and
``state_dict`` see it:

* a ``BaseTunerLayer`` is swapped into the base model in place of the module it
  adapts, which it keeps as its registered ``base_layer``;
* a ``BaseTuner`` is itself an ``nn.Module`` that owns the adapter's auxiliary
  modules (``aux``), i.e. those that do not belong to a single layer. The
  wrapper registers it, so its ``aux`` is part of the wrapper's tree.

A tuner keeps ``layers`` (path in the base model -> swapped-in layer) only as an
index; the layers themselves live in the base model's tree.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from deflect.constants import AUX, LAYERS

if TYPE_CHECKING:
    from collections.abc import ItemsView, Iterator, ValuesView

    from deflect.config import DeflectConfig


# Adapter weights are not created in these dtypes but upcast to float32, as PEFT
# does by default (``autocast_adapter_dtype=True``, ``peft.tuners.tuners_utils.cast_adapter_dtype``).
_UPCAST_DTYPES = frozenset({torch.float16, torch.bfloat16})


def adapter_factory_kwargs(reference: torch.Tensor) -> dict[str, Any]:
    """``device``/``dtype`` for adapter-owned weights built next to ``reference`` (a base weight).

    The base's device; its dtype, except that float16/bfloat16 become float32.
    """
    dtype = torch.float32 if reference.dtype in _UPCAST_DTYPES else reference.dtype
    return {"device": reference.device, "dtype": dtype}


class BaseTunerLayer(nn.Module):
    """Base for adapter modules attached to a single layer / block.

    Mirrors :class:`peft.tuners.tuners_utils.BaseTunerLayer`: the adapted module
    is kept as ``base_layer``. Subclasses set ``adapter_layer_names`` to the
    submodule paths the adapter owns; with ``trainable_base_names`` (submodules of
    ``base_layer`` the adapter trains) they make up what is saved with the adapter.
    """

    adapter_layer_names: tuple[str, ...] = ()

    def __init__(self, base_layer: nn.Module) -> None:
        super().__init__()
        # The adapted module, frozen and registered so it stays in the module tree.
        self.base_layer = base_layer.requires_grad_(False)
        # Submodules of ``base_layer`` the adapter trains and saves alongside its own.
        self.trainable_base_names: tuple[str, ...] = ()
        self._enabled = True

    @property
    def enabled(self) -> bool:
        """Whether the adapter runs in ``forward`` (else the layer behaves as ``base_layer``)."""
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled

    def adapter_module_names(self) -> tuple[str, ...]:
        """Paths (relative to this layer) of every submodule saved with the adapter."""
        return (*self.adapter_layer_names, *(f"base_layer.{name}" for name in self.trainable_base_names))

    # PEFT parity: layer-level merge hooks. No-ops by default; activation-space
    # tuners (Transport) cannot fuse into base weights.

    def merge(self, safe_merge: bool = False) -> None:
        del safe_merge

    def unmerge(self) -> None:
        return

    def get_base_layer(self) -> nn.Module:
        """Return the original (pre-adaptation) module."""
        return self.base_layer


class BaseTuner(nn.Module, ABC):
    """One named adapter: swaps ``BaseTunerLayer``s into a base model and owns its aux modules.

    Mirrors :class:`peft.tuners.tuners_utils.BaseTuner`, except that it does not
    wrap the base model: it holds no reference to it, and ``remove`` takes it as
    an argument. Concrete tuners implement ``_inject`` (and optionally ``merge``).
    """

    # Whether ``merge`` can fuse this adapter into the base weights. Activation-space
    # tuners (Transport) cannot, so ``DeflectModel.merge_and_unload`` refuses rather
    # than silently returning an un-adapted model. Weight-space tuners set this True.
    mergeable: bool = False

    def __init__(self, model: nn.Module, config: DeflectConfig, adapter_name: str) -> None:
        super().__init__()
        self.config = config
        self.adapter_name = adapter_name
        self.enabled = True
        self.aux = nn.ModuleDict()
        self.layers: dict[str, BaseTunerLayer] = {}
        self._inject(model)
        if config.inference_mode:
            for p in self.adapter_parameters():
                p.requires_grad_(False)

    # ------------------------------------------------------------------ API

    @abstractmethod
    def _inject(self, model: nn.Module) -> None:
        """Swap adapter layers into ``model`` (recording them in ``layers``) and build ``aux``.

        Build everything before swapping anything in: if this raises, ``model``
        must hold no adapter layer (the tuner is never registered, so nothing
        would remove it).
        """

    def remove(self, model: nn.Module) -> None:
        """Restore the original modules into ``model``."""
        for path, layer in self.layers.items():
            model.set_submodule(path, layer.base_layer)
        self.layers.clear()

    def merge(self) -> None:
        """Optional: fuse adapter weights into base. No-op by default."""

    def unmerge(self) -> None:
        """Reverse of :meth:`merge`. No-op by default."""

    # ------------------------------------------------------------------ state

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        for layer in self.layers.values():
            layer.set_enabled(enabled)

    def adapter_modules(self) -> Iterator[tuple[str, nn.Module]]:
        """``(key, module)`` for every module saved with the adapter, keyed as in its checkpoint.

        Keys are ``layers.<path in the base model>.<path in the layer>`` and
        ``aux.<name>``.
        """
        for path, layer in self.layers.items():
            for name in layer.adapter_module_names():
                yield f"{LAYERS}.{path}.{name}", layer.get_submodule(name)
        for name, module in self.aux.items():
            yield f"{AUX}.{name}", module

    def adapter_parameters(self) -> Iterator[nn.Parameter]:
        """The adapter's parameters, each once (``shared=True`` ties modules across layers)."""
        return nn.ModuleList(module for _, module in self.adapter_modules()).parameters()


class TunerDict(nn.ModuleDict):
    """An ``nn.ModuleDict`` of tuners by adapter name, typed as such for static checkers."""

    if TYPE_CHECKING:

        def __getitem__(self, key: str) -> BaseTuner: ...

        def pop(self, key: str) -> BaseTuner: ...

        def values(self) -> ValuesView[BaseTuner]: ...

        def items(self) -> ItemsView[str, BaseTuner]: ...
