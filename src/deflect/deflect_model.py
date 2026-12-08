"""DeflectModel wrapper. Mirrors :class:`peft.PeftModel`.

Filename divergence from PEFT (deliberate, for sibling-package coexistence):

    deflect_config.json  (peft: adapter_config.json)
    deflect_model.safetensors / .bin  (peft: adapter_model.safetensors / .bin)
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch.nn as nn

from .config import DeflectConfig
from .mapping import create_tuner, register_task_model, wrapper_cls_for
from .utils.save_and_load import (
    get_deflect_model_state_dict,
    load_deflect_weights,
    save_deflect_weights,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


class DeflectModel(nn.Module):
    """Wrapper that holds a frozen base model + named DEFLECT adapters."""

    def __init__(
        self,
        model: nn.Module,
        deflect_config: DeflectConfig,
        adapter_name: str = "default",
    ) -> None:
        super().__init__()
        self.base_model = model.requires_grad_(False)
        # One tuner per adapter. Registered, so each tuner's aux modules are part
        # of this module's tree (``parameters()``, ``.to()``, DDP, ``state_dict``).
        self.tuners: nn.ModuleDict = nn.ModuleDict()
        self._active_adapters: list[str] = [adapter_name]

        self.add_adapter(adapter_name, deflect_config)
        self._mark_modules_to_save(deflect_config)

    @property
    def peft_config(self) -> dict[str, DeflectConfig]:
        """Adapter configs by name, read from the tuners (name kept for PEFT muscle memory)."""
        return {name: tuner.config for name, tuner in self.tuners.items()}

    # -------------------------------------------------------------- adapters

    def add_adapter(self, adapter_name: str, deflect_config: DeflectConfig) -> None:
        # Re-add overwrites: PEFT tolerates this, and so do we (uninstall first).
        if adapter_name in self.tuners:
            self.tuners.pop(adapter_name).remove(self.base_model)
        self.tuners[adapter_name] = create_tuner(deflect_config, self.base_model, adapter_name)
        self._active_adapters = [adapter_name]

    def set_adapter(self, adapter_name: str | list[str]) -> None:
        names = [adapter_name] if isinstance(adapter_name, str) else list(adapter_name)
        for name in names:
            if name not in self.tuners:
                msg = f"Adapter {name!r} not found. Known: {list(self.tuners)}"
                raise ValueError(msg)
        # set_enabled (not set_active) so each tuner's ``enabled`` flag tracks the
        # active set. Otherwise a deactivated adapter keeps ``enabled=True`` and
        # ``disable_adapter()`` would re-activate it on exit when restoring state.
        for name, tuner in self.tuners.items():
            tuner.set_enabled(name in names)
        self._active_adapters = names

    def delete_adapter(self, adapter_name: str) -> None:
        self.tuners.pop(adapter_name).remove(self.base_model)
        if adapter_name in self._active_adapters:
            self._active_adapters.remove(adapter_name)
        if not self._active_adapters and self.tuners:
            self._active_adapters = [next(iter(self.tuners))]

    @property
    def active_adapter(self) -> str:
        return self._active_adapters[0] if self._active_adapters else ""

    @property
    def active_adapters(self) -> list[str]:
        return list(self._active_adapters)

    @contextmanager
    def disable_adapter(self) -> Iterator[None]:
        prev = {name: t.enabled for name, t in self.tuners.items()}
        try:
            for t in self.tuners.values():
                t.set_enabled(False)
            yield
        finally:
            for name, was_enabled in prev.items():
                self.tuners[name].set_enabled(was_enabled)

    # -------------------------------------------------------------- lifecycle

    def merge_adapter(self, adapter_names: list[str] | None = None) -> None:
        """Fuse adapter weights into base in place (no-op for activation-space tuners)."""
        for name in adapter_names or list(self.tuners):
            self.tuners[name].merge()

    def merge_and_unload(self) -> nn.Module:
        """Fuse adapters into the base, then return the bare base model.

        Refuses for activation-space tuners: their :meth:`merge_adapter` is a
        no-op, so the "merged" model would silently be the *un-adapted* base — a
        footgun. Use :meth:`unload` if you explicitly want the un-adapted base, or
        keep the wrapper and drive the dual-stream forward.
        """
        unmergeable = [name for name, t in self.tuners.items() if not t.mergeable]
        if unmergeable:
            msg = (
                f"merge_and_unload() cannot fuse activation-space adapter(s) {unmergeable} "
                "into the base weights: DEFLECT modifies activations, not weights, so there "
                "is nothing to merge. Use unload() to drop the adapter and recover the "
                "un-adapted base model, or keep the DeflectModel wrapper and drive the "
                "dual-stream forward (see the TransportModel module docstring)."
            )
            raise RuntimeError(msg)
        self.merge_adapter()
        return self.unload()

    def unload(self) -> nn.Module:
        """Remove every adapter and return the base model with its original modules.

        The wrapper is left without adapters (as after ``delete_adapter`` of each).
        """
        for tuner in self.tuners.values():
            tuner.remove(self.base_model)
        self.tuners.clear()
        self._active_adapters = []
        return self.base_model

    def get_base_model(self) -> nn.Module:
        return self.base_model

    # -------------------------------------------------------------- forward

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Passthrough to the base model (mirrors ``peft.PeftModel.forward``).

        Fully transparent for the base/disabled path: under
        :meth:`disable_adapter` the wrapped backbone runs as the un-adapted model.
        An **enabled** dual-stream tuner (Transport) cannot run from a
        single-tensor backbone forward — there is no HR stream to supply — so the
        injected ``AdapterBlock`` raises a ``RuntimeError`` directing the caller to
        drive the dual-stream block loop (``preprocess_hr`` + ``hr_cls_token``; see
        ``tuners/transport/model.py``) or use :meth:`disable_adapter`.
        """
        return self.base_model(*args, **kwargs)

    # -------------------------------------------------------------- params

    def print_trainable_parameters(self) -> None:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        pct = 100.0 * trainable / total if total else 0.0
        print(  # noqa: T201 - parity with peft.PeftModel.print_trainable_parameters
            f"trainable params: {trainable:,} || all params: {total:,} || trainable%: {pct:.4f}"
        )

    def deflect_parameters(self, adapter_name: str | None = None) -> Iterator[nn.Parameter]:
        """Parameters of the named adapter, or of every adapter."""
        tuners = self.tuners.values() if adapter_name is None else [self.tuners[adapter_name]]
        for tuner in tuners:
            yield from tuner.adapter_parameters()

    def _mark_modules_to_save(self, config: DeflectConfig) -> None:
        names = config.modules_to_save or []
        # Under inference_mode everything stays frozen, including modules_to_save
        # (mirrors PEFT, where inference_mode freezes the whole adapted model).
        requires_grad = not config.inference_mode
        for module_name, module in self.base_model.named_modules():
            if module_name in names:
                for p in module.parameters():
                    p.requires_grad = requires_grad

    # -------------------------------------------------------------- save / load

    def save_pretrained(
        self,
        save_directory: str | Path,
        safe_serialization: bool = True,
        selected_adapters: list[str] | None = None,
    ) -> None:
        # Argument order matches PEFT: (save_directory, safe_serialization, selected_adapters).
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)
        names = selected_adapters or list(self.peft_config)
        for name in names:
            sub = save_directory / name
            sub.mkdir(parents=True, exist_ok=True)
            self.peft_config[name].save_pretrained(sub)
            save_deflect_weights(
                get_deflect_model_state_dict(self, adapter_name=name),
                sub,
                safe_serialization=safe_serialization,
            )

    @classmethod
    def from_pretrained(
        cls,
        model: nn.Module,
        model_id: str | Path,
        adapter_name: str = "default",
        is_trainable: bool = False,
    ) -> DeflectModel:
        path = Path(model_id) / adapter_name
        cfg = DeflectConfig.from_pretrained(path)  # dispatches on the saved deflect_type
        if not is_trainable:
            cfg.inference_mode = True
        # Dispatch to the task-typed wrapper recorded in the config (mirrors
        # peft.PeftModel.from_pretrained), falling back to the called class.
        wrapped = wrapper_cls_for(cfg, cls)(model, cfg, adapter_name=adapter_name)
        load_deflect_weights(wrapped, path, adapter_name)
        return wrapped


@register_task_model("DETECTION")
class DeflectModelForDetection(DeflectModel):
    """Task-typed wrapper for detection models.

    Forward signature is left as the base ``DeflectModel`` passthrough — detectors
    in this codebase expose their own ``forward(images, targets)`` shape and the
    wrapper does not need to reshape kwargs.
    """
