"""DeflectModel wrapper. Mirrors :class:`peft.PeftModel`.

Filename divergence from PEFT (deliberate, for sibling-package coexistence):

    deflect_config.json  (peft: adapter_config.json)
    deflect_model.safetensors / .bin  (peft: adapter_model.safetensors / .bin)
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

import torch.nn as nn

from .config import DeflectConfig
from .mapping import (
    DEFLECT_TYPE_TO_CONFIG_MAPPING,
    DEFLECT_TYPE_TO_TUNER_MAPPING,
    MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING,
    register_task_model,
)
from .utils.save_and_load import (
    get_deflect_model_state_dict,
    load_deflect_weights,
    save_deflect_weights,
    set_deflect_model_state_dict,
)

if TYPE_CHECKING:
    from .tuners.tuners_utils import BaseTuner


class DeflectModel(nn.Module):
    """Wrapper that holds a frozen base model + named DEFLECT adapters."""

    def __init__(
        self,
        model: nn.Module,
        deflect_config: DeflectConfig,
        adapter_name: str = "default",
    ) -> None:
        super().__init__()
        self.base_model = model
        # Attribute name kept as ``peft_config`` deliberately for cross-package muscle memory.
        self.peft_config: dict[str, DeflectConfig] = {}
        self._tuners: dict[str, BaseTuner] = {}
        # nn.ModuleDict so off-tree adapter aux modules (T_map, hr_cls) get
        # discovered by ``model.parameters()`` / ``.to(device)`` / DDP.
        self._tuner_modules: nn.ModuleDict = nn.ModuleDict()
        self._active_adapters: list[str] = [adapter_name]

        self._freeze_base_model()
        self.add_adapter(adapter_name, deflect_config)
        self._mark_modules_to_save(deflect_config)

    # -------------------------------------------------------------- adapters

    def add_adapter(self, adapter_name: str, deflect_config: DeflectConfig) -> None:
        if deflect_config.deflect_type not in DEFLECT_TYPE_TO_TUNER_MAPPING:
            msg = (
                f"Unknown deflect_type {deflect_config.deflect_type!r}. "
                f"Registered: {sorted(DEFLECT_TYPE_TO_TUNER_MAPPING)}"
            )
            raise ValueError(msg)
        # Re-add overwrites: PEFT tolerates this, and so do we (uninstall first).
        if adapter_name in self._tuners:
            self._tuners.pop(adapter_name).remove()
            self.peft_config.pop(adapter_name, None)

        tuner_cls = DEFLECT_TYPE_TO_TUNER_MAPPING[deflect_config.deflect_type]
        tuner = tuner_cls(self.base_model, deflect_config, adapter_name)

        self.peft_config[adapter_name] = deflect_config
        self._tuners[adapter_name] = tuner
        self._tuner_modules[adapter_name] = tuner.aux_module_holder()  # registers as nn.Module child
        self._active_adapters = [adapter_name]

    def set_adapter(self, adapter_name: str | list[str]) -> None:
        names = [adapter_name] if isinstance(adapter_name, str) else list(adapter_name)
        for name in names:
            if name not in self._tuners:
                msg = f"Adapter {name!r} not found. Known: {list(self._tuners)}"
                raise ValueError(msg)
        # set_enabled (not set_active) so each tuner's ``enabled`` flag tracks the
        # active set. Otherwise a deactivated adapter keeps ``enabled=True`` and
        # ``disable_adapter()`` would re-activate it on exit when restoring state.
        for name, tuner in self._tuners.items():
            tuner.set_enabled(name in names)
        self._active_adapters = names

    def delete_adapter(self, adapter_name: str) -> None:
        self._tuners.pop(adapter_name).remove()
        self.peft_config.pop(adapter_name, None)
        if adapter_name in self._tuner_modules:
            del self._tuner_modules[adapter_name]
        if adapter_name in self._active_adapters:
            self._active_adapters.remove(adapter_name)
        if not self._active_adapters and self._tuners:
            self._active_adapters = [next(iter(self._tuners))]

    @property
    def active_adapter(self) -> str:
        return self._active_adapters[0] if self._active_adapters else ""

    @property
    def active_adapters(self) -> list[str]:
        return list(self._active_adapters)

    @contextmanager
    def disable_adapter(self) -> Iterator[None]:
        prev = {name: t.enabled for name, t in self._tuners.items()}
        try:
            for t in self._tuners.values():
                t.set_enabled(False)
            yield
        finally:
            for name, was_enabled in prev.items():
                self._tuners[name].set_enabled(was_enabled)

    # -------------------------------------------------------------- lifecycle

    def merge_adapter(self, adapter_names: list[str] | None = None) -> None:
        """Fuse adapter weights into base in place (no-op for activation-space tuners)."""
        names = adapter_names or list(self._tuners)
        for name in names:
            self._tuners[name].merge()

    def merge_and_unload(self) -> nn.Module:
        """Fuse adapters into the base, then return the bare base model.

        Refuses for activation-space tuners: their :meth:`merge_adapter` is a
        no-op, so the "merged" model would silently be the *un-adapted* base — a
        footgun. Use :meth:`unload` if you explicitly want the un-adapted base, or
        keep the wrapper and drive the dual-stream forward.
        """
        unmergeable = [name for name, t in self._tuners.items() if not t.mergeable]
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
        for tuner in self._tuners.values():
            tuner.remove()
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
        if adapter_name is None:
            for tuner in self._tuners.values():
                yield from tuner.parameters()
        else:
            yield from self._tuners[adapter_name].parameters()

    def _freeze_base_model(self) -> None:
        for p in self.base_model.parameters():
            p.requires_grad = False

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
        import json

        cfg_data = json.loads((path / "deflect_config.json").read_text(encoding="utf-8"))
        deflect_type = cfg_data["deflect_type"]
        cfg_cls = DEFLECT_TYPE_TO_CONFIG_MAPPING[deflect_type]
        cfg = cfg_cls.from_pretrained(path)
        if not is_trainable:
            cfg.inference_mode = True
        # Dispatch to the task-typed wrapper recorded in the config (mirrors
        # peft.PeftModel.from_pretrained), falling back to the called class.
        model_cls = MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING.get(cfg.task_type or "", cls)
        wrapped = model_cls(model, cfg, adapter_name=adapter_name)
        load_deflect_weights(wrapped, path, adapter_name)
        return wrapped


@register_task_model("DETECTION")
class DeflectModelForDetection(DeflectModel):
    """Task-typed wrapper for detection models.

    Forward signature is left as the base ``DeflectModel`` passthrough — detectors
    in this codebase expose their own ``forward(images, targets)`` shape and the
    wrapper does not need to reshape kwargs.
    """
