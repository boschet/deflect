"""DeflectModel wrapper. Mirrors :class:`peft.PeftModel`.

Filename divergence from PEFT (deliberate, for sibling-package coexistence):

    deflect_config.json  (peft: adapter_config.json)
    deflect_model.safetensors / .bin  (peft: adapter_model.safetensors / .bin)
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from torch import nn

from .config import DeflectConfig
from .constants import TaskType
from .mapping import register_task_model, tuner_cls_for, wrapper_cls_for
from .tuners.tuners_utils import TunerDict
from .utils.other import modules_to_save
from .utils.save_and_load import (
    get_deflect_model_state_dict,
    load_deflect_weights,
    save_deflect_weights,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


def _overlap(path: str, block: str) -> str:
    """How module ``path`` overlaps module ``block`` (``""`` if disjoint)."""
    if path == block:
        return "names"
    if path.startswith(f"{block}."):
        return "lies inside"
    if path == "" or block.startswith(f"{path}."):
        return "contains"
    return ""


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
        # One tuner per adapter. Registered, so each tuner's aux modules are part
        # of this module's tree (``parameters()``, ``.to()``, DDP, ``state_dict``).
        self.tuners = TunerDict()
        # One rule decides which tuners run (``_sync_enabled``): a tuner is enabled
        # iff its adapter is active and adapters are not disabled.
        self._active_adapters: list[str] = [adapter_name]
        self._disabled = False

        with self._restored_on_error():  # a refused config leaves ``model`` unfrozen
            model.requires_grad_(False)
            self.add_adapter(adapter_name, deflect_config)

    @property
    def peft_config(self) -> dict[str, DeflectConfig]:
        """Adapter configs by name, read from the tuners (name kept for PEFT muscle memory)."""
        return {name: tuner.config for name, tuner in self.tuners.items()}

    # -------------------------------------------------------------- adapters

    def add_adapter(self, adapter_name: str, deflect_config: DeflectConfig) -> None:
        """Inject a new adapter. As in PEFT, it does not become active (nor trainable): use :meth:`set_adapter`.

        Like PEFT's ``inject_adapter``, the active adapters' trainability is then
        re-applied with the new config's ``inference_mode``.

        Raises ``ValueError`` if, once the adapter is injected, any adapter's
        ``modules_to_save`` entry overlaps an adapted block or names no submodule
        (see :meth:`_check_modules_to_save`); the model is then left as it was.
        """
        tuner_cls = tuner_cls_for(deflect_config)
        with self._restored_on_error():
            # Re-add overwrites: PEFT tolerates this, and so do we (uninstall first).
            if adapter_name in self.tuners:
                self.tuners.pop(adapter_name).remove(self.base_model)
            self.tuners[adapter_name] = tuner_cls(self.base_model, deflect_config, adapter_name)
            self._check_modules_to_save()
        self._sync_enabled()
        self._set_trainable(inference_mode=deflect_config.inference_mode)

    def set_adapter(self, adapter_name: str | list[str], inference_mode: bool = False) -> None:
        """Activate the named adapter(s).

        As in PEFT, the activated adapters (and their ``modules_to_save``) become
        trainable unless ``inference_mode``; every other adapter is frozen.
        """
        names = [adapter_name] if isinstance(adapter_name, str) else list(adapter_name)
        for name in names:
            if name not in self.tuners:
                msg = f"Adapter {name!r} not found. Known: {list(self.tuners)}"
                raise ValueError(msg)
        self._active_adapters = names
        self._sync_enabled()
        self._set_trainable(inference_mode)

    def delete_adapter(self, adapter_name: str) -> None:
        """Remove an adapter. If it was the last active one, the first remaining
        adapter (by name) becomes active, with a warning, as in PEFT."""
        self.tuners.pop(adapter_name).remove(self.base_model)
        if adapter_name in self._active_adapters:
            self._active_adapters.remove(adapter_name)
            if not self._active_adapters and self.tuners:
                successor = sorted(self.tuners)[0]
                warnings.warn(
                    f"Adapter {adapter_name} was active which is now deleted. Setting active adapter to {successor}.",
                    stacklevel=2,
                )
                self._active_adapters = [successor]
            self._set_trainable(inference_mode=False)  # as PEFT re-sets the remaining active adapters
        self._sync_enabled()

    @property
    def active_adapter(self) -> str:
        return self._active_adapters[0] if self._active_adapters else ""

    @property
    def active_adapters(self) -> list[str]:
        return list(self._active_adapters)

    @contextmanager
    def disable_adapter(self) -> Iterator[None]:
        """Run the un-adapted base model inside the context (nestable)."""
        previous, self._disabled = self._disabled, True
        self._sync_enabled()
        try:
            yield
        finally:
            self._disabled = previous
            self._sync_enabled()

    def _set_trainable(self, inference_mode: bool) -> None:
        """PEFT's rule: active adapters (and their ``modules_to_save``) are trainable
        unless ``inference_mode``; inactive adapters are frozen."""
        trainable = not inference_mode
        # modules_to_save are base modules that adapters may share (PEFT keeps a copy
        # per adapter instead): freeze all, then re-enable those of the active adapters.
        for tuner in self.tuners.values():
            for _, module in modules_to_save(self.base_model, tuner.config):
                module.requires_grad_(False)
        for name in self._active_adapters:
            for _, module in modules_to_save(self.base_model, self.tuners[name].config):
                module.requires_grad_(trainable)
        # Each adapter's own parameters follow only its own state.
        for name, tuner in self.tuners.items():
            for p in tuner.adapter_parameters():
                p.requires_grad_(trainable and name in self._active_adapters)

    def _check_modules_to_save(self) -> None:
        """Refuse ``modules_to_save`` entries that overlap an adapted block or name no submodule.

        An adapted block is trained and saved by its adapter (its pretrained
        modules sit frozen under ``<block>.base_layer``), so an entry naming it,
        lying inside it or containing it would train or save it a second way.
        Every adapter's entries are checked against every adapted block, so an
        adapter cannot break another's.

        Deliberately stricter than PEFT: PEFT matches ``modules_to_save`` by name
        suffix, skips names that match nothing, and raises only when a match sits
        directly inside a tuner layer (an adapter-name collision). deflect matches
        exact paths and refuses every overlap and every unmatched name. Only the
        exception type and wording are PEFT's: ``ValueError``, "not found in the
        base model. Please check ... and try again" (``BaseTuner.inject_adapter``
        for ``target_modules``) and "almost certainly not the intended behavior"
        (``peft.utils.other._set_trainable``).
        """
        paths = {path for path, _ in self.base_model.named_modules()}
        problems = [
            f"modules_to_save entry {entry!r} of adapter {name!r} {problem}"
            for name, tuner in self.tuners.items()
            for entry in tuner.config.modules_to_save or []
            if (problem := self._modules_to_save_problem(entry, paths))
        ]
        if problems:
            msg = "\n".join(problems)
            raise ValueError(msg)

    def _modules_to_save_problem(self, entry: str, paths: set[str]) -> str:
        """Why ``entry`` cannot be a ``modules_to_save`` entry, or ``""`` if it can."""
        for owner, tuner in self.tuners.items():
            for block in tuner.layers:
                if relation := _overlap(entry, block):
                    return (
                        f"{relation} the adapted block {block!r} of adapter {owner!r}: an adapted block is "
                        f"trained and saved only through its adapter (its pretrained modules stay frozen "
                        f"under {block + '.base_layer'!r}). This is almost certainly not the intended behavior."
                    )
        if entry not in paths:
            return "not found in the base model. Please check modules_to_save and try again."
        return ""

    @contextmanager
    def _restored_on_error(self) -> Iterator[None]:
        """Undo every change to the module tree, the tuners and ``requires_grad`` if the body raises."""
        tuners = list(self.tuners.items())
        layers = {name: dict(tuner.layers) for name, tuner in tuners}
        requires_grad = [(p, p.requires_grad) for p in self.parameters()]
        try:
            yield
        except BaseException:
            for tuner in self.tuners.values():
                tuner.remove(self.base_model)
            self.tuners.clear()
            for name, tuner in tuners:
                for path, layer in layers[name].items():
                    self.base_model.set_submodule(path, layer)
                tuner.layers.update(layers[name])
                self.tuners[name] = tuner
            for p, flag in requires_grad:
                p.requires_grad_(flag)
            raise

    def _sync_enabled(self) -> None:
        """Enable exactly the tuners of active adapters, unless adapters are disabled."""
        for name, tuner in self.tuners.items():
            tuner.set_enabled(not self._disabled and name in self._active_adapters)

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

    # -------------------------------------------------------------- save / load

    def save_pretrained(
        self,
        save_directory: str | Path,
        safe_serialization: bool = True,
        selected_adapters: list[str] | None = None,
    ) -> None:
        # Argument order matches PEFT: (save_directory, safe_serialization, selected_adapters).
        for name in selected_adapters or list(self.tuners):
            sub = Path(save_directory) / name
            self.tuners[name].config.save_pretrained(sub)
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


@register_task_model(TaskType.DETECTION)
class DeflectModelForDetection(DeflectModel):
    """Task-typed wrapper for detection models.

    Forward signature is left as the base ``DeflectModel`` passthrough: detectors
    typically expose their own ``forward(images, targets)`` shape, and the wrapper
    does not need to reshape kwargs.
    """
