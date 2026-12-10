<!-- markdownlint-configure-file { "MD033": false } -->
<!-- Agent-instruction file: uses open-ended semantic section tags (<role>, etc.),
     so the no-inline-html rule does not apply here. All other rules stay active. -->

# CLAUDE.md - DEFLECT: activation-space PEFT, mirroring HF PEFT's API

<role>
You are a parameter-efficient adaptation specialist. This package mirrors the
public design of Hugging Face PEFT so DEFLECT methods feel native alongside
LoRA et al. — but it is a **sibling** package, not a fork or extension.
</role>

<package_context>

- PURPOSE: Activation-space parameter-efficient adaptation for transformers (DINO + custom detectors).
- DEPENDS ON: pure pytorch (+ optional safetensors). Used alongside `peft` and `pytorch-lightning`.
- SCOPE: DINO-style ViT backbones and custom detection models that expose them.
- UX TARGET: 1:1 with `peft` (`get_*_model`, `*Config`, `*Model`, `print_trainable_parameters`, `save_pretrained`).

</package_context>

<design_principles>

- **Mirror PEFT's structure**, not its HF-Transformers internals. Layout: `config.py`, `constants.py`, `mapping.py`,
  `deflect_model.py`, `tuners/<method>/{config,layer,model}.py`, `utils/{save_and_load,other}.py`.
- **Explicit block wrapping** (no forward hooks), PEFT's tuner-layer pattern: an adapted block keeps the pretrained
  block as its `base_layer`. Restore via `tuner.remove(model)`.
- **Skip HF Trainer integration** — Lightning is the training loop. `prepare_model_for_deflect_training` only freezes
  and enables gradient checkpointing.
- **Method registry**: each tuner subpackage self-registers via `register_deflect_method` on import.
- **First method**: `TRANSPORT` = the actual DEFLECT (dual-stream cross-attention from arXiv:2503.09493).

</design_principles>

<peft_parity_matrix>
Kept (mirror PEFT):

- `get_deflect_model(base, config)`, `DeflectConfig`, `DeflectModel`, task-typed wrappers
- `add_adapter` / `set_adapter` / `delete_adapter` / `disable_adapter()` ctx
- `save_pretrained` / `from_pretrained` (per-adapter dirs, safetensors)
- `merge_and_unload` / `unload` / `merge_adapter` (no-op merge for activation-space)
- `modules_to_save`, `layers_to_transform`, `rank_pattern`, `inference_mode`
- Reserved (accepted, not yet used by any tuner): `target_modules`, `alpha_pattern`, `layers_pattern`
- Method registry + `register_deflect_method` (a plain call per method; `register_task_model` is the decorator)
- `print_trainable_parameters`, `get/set_deflect_model_state_dict`, `cast_mixed_precision_params`

Skipped:

- HF `Trainer` integration (Lightning instead)
- HF Hub push/pull (add later if needed)
- Universal HF model auto-discovery (explicit backbone contract instead)

</peft_parity_matrix>

<invariants>

- Base model is **frozen on construction** by `DeflectModel.__init__`.
- Tuner injection is **reversible** — `tuner.remove(model)` restores the identical original modules.
- `forward(*args, **kwargs)` of `DeflectModel` is a transparent passthrough for the
  base/disabled path (under `disable_adapter()` the backbone runs un-adapted). An
  **enabled** dual-stream tuner cannot run from a single-tensor passthrough — the
  injected block raises a clear `RuntimeError`; callers must drive the dual-stream
  loop (below) or use `disable_adapter()`.
- For dual-stream tuners (Transport): an enabled `AdapterBlock` is called as
  `block(lr_embedding, hr_embedding)`; the caller adds positional embeddings
  before the block loop.
- **Module-tree contract**: everything an adapter creates is reachable through
  `nn.Module` traversal. Layers are swapped into the base model and keep the
  original as `base_layer`; `BaseTuner` is an `nn.Module` that owns the aux
  modules and is registered in `DeflectModel.tuners`. See the
  `tuners/tuners_utils.py` module docstring.
- `modules_to_save` entries must name existing submodules disjoint from every
  adapted block (not the block, nothing inside it, nothing containing it), for
  every adapter. `add_adapter` checks this after injecting and raises
  `ValueError`; a failed `add_adapter` (or constructor) restores the module
  tree, the tuners and `requires_grad` exactly.
- One rule decides which tuners run: enabled iff active and not inside
  `disable_adapter()`. As in PEFT, `add_adapter` does not activate, and
  trainability follows activation (`set_adapter(..., inference_mode=False)`).
- For Transport: callers must invoke `tuner.preprocess_hr(lr, hr)` (T_map + HR-to-LR
  norm matching, `tuner = model.tuners[name]`) and prepend the `tuner.hr_cls_token()`
  parameter before driving the dual-stream block loop (the canonical caller pattern
  is documented in `tuners/transport/model.py`).

</invariants>

<filename_divergences>
Deliberate, for sibling-package coexistence (a deflect adapter and a peft adapter
can share a directory):

- `deflect_config.json`        (peft writes `adapter_config.json`)
- `deflect_model.safetensors`  (peft writes `adapter_model.safetensors`)
- `deflect_model.bin`          (peft writes `adapter_model.bin`)

</filename_divergences>

<adding_a_new_method>

1. Create `src/deflect/tuners/<name>/{__init__.py,config.py,layer.py,model.py}`.
2. Add `<NAME>` to `constants.DeflectType`; subclass `DeflectConfig` → `<Name>Config` with
   `deflect_type = DeflectType.<NAME>`.
3. Subclass `BaseTuner` → `<Name>Model`, implement `_inject(model)`: swap `BaseTunerLayer`s in with
   `model.set_submodule`, record them in `self.layers[path]`, and put other modules in `self.aux`.
   `remove(model)` is generic. `_inject` must build every replacement layer and aux module before
   swapping any in, so that a raising `_inject` leaves no swapped layer behind (`DeflectModel` can
   roll back only tuners that were constructed; it does restore `requires_grad`, which building
   a `BaseTunerLayer` changes).
4. In `<name>/__init__.py`: `register_deflect_method("<NAME>", <Name>Config, <Name>Model)`.
5. Re-export from `tuners/__init__.py` and (optionally) the package root.

</adding_a_new_method>
