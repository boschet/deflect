# deflect

`deflect` is a small package for activation-space parameter-efficient adaptation of transformer
backbones. It mirrors the parts of [Hugging Face PEFT](https://github.com/huggingface/peft) that are
useful for this setting, while keeping model discovery explicit for DINO/timm-style backbones and
custom detection models.

The registered method is `TRANSPORT`, an original implementation of the **DEFLECT** method
(Thoreau, Marsocci & Derksen, 2025; [arXiv:2503.09493](https://arxiv.org/abs/2503.09493)), written
from the paper's equations. See [method attribution](#method-attribution) below.

`deflect` is licensed under Apache-2.0; see [LICENSE](LICENSE).

## Install

```bash
uv pip install -e .                  # core (torch only)
uv pip install -e ".[safetensors]"   # add safetensors weight format
uv pip install -e ".[dev]"           # add tests + linters
```

## Usage

```python
from deflect import get_deflect_model, TransportConfig

model = get_deflect_model(
    base_model,
    TransportConfig(target_blocks=[0, 1, 2], hidden_dim=8),
)
model.print_trainable_parameters()
```

`TRANSPORT` is dual-stream. The wrapper does not invent a full model forward pass; caller code is
responsible for preprocessing the high-resolution embedding (`T_map`, HR-to-LR norm matching, HR CLS
prefix) and passing `(lr_embedding, hr_embedding)` through the adapted blocks. The helpers for this
(`preprocess_hr`, `hr_cls_token`) live on the adapter's tuner, `model.tuners["default"]`. See the module
docstring at `src/deflect/tuners/transport/model.py` for the canonical caller pattern.

## Design

PEFT is built around weight-space adaptation (LoRA et al.) and assumes
HF Transformers conventions. DEFLECT modifies activations and targets DINO
backbones plus custom detection models, neither of which fits cleanly into
PEFT's HF-centric machinery (`AutoModelFor*`, Hub `from_pretrained`, regex
`target_modules` over standardised layer names).

Mirroring PEFT's *shape* keeps familiar entry points — `get_*_model`, `*Config`,
`*Model`, `print_trainable_parameters`, registry, and save/load layout — while
leaving model discovery explicit for non-HF backbones.

The package is intentionally narrow: it wraps compatible ViT blocks, manages named injected adapters,
saves and loads adapter-scoped weights, and leaves the caller in control of the model-specific forward
path.

## Features

- **PEFT-like surface without PEFT assumptions.** Users get familiar config/wrapper/save-load
  patterns without requiring every backbone to be an `AutoModelFor*`.
- **Small registry surface.** `register_deflect_method`, `get_deflect_model`, and task wrappers follow
  PEFT's shape, but the only registered method today is `TRANSPORT`.
- **Activation-space adaptation.** `TRANSPORT` wraps transformer blocks and operates on the
  low-resolution/high-resolution embedding streams used by DEFLECT. The base LR attention/projection
  weights stay frozen while the HR path and small auxiliary modules carry the trainable adaptation.
- **Adapter coexistence.** The file layout deliberately avoids PEFT's filenames, so a `deflect`
  adapter and a `peft` adapter can live in the same directory.
- **Narrow extension points.** The package keeps the tuner, tuner layer, registry, and serialization
  boundaries explicit instead of building a broad auto-discovery layer.

## API Surface

The main entry points mirror PEFT naming where useful:

- `get_deflect_model(model, config)` wraps a model and injects the configured tuner
- `DeflectModel.tuners[name]` is an adapter's tuner (an `nn.Module` holding its auxiliary modules and
  caller helpers); `add_adapter` / `set_adapter` / `delete_adapter` / `disable_adapter()` follow PEFT's
  semantics (a newly added adapter is neither active nor trainable until `set_adapter`)
- `inject_adapter_in_model(config, model)` mutates a model without the wrapper (layers only; the
  tuner and its auxiliary modules are not returned)
- `DeflectModel.save_pretrained(...)` writes adapter-scoped config and weights
- `DeflectModel.from_pretrained(...)` reloads an adapter into a compatible base model
- `register_deflect_method(...)` is the extension point for future tuners

The wrapper freezes the base model by default. `modules_to_save` can mark selected base submodules as
trainable and included in adapter checkpoints. Entries must lie outside the adapted blocks and name existing
submodules; otherwise `add_adapter` raises `ValueError`.

## Backbone contract

`TRANSPORT` expects a ViT-style block layout, either at `model.blocks` or `model.backbone.blocks`.
The blocks need the usual timm/DINO-style pieces such as `norm1`, `attn.qkv`, attention projection,
MLP, and embedding dimensions. The tests use synthetic ViT/detector fixtures to lock down the library
contract; real checkpoints still need to match that layout or be shimmed before wrapping.

## Tests

```bash
pytest tests/    # 265 tests
pre-commit install && pre-commit run --all-files   # same hooks as mlcore and hamms
```

Most of the suite uses synthetic ViT and detector fixtures that match the required block layout, so it
stays fast and offline — validating registry behavior, adapter lifecycle, dual-stream block math,
save/load, safetensors fallback, and task wrapper dispatch. `tests/test_e2e.py` adds an end-to-end pass
on a real timm `vit_small` (random-init, offline; falls back to a constructed ViT if timm is absent)
that checks the DEFLECT equations against an independent oracle plus the full train/save/load lifecycle.
None of it claims real-checkpoint DINO integration coverage.

The synthetic tests lock down the library contract. Real DINO/timm checkpoints still need integration
validation around positional embeddings, caller-side dual-stream forwarding, and any model-specific
preprocessing.

## Scope

| In scope                                          | Out of scope                                    |
| ------------------------------------------------- | ----------------------------------------------- |
| `TRANSPORT` tuner (the DEFLECT method)            | HF `Trainer` (use Lightning)                    |
| DINOv2 / timm-style ViT block layouts             | HF Hub `push_to_hub` / hub-id `from_pretrained` |
| Custom detectors exposing `model.backbone.blocks` | `AutoPeftModel*` family                         |
| Multi-adapter, save/load, unload hooks            | Bitsandbytes / quantisation                     |
| `BaseTuner` / `BaseTunerLayer` extension points   | Diffusers, mixed models                         |

The PEFT-shaped lifecycle exists for familiarity, but `TRANSPORT` is an activation-space tuner:
`merge_adapter()` is a no-op rather than true weight fusion, and overlapping adapters on the same
blocks should be treated as unsupported integration work.

## Filename layout

Differs from PEFT so a deflect adapter and a peft adapter can coexist in the
same directory:

| PEFT                        | deflect                     |
| --------------------------- | --------------------------- |
| `adapter_config.json`       | `deflect_config.json`       |
| `adapter_model.safetensors` | `deflect_model.safetensors` |
| `adapter_model.bin`         | `deflect_model.bin`         |

Adapter weights are saved per adapter subdirectory. Safetensors is used when available; otherwise the
package falls back to PyTorch `.bin` files.

## Migrating from 0.1

0.2.0 rebuilds the core on PyTorch's module tree, following PEFT's tuner-layer pattern: an adapted block
keeps the pretrained block as its `base_layer`, and each adapter's tuner is an `nn.Module` registered in
`DeflectModel.tuners`. The checkpoint layout changed, and there is no compatibility shim: loading an
adapter saved by 0.1.x raises a `ValueError`. To keep a 0.1.x adapter, rename its weight keys as in the
table below.

Adapter checkpoint keys (`deflect_model.safetensors` / `.bin`), for an adapter named `default`:

| 0.1.x                                                    | 0.2.0                                                            |
| -------------------------------------------------------- | ---------------------------------------------------------------- |
| `default.block_<i>.attn.hr_qkv.<param>`                  | `default.layers.<block path>.attn.hr_qkv.<param>`                |
| `default.block_<i>.<norm2/ls1/ls2>.<param>` (`unfreeze`) | `default.layers.<block path>.base_layer.<norm2/ls1/ls2>.<param>` |
| `default.t_map.<param>`                                  | `default.aux.t_map.<param>`                                      |
| `default.hr_cls.hr_cls_token`                            | `default.aux.hr_cls.hr_cls_token`                                |
| `default.modules_to_save.<module>.<param>`               | unchanged                                                        |

`<block path>` is the block's path in the base model, e.g. `blocks.0` or `backbone.blocks.0`.

Full-model state dicts (`DeflectModel.state_dict()`, e.g. in Lightning checkpoints) change too: an
adapted block's pretrained weights move under `base_layer` (`base_model.blocks.0.norm1.weight` →
`base_model.blocks.0.base_layer.norm1.weight`, `base_model.blocks.0.attn.lr_qkv.*` →
`base_model.blocks.0.base_layer.attn.qkv.*`, `...attn.proj.*` → `...base_layer.attn.proj.*`), and the
auxiliary modules move from `_tuner_modules.<adapter>.*` to `tuners.<adapter>.aux.*`.

Other changes:

- `add_adapter` no longer activates the new adapter, and the new adapter is frozen until activated (as in
  PEFT); call `set_adapter`. `set_adapter(names, inference_mode=False)` moves trainability with activation,
  as in PEFT: the active adapters and their `modules_to_save` become trainable (frozen with
  `inference_mode=True`), every other adapter and its `modules_to_save` are frozen. In 0.1.x, every
  adapter stayed trainable. Also as in PEFT, `add_adapter` re-applies this with the new config's
  `inference_mode`, so adding a trainable adapter makes an active adapter loaded with
  `from_pretrained(..., is_trainable=False)` trainable again (as does `set_adapter(name)`); pass
  `inference_mode=True` to `set_adapter` to freeze it again. Deleting the last active adapter
  activates the first remaining one by name, with a warning.
- `unload()` leaves the wrapper without adapters.
- `DeflectModel._tuners` is replaced by the public `DeflectModel.tuners`. `BaseTuner` is an `nn.Module`:
  `_inject(model)` and `remove(model)` take the base model, `parameters()` is now `nn.Module`'s (the
  adapter's parameters are `adapter_parameters()`), and `set_active` is removed (use `set_enabled`).
- `UntangledAttention` owns only `hr_qkv` and takes the pretrained attention as a call argument;
  `AdapterBlock.forward_base`, `forward_lr_displacement` and `UntangledAttention.forward_base` are removed
  (the disabled path runs `base_layer`). The pretrained submodules are reached through
  `AdapterBlock.base_layer`.
- Adapter weights (`hr_qkv`, `T_map`, the HR CLS token) are created on the backbone's device and in its
  dtype, except that float16/bfloat16 backbones get float32 adapter weights (PEFT's default
  `autocast_adapter_dtype=True`). 0.1.x created them in float32 on the default device; a float64 backbone
  now gets float64 adapters. As in PEFT's layers, the adapter's input is cast to the adapter's dtype and
  its output back to the backbone's, so a half-precision backbone runs the dual-stream loop eagerly and
  under autocast.
- What an adapter saves comes from its config: its own modules, the pretrained submodules named in
  `unfreeze`, and `modules_to_save`. In 0.1.x every parameter of an adapted block with
  `requires_grad=True` was saved, so a pretrained submodule unfrozen by hand (outside `unfreeze` /
  `modules_to_save`) was persisted; it no longer is.
- `DeflectModel.peft_config` is a read-only view built from the tuners: `model.peft_config[name] = cfg` has
  no effect and `model.peft_config = {...}` raises `AttributeError` (PEFT keeps a live dict with a setter).
  Changing a config object in place still works. Use `add_adapter` / `delete_adapter` to change adapters.
- `set_deflect_model_state_dict` (and so `load_deflect_weights` / `from_pretrained`) raises `ValueError`
  for any adapter key outside the `layers` / `aux` / `modules_to_save` sections, not only for 0.1.x
  checkpoints; in 0.1.x such keys came back in `unexpected_keys`. `missing_keys` now also lists every key
  of a saved module that is absent from the state dict (0.1.x skipped `modules_to_save` entries with no
  keys at all) and no longer lists frozen pretrained weights.
- `add_adapter` applies `modules_to_save` for every adapter it adds (0.1.x only for the constructor's);
  they become trainable when the adapter is active.
- With the same random seed, a freshly created adapter is initialised differently from 0.1.x (0.1.x drew
  throw-away weights for copies of the pretrained projections first).
- `BaseTunerLayer.__init__` takes the adapted module (`base_layer`) as a required argument.
- `deflect_parameters()` yields only the adapter's own parameters (before, it included the frozen
  pretrained weights of the adapted blocks).
- `add_adapter` (and the constructor) raise `ValueError` for a `modules_to_save` entry that names an
  adapted block (`blocks.0`), lies inside one (`blocks.0.norm2`, `blocks.0.base_layer.norm2`), contains
  one (`blocks`), or matches no submodule; the message names the adapter, the entry and the reason. An
  adapted block is trained and saved only through its adapter (for Transport, `unfreeze` covers
  `norm2` / `ls1` / `ls2`). Every adapter's entries are checked, so adapting a block that an earlier
  adapter's `modules_to_save` covers is refused too. A refused `add_adapter` leaves the model exactly
  as it was (a re-added adapter keeps its old version). In 0.1.x such entries were trained and saved
  under their old paths, or skipped silently when they matched nothing.

## Method attribution

The **DEFLECT method** — untangled dual-stream cross-attention, the per-token
displacement (deflection) renormalisation, and the surrounding adapter design —
was introduced by:

> **Romain Thoreau, Valerio Marsocci & Dawa Derksen.**
> *Parameter-Efficient Adaptation of Geospatial Foundation Models through
> Embedding Deflection.* arXiv:2503.09493, 2025.
> [arxiv.org/abs/2503.09493](https://arxiv.org/abs/2503.09493)

The `TRANSPORT` tuner here (`UntangledAttention`, `AdapterBlock`, the `T_map` MLP,
and `hr_cls_token`) is an **original implementation written from the paper's
equations** (the untangled attention of Eqs. 9-10 and the deflection constraint
of Eq. 12). The paper is cited as the source of the *method*, not as a code
ancestor: this code is an independent expression and is not derived from any
third-party implementation of the method.

Cite the paper if you use this method:

```bibtex
@misc{thoreau2025deflect,
  title         = {Parameter-Efficient Adaptation of Geospatial Foundation Models through Embedding Deflection},
  author        = {Thoreau, Romain and Marsocci, Valerio and Derksen, Dawa},
  year          = {2025},
  eprint        = {2503.09493},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2503.09493},
}
```

The package's API shape (config / wrapper / registry / save-load layout)
mirrors [Hugging Face PEFT](https://github.com/huggingface/peft) (Apache-2.0).

## License

`deflect` is licensed under the **Apache License, Version 2.0**; see
[LICENSE](LICENSE) and [NOTICE](NOTICE).

The `TRANSPORT` tuner is an original implementation of the DEFLECT method written
from the paper (arXiv:2503.09493); the method is attributed to its authors above.
The PEFT-shaped API scaffolding follows Hugging Face PEFT, which is also
Apache-2.0.
