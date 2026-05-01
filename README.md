# deflect

Activation-space parameter-efficient adaptation for transformers, with an API
that mirrors [Hugging Face PEFT](https://github.com/huggingface/peft).
Designed to live alongside `peft` in user code; does not extend or fork it.

The currently registered method is `TRANSPORT` — an implementation of
**DEFLECT** (Thoreau, Marsocci & Derksen, 2025), ported from the authors'
reference implementation at
[`VMarsocci/DEFLECT`](https://github.com/VMarsocci/DEFLECT).

## Why a separate package

PEFT is built around weight-space adaptation (LoRA et al.) and assumes
HF Transformers conventions. DEFLECT modifies activations and targets DINO
backbones plus custom detection models, neither of which fits cleanly into
PEFT's HF-centric machinery (`AutoModelFor*`, Hub `from_pretrained`, regex
`target_modules` over standardised layer names).

Mirroring PEFT's *shape* keeps muscle memory — same `get_*_model`, `*Config`,
`*Model`, `print_trainable_parameters`, registry, save/load layout — without
the fragility of universal model auto-discovery on non-HF backbones.

## Scope

| In scope                                              | Out of scope                                  |
| ---                                                   | ---                                           |
| `TRANSPORT` tuner (the DEFLECT method)                | HF `Trainer` (use Lightning)                  |
| DINOv2 / timm-style ViT backbones                     | HF Hub `push_to_hub` / hub-id `from_pretrained` |
| Custom detectors exposing `model.backbone.blocks`     | `AutoPeftModel*` family                       |
| Multi-adapter, save/load, merge hooks                 | Bitsandbytes / quantisation                   |
| `BaseTuner` / `BaseTunerLayer` extension points       | Diffusers, mixed models                       |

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

`TRANSPORT` is dual-stream — the wrapped backbone forward takes
`(lr_embedding, hr_embedding)` per block, and embedding pre-processing
(T_map, HR-to-LR norm matching, HR CLS prefix) is exposed via tuner methods.
See the module docstring at `src/deflect/tuners/transport/model.py` for the
canonical caller pattern.

## Tests

```bash
pytest tests/    # 147 tests, ~0.4 s
```

## Filename layout

Differs from PEFT so a deflect adapter and a peft adapter can coexist in the
same directory:

| PEFT                          | deflect                       |
| ---                           | ---                           |
| `adapter_config.json`         | `deflect_config.json`         |
| `adapter_model.safetensors`   | `deflect_model.safetensors`   |
| `adapter_model.bin`           | `deflect_model.bin`           |

## Method attribution

The `TRANSPORT` tuner — `UntangledAttention`, `AdapterBlock`, the dual-stream
displacement renormalisation, the `T_map` MLP, and `hr_cls_token` — is the
work of:

> **Romain Thoreau, Valerio Marsocci & Dawa Derksen.**
> *Parameter-Efficient Adaptation of Geospatial Foundation Models through
> Embedding Deflection.* arXiv:2503.09493, 2025.
> [arxiv.org/abs/2503.09493](https://arxiv.org/abs/2503.09493) ·
> [github.com/VMarsocci/DEFLECT](https://github.com/VMarsocci/DEFLECT)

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

Not licensed for distribution. Private internal use only. The `TRANSPORT`
tuner is derived from `VMarsocci/DEFLECT` (GPL-3.0); any redistribution
would inherit those terms.
