"""``save_pretrained`` / ``from_pretrained`` round-trip + safetensors↔.bin fallback.

Inspired by PEFT's ``tests/test_loading_save_pretrained.py``: per-adapter
directory layout, weight-file fallback when safetensors is unavailable, and
state-dict equality after a clean reload.
"""

from __future__ import annotations

import importlib.util
import json
import sys

import pytest
import torch
from helpers import FakeViT, weights_file

from deflect import DeflectConfig, DeflectModel, DeflectModelForDetection, TransportConfig
from deflect.utils.save_and_load import (
    SAFETENSORS_WEIGHTS_NAME,
    WEIGHTS_NAME,
    _rewrite_adapter_prefix,
    get_deflect_model_state_dict,
    load_deflect_weights,
    set_deflect_model_state_dict,
)

HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


# ---------------------------------------------------------------------- helpers


def _state_equal(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    return all(torch.allclose(a[k], b[k]) for k in a)


def _make_model(*, seed: int = 42, target_blocks: list[int] | None = None, **kw) -> tuple[FakeViT, DeflectModel]:
    torch.manual_seed(seed)
    base = FakeViT()
    cfg = TransportConfig(target_blocks=target_blocks if target_blocks is not None else [0], **kw)
    return base, DeflectModel(base, cfg)


# ---------------------------------------------------------------------- directory layout


def test_save_pretrained_creates_per_adapter_subdirectory(tmp_path, vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.save_pretrained(tmp_path)
    assert (tmp_path / "default").is_dir()
    assert (tmp_path / "default" / "deflect_config.json").is_file()


def test_save_pretrained_weight_file_exists(tmp_path, vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.save_pretrained(tmp_path)
    sub = tmp_path / "default"
    has_safetensors = (sub / SAFETENSORS_WEIGHTS_NAME).is_file()
    has_bin = (sub / WEIGHTS_NAME).is_file()
    assert has_safetensors or has_bin


def test_save_pretrained_safetensors_extension_when_installed(tmp_path, vit) -> None:
    if not HAS_SAFETENSORS:
        pytest.skip("safetensors not installed")
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.save_pretrained(tmp_path, safe_serialization=True)
    assert (tmp_path / "default" / SAFETENSORS_WEIGHTS_NAME).is_file()


def test_save_pretrained_bin_extension_when_forced(tmp_path, vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.save_pretrained(tmp_path, safe_serialization=False)
    assert (tmp_path / "default" / WEIGHTS_NAME).is_file()


def test_save_pretrained_writes_each_adapter_separately(tmp_path, vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    model.save_pretrained(tmp_path)
    assert (tmp_path / "default" / "deflect_config.json").is_file()
    assert (tmp_path / "second" / "deflect_config.json").is_file()


def test_selected_adapters_only_saves_named_adapter(tmp_path, vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    model.save_pretrained(tmp_path, selected_adapters=["second"])
    assert not (tmp_path / "default").exists()
    assert (tmp_path / "second" / "deflect_config.json").is_file()


# ---------------------------------------------------------------------- round-trip: state dict equality


def test_round_trip_adapter_params_equal(tmp_path) -> None:
    torch.manual_seed(42)
    base = FakeViT()
    model = DeflectModel(base, TransportConfig(target_blocks=[0, 2], hidden_dim=4))

    # Perturb adapter weights so they differ from initialization.
    with torch.no_grad():
        for p in model.deflect_parameters():
            p.add_(0.1)
    saved_state = get_deflect_model_state_dict(model)

    model.save_pretrained(tmp_path)

    torch.manual_seed(42)
    fresh_base = FakeViT()
    reloaded = DeflectModel.from_pretrained(fresh_base, tmp_path, adapter_name="default")
    reloaded_state = get_deflect_model_state_dict(reloaded)

    assert _state_equal(saved_state, reloaded_state)


def test_from_pretrained_reads_config_correctly(tmp_path, vit) -> None:
    cfg = TransportConfig(target_blocks=[1], hidden_dim=4, shared=False)
    DeflectModel(vit, cfg).save_pretrained(tmp_path)

    fresh = FakeViT()
    reloaded = DeflectModel.from_pretrained(fresh, tmp_path, adapter_name="default")
    loaded_cfg = reloaded.peft_config["default"]
    assert loaded_cfg.hidden_dim == 4
    assert loaded_cfg.target_blocks == [1]


# ---------------------------------------------------------------------- error paths


def test_from_pretrained_missing_weights_raises_file_not_found(tmp_path, vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.save_pretrained(tmp_path)
    # Remove weight files to trigger the not-found branch.
    sub = tmp_path / "default"
    for name in (WEIGHTS_NAME, SAFETENSORS_WEIGHTS_NAME):
        p = sub / name
        if p.exists():
            p.unlink()

    fresh = FakeViT()
    with pytest.raises(FileNotFoundError, match="No adapter weights"):
        DeflectModel.from_pretrained(fresh, tmp_path, adapter_name="default")


# ---------------------------------------------------------------------- .bin fallback


def test_load_falls_back_to_bin_when_safetensors_absent(tmp_path, vit) -> None:
    """If only the .bin file exists, loading must succeed."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    sub = tmp_path / "default"
    sub.mkdir(parents=True)
    model.peft_config["default"].save_pretrained(sub)
    sd = get_deflect_model_state_dict(model)
    torch.save(sd, sub / WEIGHTS_NAME)
    assert not (sub / SAFETENSORS_WEIGHTS_NAME).exists()

    fresh = FakeViT()
    reloaded = DeflectModel.from_pretrained(fresh, tmp_path, adapter_name="default")
    assert _state_equal(sd, get_deflect_model_state_dict(reloaded))


# ---------------------------------------------------------------------- get_deflect_model_state_dict


def test_get_state_dict_uses_active_adapter_by_default(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    model.set_adapter("second")
    sd = get_deflect_model_state_dict(model)
    assert all(k.startswith("second.") for k in sd)


def test_get_state_dict_with_named_adapter(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    sd = get_deflect_model_state_dict(model, adapter_name="default")
    assert all(k.startswith("default.") for k in sd)


def test_get_state_dict_external_state_dict_filtered(vit) -> None:
    """When ``state_dict`` argument is provided, only keys present in the adapter are returned."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    own_sd = get_deflect_model_state_dict(model, adapter_name="default")
    # Add a noise key and pass as external state_dict.
    extended = {**own_sd, "unrelated.key": torch.tensor(0.0)}
    filtered = get_deflect_model_state_dict(model, state_dict=extended, adapter_name="default")
    assert set(filtered) == set(own_sd)


# ---------------------------------------------------------------------- set_deflect_model_state_dict


def test_set_state_dict_returns_incompatible_keys(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    sd = get_deflect_model_state_dict(model, adapter_name="default")
    result = set_deflect_model_state_dict(model, sd, adapter_name="default")
    # Should be an _IncompatibleKeys NamedTuple.
    assert hasattr(result, "missing_keys")
    assert hasattr(result, "unexpected_keys")


def test_set_state_dict_values_applied(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    sd = get_deflect_model_state_dict(model, adapter_name="default")
    mutated = {k: v.clone() + 0.01 for k, v in sd.items()}
    set_deflect_model_state_dict(model, mutated, adapter_name="default")
    new_sd = get_deflect_model_state_dict(model, adapter_name="default")
    for k in sd:
        torch.testing.assert_close(new_sd[k], mutated[k])


# ---------------------------------------------------------------------- _rewrite_adapter_prefix


def test_rewrite_adapter_prefix_renames_leading_segment() -> None:
    """A state dict saved as ``old.<rest>`` must load when the active adapter is ``new``."""
    sd = {"old.block_0.attn.lr_qkv.weight": torch.zeros(4), "old.t_map": torch.zeros(2)}
    rewritten = _rewrite_adapter_prefix(sd, "new")
    assert set(rewritten) == {"new.block_0.attn.lr_qkv.weight", "new.t_map"}


def test_rewrite_adapter_prefix_values_unchanged() -> None:
    t = torch.arange(4, dtype=torch.float)
    sd = {"alpha.x": t}
    rewritten = _rewrite_adapter_prefix(sd, "beta")
    torch.testing.assert_close(rewritten["beta.x"], t)


def test_rewrite_adapter_prefix_keys_without_dot_unchanged() -> None:
    """Keys with no dot separator are kept as-is."""
    sd = {"nodot": torch.zeros(1)}
    rewritten = _rewrite_adapter_prefix(sd, "whatever")
    assert "nodot" in rewritten


def test_saved_as_old_loads_under_new_name(tmp_path) -> None:
    """Full flow: save as adapter name 'old', reload under 'new'."""
    torch.manual_seed(0)
    base = FakeViT()
    model = DeflectModel(base, TransportConfig(target_blocks=[0]), adapter_name="old")
    saved_sd = get_deflect_model_state_dict(model, adapter_name="old")

    # Manually write a .bin with the "old" prefix.
    sub = tmp_path / "new"
    sub.mkdir(parents=True)
    model.peft_config["old"].save_pretrained(sub)
    torch.save(saved_sd, sub / WEIGHTS_NAME)

    torch.manual_seed(0)
    fresh = FakeViT()
    fresh_model = DeflectModel(fresh, TransportConfig(target_blocks=[0]), adapter_name="new")
    result = load_deflect_weights(fresh_model, sub, "new")
    # _rewrite_adapter_prefix handles the old→new rename: every key is consumed
    # and every adapter key is present.
    assert result.unexpected_keys == []
    assert result.missing_keys == []
    # The renamed adapter weights load identically.
    fresh_sd = get_deflect_model_state_dict(fresh_model, adapter_name="new")
    for k, v in saved_sd.items():
        renamed = k.replace("old.", "new.", 1)
        assert renamed in fresh_sd
        assert torch.allclose(fresh_sd[renamed], v)


# ---------------------------------------------------------------------- unfreeze save/load


def test_unfrozen_norm2_survives_save_load_round_trip(tmp_path) -> None:
    """``unfreeze=['norm2']`` makes norm2 trainable; its weights are saved with the
    adapter and restored on load."""
    torch.manual_seed(0)
    base = FakeViT()
    cfg = TransportConfig(target_blocks=[0], unfreeze=["norm2"])
    model = DeflectModel(base, cfg)

    # Perturb norm2 (and hr_qkv) so they differ from initialization.
    blk = base.blocks[0].base_layer
    with torch.no_grad():
        blk.norm2.weight.add_(0.5)
        blk.norm2.bias.add_(0.5)

    model.save_pretrained(tmp_path)
    sd = get_deflect_model_state_dict(model)
    norm2_keys = [k for k in sd if "norm2" in k]
    assert norm2_keys, "norm2 weights must appear in the saved state dict when unfrozen"

    torch.manual_seed(0)
    fresh = FakeViT()
    DeflectModel.from_pretrained(fresh, tmp_path, adapter_name="default", is_trainable=True)
    fresh_blk = fresh.blocks[0].base_layer
    assert torch.allclose(fresh_blk.norm2.weight, blk.norm2.weight)
    assert torch.allclose(fresh_blk.norm2.bias, blk.norm2.bias)


# ---------------------------------------------------------------------- adapter-scoped weights


def test_saved_state_excludes_frozen_base_attention(vit) -> None:
    """Regression: saved adapter weights are HR-QKV-scoped. The frozen pretrained
    weights (``base_layer``: attention ``qkv``/``proj``, norms, MLP) must NOT be
    bundled in -- they are redundant and would clobber a different base model on load."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    sd = get_deflect_model_state_dict(model)
    assert sd, "expected adapter weights"
    assert all("base_layer" not in k for k in sd)
    assert any("hr_qkv" in k for k in sd)


# ---------------------------------------------------------------------- full-model state_dict extraction


def test_get_state_dict_extracts_from_full_model_state_dict(vit_with_cls) -> None:
    """Regression: passing a real ``model.state_dict()`` extracts the
    adapter params (previously silently returned ``{}``). Covers all key kinds:
    in-tree adapter block, off-tree T_map, and off-tree hr_cls."""
    model = DeflectModel(
        vit_with_cls,
        TransportConfig(target_blocks=[0], t_map="low_rank", t_map_dim=8, hr_cls_token=True),
    )
    own = get_deflect_model_state_dict(model)
    from_full = get_deflect_model_state_dict(model, state_dict=model.state_dict())
    assert from_full, "must not silently return {} for a real model"
    assert set(from_full) == set(own)
    for k in own:
        torch.testing.assert_close(from_full[k], own[k])


# ---------------------------------------------------------------------- from_pretrained task dispatch


def test_from_pretrained_dispatches_on_task_type(tmp_path) -> None:
    """Regression: from_pretrained must honor the saved config's task_type."""
    torch.manual_seed(0)
    base = FakeViT()
    DeflectModel(base, TransportConfig(target_blocks=[0], task_type="DETECTION")).save_pretrained(tmp_path)
    reloaded = DeflectModel.from_pretrained(FakeViT(), tmp_path, adapter_name="default")
    assert isinstance(reloaded, DeflectModelForDetection)


# ---------------------------------------------------------------------- safetensors unavailable


def test_safe_serialization_falls_back_to_bin_without_safetensors(tmp_path, vit, monkeypatch) -> None:
    """With safetensors not importable, ``safe_serialization=True`` writes the .bin file."""
    monkeypatch.setitem(sys.modules, "safetensors.torch", None)
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.save_pretrained(tmp_path, safe_serialization=True)
    assert (tmp_path / "default" / WEIGHTS_NAME).is_file()
    assert not (tmp_path / "default" / SAFETENSORS_WEIGHTS_NAME).exists()


def test_loading_without_modules_to_save_keys_leaves_those_modules_untouched(vit) -> None:
    """A state dict lacking the ``modules_to_save`` section loads; the modules keep their values."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0], modules_to_save=["blocks.2"]))
    before = {k: v.clone() for k, v in vit.blocks[2].state_dict().items()}
    sd = {k: v for k, v in get_deflect_model_state_dict(model).items() if "modules_to_save" not in k}
    set_deflect_model_state_dict(model, sd)
    assert all(torch.equal(before[k], v) for k, v in vit.blocks[2].state_dict().items())


def test_from_pretrained_unknown_deflect_type_raises_value_error(tmp_path) -> None:
    """Regression: an unregistered saved type raises the registry's clear
    ``ValueError`` instead of a bare ``KeyError`` from a direct dict lookup."""
    sub = tmp_path / "default"
    sub.mkdir()
    (sub / "deflect_config.json").write_text(json.dumps({"deflect_type": "NOPE"}))
    with pytest.raises(ValueError, match="Unknown deflect_type 'NOPE'"):
        DeflectModel.from_pretrained(FakeViT(), tmp_path)


# ---------------------------------------------------------------------- adapter checkpoint layout and round trips


def test_adapter_state_dict_keys_are_the_documented_set(vit_with_cls) -> None:
    """``<adapter>.layers.<block path>.<module>``, ``<adapter>.aux.<name>``, and
    ``<adapter>.modules_to_save.<module>`` -- nothing else."""
    cfg = TransportConfig(
        target_blocks=[0], unfreeze=["norm2"], t_map="low_rank", t_map_dim=4, modules_to_save=["blocks.3.norm1"]
    )
    model = DeflectModel(vit_with_cls, cfg)
    expected = (
        {f"default.layers.blocks.0.attn.hr_qkv.{p}" for p in ("weight", "bias")}
        | {f"default.layers.blocks.0.base_layer.norm2.{p}" for p in ("weight", "bias")}
        | {f"default.aux.t_map.{i}.{p}" for i in (0, 2, 4, 6, 8) for p in ("weight", "bias")}
        | {"default.aux.hr_cls.hr_cls_token"}
        | {f"default.modules_to_save.blocks.3.norm1.{p}" for p in ("weight", "bias")}
    )
    assert set(get_deflect_model_state_dict(model)) == expected


def test_unfrozen_weights_survive_resave_after_from_pretrained(tmp_path) -> None:
    """Regression: the saved set was read from live ``requires_grad``, so an
    ``unfreeze``d module loaded with ``is_trainable=False`` (frozen) was dropped
    from the next save. It is now derived from the config."""
    torch.manual_seed(0)
    model = DeflectModel(FakeViT(), TransportConfig(target_blocks=[0], unfreeze=["norm2"]))
    model.save_pretrained(tmp_path)
    reloaded = DeflectModel.from_pretrained(FakeViT(), tmp_path)
    assert _state_equal(get_deflect_model_state_dict(model), get_deflect_model_state_dict(reloaded))


@pytest.mark.parametrize("safe_serialization", [True, False])
def test_exact_round_trip_reports_no_missing_or_unexpected_keys(tmp_path, safe_serialization) -> None:
    """Regression: loading an exact checkpoint reported every frozen pretrained
    weight of the adapted blocks as missing."""
    torch.manual_seed(0)
    cfg = TransportConfig(target_blocks=[0, 2], unfreeze=["norm2"])
    DeflectModel(FakeViT(), cfg).save_pretrained(tmp_path, safe_serialization=safe_serialization)
    assert (tmp_path / "default" / weights_file(safe_serialization)).is_file()
    fresh = DeflectModel(FakeViT(), TransportConfig(target_blocks=[0, 2], unfreeze=["norm2"]))
    result = load_deflect_weights(fresh, tmp_path / "default", "default")
    assert result.missing_keys == []
    assert result.unexpected_keys == []


def test_missing_adapter_keys_are_reported(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    sd = get_deflect_model_state_dict(model)
    del sd["default.layers.blocks.0.attn.hr_qkv.bias"]
    result = set_deflect_model_state_dict(model, sd)
    assert result.missing_keys == ["default.layers.blocks.0.attn.hr_qkv.bias"]
    assert result.unexpected_keys == []


@pytest.mark.parametrize("safe_serialization", [True, False])
def test_multi_adapter_round_trip(tmp_path, safe_serialization) -> None:
    torch.manual_seed(0)
    model = DeflectModel(FakeViT(), TransportConfig(target_blocks=[0], hidden_dim=4))
    model.add_adapter("second", TransportConfig(target_blocks=[2], unfreeze=["norm2"]))
    with torch.no_grad():
        for p in model.deflect_parameters():
            p.add_(0.1)
    model.save_pretrained(tmp_path, safe_serialization=safe_serialization)
    assert all((tmp_path / name / weights_file(safe_serialization)).is_file() for name in ("default", "second"))

    torch.manual_seed(0)
    reloaded = DeflectModel.from_pretrained(FakeViT(), tmp_path, adapter_name="default")
    reloaded.add_adapter("second", DeflectConfig.from_pretrained(tmp_path / "second"))
    load_deflect_weights(reloaded, tmp_path / "second", "second")
    for name in ("default", "second"):
        assert _state_equal(
            get_deflect_model_state_dict(model, adapter_name=name),
            get_deflect_model_state_dict(reloaded, adapter_name=name),
        )


# ---------------------------------------------------------------------- tied (shared=True) weights


@pytest.mark.parametrize("safe_serialization", [True, False])
def test_shared_adapter_round_trips_and_stays_tied(tmp_path, safe_serialization) -> None:
    """Regression: safetensors refused the tied ``hr_qkv`` tensors, so a
    ``shared=True`` adapter could not be saved with the default format."""
    torch.manual_seed(0)
    model = DeflectModel(FakeViT(), TransportConfig(target_blocks=[0, 1, 2], shared=True))
    with torch.no_grad():
        for p in model.deflect_parameters():
            p.add_(0.1)
    model.save_pretrained(tmp_path, safe_serialization=safe_serialization)
    assert (tmp_path / "default" / weights_file(safe_serialization)).is_file()

    torch.manual_seed(0)
    reloaded = DeflectModel.from_pretrained(FakeViT(), tmp_path, is_trainable=True)
    blocks = reloaded.base_model.blocks
    assert blocks[1].attn.hr_qkv is blocks[0].attn.hr_qkv
    assert blocks[2].attn.hr_qkv is blocks[0].attn.hr_qkv
    assert _state_equal(get_deflect_model_state_dict(model), get_deflect_model_state_dict(reloaded))


# ---------------------------------------------------------------------- checkpoint format


def test_loading_a_0_1_checkpoint_fails_with_a_migration_hint(tmp_path) -> None:
    """deflect 0.2.0 changed the adapter key layout; 0.1.x checkpoints are refused clearly."""
    model = DeflectModel(FakeViT(), TransportConfig(target_blocks=[0], t_map="low_rank", t_map_dim=4))
    sub = tmp_path / "default"
    model.peft_config["default"].save_pretrained(sub)
    hr_qkv = model.base_model.blocks[0].attn.hr_qkv
    old_layout = {  # the 0.1.x key layout
        "default.block_0.attn.hr_qkv.weight": hr_qkv.weight.detach().clone(),
        "default.block_0.attn.hr_qkv.bias": hr_qkv.bias.detach().clone(),
        "default.t_map.0.weight": torch.zeros(4, 16),
    }
    torch.save(old_layout, sub / WEIGHTS_NAME)
    with pytest.raises(ValueError, match=r"deflect 0\.1\.x.*Migrating from 0\.1"):
        DeflectModel.from_pretrained(FakeViT(), tmp_path)


def test_modules_to_save_are_extracted_from_a_full_model_state_dict(vit) -> None:
    """The full-state-dict path reads ``modules_to_save`` from the given dict, like adapter weights."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0], modules_to_save=["blocks.2.norm1"]))
    full = {k: v + 1.0 for k, v in model.state_dict().items()}
    extracted = get_deflect_model_state_dict(model, state_dict=full)
    torch.testing.assert_close(
        extracted["default.modules_to_save.blocks.2.norm1.weight"], full["base_model.blocks.2.norm1.weight"]
    )


def test_missing_modules_to_save_keys_are_reported(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0], modules_to_save=["blocks.2.norm1"]))
    sd = {k: v for k, v in get_deflect_model_state_dict(model).items() if "modules_to_save" not in k}
    result = set_deflect_model_state_dict(model, sd)
    assert sorted(result.missing_keys) == [
        "default.modules_to_save.blocks.2.norm1.bias",
        "default.modules_to_save.blocks.2.norm1.weight",
    ]


# ---------------------------------------------------------------------- what is saved


def test_hand_unfrozen_pretrained_submodules_are_not_saved(vit) -> None:
    """The saved set comes from the config (``unfreeze``, ``modules_to_save``), not
    from live ``requires_grad``: a pretrained submodule unfrozen by hand is not saved."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    vit.blocks[0].base_layer.norm1.requires_grad_(True)
    assert not any("norm1" in k for k in get_deflect_model_state_dict(model))


def test_keys_outside_the_known_sections_raise(vit) -> None:
    """Any adapter key outside ``layers``/``aux``/``modules_to_save`` is refused (in
    0.1.x such keys came back as ``unexpected_keys``)."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    sd = {**get_deflect_model_state_dict(model), "default.foo.bar": torch.zeros(1)}
    with pytest.raises(ValueError, match=r"default\.foo\.bar|foo\.bar"):
        set_deflect_model_state_dict(model, sd)


def test_adding_a_trainable_adapter_unfreezes_an_adapter_loaded_frozen(tmp_path) -> None:
    """PEFT parity (``inject_adapter`` re-applies the active set with the new config's
    ``inference_mode``; ``set_adapter`` defaults to ``inference_mode=False``): an active
    adapter loaded with ``is_trainable=False`` becomes trainable again."""
    torch.manual_seed(0)
    DeflectModel(FakeViT(), TransportConfig(target_blocks=[0])).save_pretrained(tmp_path)
    model = DeflectModel.from_pretrained(FakeViT(), tmp_path)
    assert {p.requires_grad for p in model.deflect_parameters("default")} == {False}
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    assert {p.requires_grad for p in model.deflect_parameters("default")} == {True}
    model.set_adapter("default", inference_mode=True)
    assert {p.requires_grad for p in model.deflect_parameters("default")} == {False}
