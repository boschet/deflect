"""Package constants: method and task names, file names, adapter checkpoint sections.

``DeflectType`` and ``TaskType`` mirror :class:`peft.PeftType` and
:class:`peft.TaskType` as plain string constants, so config strings are typo-safe.

File names deliberately differ from PEFT's (``adapter_config.json``,
``adapter_model.safetensors``, ``adapter_model.bin``) so a deflect adapter and a
peft adapter can share a directory.
"""

from __future__ import annotations

from typing import Final


class DeflectType:
    TRANSPORT: Final[str] = "TRANSPORT"


class TaskType:
    DETECTION: Final[str] = "DETECTION"
    FEATURE_EXTRACTION: Final[str] = "FEATURE_EXTRACTION"


CONFIG_NAME: Final[str] = "deflect_config.json"
# Naming follows PEFT's convention: ``WEIGHTS_NAME`` is the .bin (torch) file,
# ``SAFETENSORS_WEIGHTS_NAME`` is the safetensors file.
WEIGHTS_NAME: Final[str] = "deflect_model.bin"
SAFETENSORS_WEIGHTS_NAME: Final[str] = "deflect_model.safetensors"

# An adapter's state dict is keyed ``<adapter>.<section>.<path>``; see
# ``deflect.utils.save_and_load``.
LAYERS: Final[str] = "layers"
AUX: Final[str] = "aux"
MODULES_TO_SAVE: Final[str] = "modules_to_save"
ADAPTER_SECTIONS: Final[tuple[str, ...]] = (LAYERS, AUX, MODULES_TO_SAVE)
