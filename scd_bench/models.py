"""Model registry: short aliases for pinned Hugging Face checkpoints.

Revisions are commit hashes verified on the Hugging Face Hub on 2026-12-22.
`--model` accepts an alias below or any Hugging Face model id; for an id not
listed here, pass `--revision` to pin it (the resolved commit is recorded either way).
"""
from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    alias: str
    repo_id: str
    revision: str | None
    params: str = ""


MODELS: dict[str, ModelSpec] = {m.alias: m for m in (
    ModelSpec("smollm2-135m", "HuggingFaceTB/SmolLM2-135M-Instruct",
              "12fd25f77366fa6b3b4b768ec3050bf629380bac", "135M"),
    ModelSpec("smollm2-360m", "HuggingFaceTB/SmolLM2-360M-Instruct",
              "a10cc1512eabd3dde888204e902eca88bddb4951", "360M"),
    ModelSpec("smollm2-1.7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct",
              "31b70e2e869a7173562077fd711b654946d38674", "1.7B"),
)}
DEFAULT_MODEL = "smollm2-135m"

# Files needed to run a checkpoint; skips ONNX and other alternative formats.
DOWNLOAD_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.jinja", "tokenizer*"]


def resolve_model(name: str, revision: str | None = None) -> ModelSpec:
    """Alias -> registry entry (an explicit revision must match it); other names -> as given."""
    if name in MODELS:
        spec = MODELS[name]
        if revision is not None and revision != spec.revision:
            raise ValueError(f"{name} is pinned to {spec.revision}; got --revision {revision}")
        return spec
    for spec in MODELS.values():
        if name == spec.repo_id and revision in (None, spec.revision):
            return spec
    alias = name.rsplit("/", 1)[-1].lower()
    return ModelSpec(alias, name, revision)
