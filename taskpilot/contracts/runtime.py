"""Offline checks for fixed HF exports and environment indices."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from taskpilot.contracts.bundle import _artifact, _file, _same, read_json_file
from taskpilot.contracts.shapes import ContractError, RELATIVE, _shape, validate_document


def _valid_template(value) -> bool:
    if type(value) is str:
        return bool(value.strip())
    if type(value) is dict:
        return bool(value) and all(type(k) is str and k.strip() and type(v) is str and v.strip() for k, v in value.items())
    if type(value) is list and value:
        return all(type(item) is dict and type(item.get("name")) is str and item["name"].strip()
                   and type(item.get("template")) is str and item["template"].strip() for item in value)
    return False


def check_checkpoint(model_dir: Path) -> str:
    """Check a fixed HF directory without a manifest, file inventory or weight reads."""
    validate_document("checkpoint", str(model_dir))
    try:
        root = Path(model_dir).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ContractError(f"Checkpoint model directory unavailable: {exc}") from exc
    if not root.is_dir() or "latest" in root.parts:
        raise ContractError("Checkpoint model directory must be pinned and must not resolve to latest")
    required = {"config.json", "tokenizer_config.json"}
    for name in required:
        _file(root, name)
    vocabulary = [name for name in ("tokenizer.json", "tokenizer.model", "vocab.json", "merges.txt")
                  if (root / name).is_file()]
    if not ({"tokenizer.json", "tokenizer.model"} & set(vocabulary)
            or {"vocab.json", "merges.txt"} <= set(vocabulary)):
        raise ContractError("Checkpoint has no tokenizer vocabulary file")
    for name in vocabulary:
        _file(root, name)
    config, _ = read_json_file(_file(root, "config.json"))
    tokenizer, _ = read_json_file(_file(root, "tokenizer_config.json"))
    if type(config) is not dict or not config or type(tokenizer) is not dict:
        raise ContractError("Checkpoint model and tokenizer configurations must be valid objects")
    templates = [name for name in ("chat_template.jinja", "chat_template.json") if (root / name).is_file()]
    if not _valid_template(tokenizer.get("chat_template")) and not templates:
        raise ContractError("Checkpoint is missing a chat template")
    for name in templates:
        path = _file(root, name)
        value = read_json_file(path)[0] if path.suffix == ".json" else path.read_text(encoding="utf-8")
        if not _valid_template(value):
            raise ContractError("Checkpoint chat template is invalid or empty")
    has_weights = False
    for name in ("model.safetensors", "pytorch_model.bin"):
        if (root / name).is_file():
            _file(root, name)
            has_weights = True
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if not (root / name).is_file():
            continue
        index, _ = read_json_file(_file(root, name))
        mapping = index.get("weight_map") if type(index) is dict else None
        if type(mapping) is not dict or not mapping or any(type(k) is not str or not k for k in mapping):
            raise ContractError("Checkpoint shard index is missing a valid weight_map")
        for shard in mapping.values():
            _shape(shard, RELATIVE, "weight_map shard path")
        for shard in set(mapping.values()):
            if not shard.endswith((".safetensors", ".bin")):
                raise ContractError("Invalid checkpoint shard extension")
            try:
                _file(root, shard)
            except ContractError as exc:
                raise ContractError(f"Checkpoint weight shard unavailable: {shard}") from exc
        has_weights = True
    if not has_weights:
        raise ContractError("Checkpoint has neither HF weights nor a shard index")
    return str(root)


# Validation reads each environment from shared storage twice. For 5,189 environments, eight threads took 8.1 seconds versus about 65 seconds in serial.
# Threads wait on I/O. Consuming results in index order reports the same first error as serial validation.
ENVIRONMENT_INDEX_WORKERS = 8


def check_environment_index(manifest_path: Path) -> dict:
    """Environment paths are relative to the index's parent directory."""
    index, _ = read_json_file(manifest_path)
    validate_document("environment-index", index)
    root = manifest_path.parent.resolve()

    def check(ref):
        env, digest = read_json_file(_artifact(root, ref))
        validate_document("environment", env)
        _same((env["environment_id"], env["revision"]), (ref["environment_id"], ref["revision"]), "environment-index")
        inventory, _ = read_json_file(_artifact(root, env["existing_tests"]))
        validate_document("existing-tests", inventory)

    with ThreadPoolExecutor(max_workers=ENVIRONMENT_INDEX_WORKERS) as executor:
        for _ in executor.map(check, index["environments"]):
            pass
    return index
