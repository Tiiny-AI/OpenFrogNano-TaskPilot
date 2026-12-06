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
        raise ContractError(f"checkpoint 模型目录不可用：{exc}") from exc
    if not root.is_dir() or "latest" in root.parts:
        raise ContractError("checkpoint 模型目录必须为固定目录，不能解析到 latest")
    required = {"config.json", "tokenizer_config.json"}
    for name in required:
        _file(root, name)
    vocabulary = [name for name in ("tokenizer.json", "tokenizer.model", "vocab.json", "merges.txt")
                  if (root / name).is_file()]
    if not ({"tokenizer.json", "tokenizer.model"} & set(vocabulary)
            or {"vocab.json", "merges.txt"} <= set(vocabulary)):
        raise ContractError("checkpoint 缺少 tokenizer 词表文件")
    for name in vocabulary:
        _file(root, name)
    config, _ = read_json_file(_file(root, "config.json"))
    tokenizer, _ = read_json_file(_file(root, "tokenizer_config.json"))
    if type(config) is not dict or not config or type(tokenizer) is not dict:
        raise ContractError("checkpoint 模型／tokenizer 配置必须为有效对象")
    templates = [name for name in ("chat_template.jinja", "chat_template.json") if (root / name).is_file()]
    if not _valid_template(tokenizer.get("chat_template")) and not templates:
        raise ContractError("checkpoint 缺少实际 chat template")
    for name in templates:
        path = _file(root, name)
        value = read_json_file(path)[0] if path.suffix == ".json" else path.read_text(encoding="utf-8")
        if not _valid_template(value):
            raise ContractError("checkpoint chat template 无效或为空")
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
            raise ContractError("checkpoint 分片索引缺少有效 weight_map")
        for shard in mapping.values():
            _shape(shard, RELATIVE, "weight_map 分片路径")
        for shard in set(mapping.values()):
            if not shard.endswith((".safetensors", ".bin")):
                raise ContractError("checkpoint 分片文件扩展名无效")
            try:
                _file(root, shard)
            except ContractError as exc:
                raise ContractError(f"checkpoint 权重分片不可用：{shard}") from exc
        has_weights = True
    if not has_weights:
        raise ContractError("checkpoint 缺少 HF 权重或分片索引")
    return str(root)


# 池校验是纯读：每个环境两次共享盘往返，串行 5189 个环境约 65 秒，8 线程实测 8.1 秒。
# 线程只阻塞在 I/O 上；结果按 index 顺序消费，多处同时出错时报出的第一处与串行一致。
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
