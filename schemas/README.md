# 交换协议

已提供 17 种 v1 JSON Schema（Draft 2020-12）：任务／环境的七种协议，以及 checkpoint、solver-profile、environment-index、run-config、calibration-context、validation-record、grade-record、attempt-record、calibration-summary 和 dataset。依据 [02-任务协议](../../docs/frognano/taskpilot/02-task-environment-protocol.md) 与 [03-运行接口设计](../../docs/frognano/taskpilot/03-checkpoint-dataset-runtime-protocol.md)。

这些文件由 `src/taskpilot/contracts/shapes.py` 导出，不手工维护第二份定义。在仓库执行 `python3 scripts/export_schemas.py --check` 检查副本一致性；已确认的定义修改后，不带 `--check` 重新导出。

JSON Schema 描述字段结构；引用、摘要、实验和录取语义由各自运行检查完成，见 [CLI 与路径基准](../docs/03-runtime-interfaces.md)。版本／revision／计数要求整数表示，不接受布尔值或 `1.0`。草稿 TOML 可缺少待定字段，完整 frozen JSON 按 run-config schema 检查。
