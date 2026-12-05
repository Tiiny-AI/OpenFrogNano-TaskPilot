# 最小样例

`bundle/` 是用户确认协议的离线 fixture，包含一个任务的 r1／r2、共享环境、共享 gold、独立 grading／provenance 清单及相应 solver JSONL。r2 只修订描述，复用同一补丁和隐藏测试文件；来源记录明确为手工 fixture，不代表 GLM 调用或策略反馈。

所有资源校验值对应实际文件。`fixture/toy-calculator`、全 `1` 的 commit、`example.invalid` 镜像及全 `0` 的镜像摘要是虚构身份；不用于训练，不宣称容器或任务可执行，现有 SWE agent 接入仍需适配。

```bash
./taskpilot/scripts/taskpilot check-bundle ./taskpilot/examples/bundle
./taskpilot/scripts/taskpilot show-solver-input ./taskpilot/examples/bundle tasks/task-001/r1.json
```

`solver/tasks.jsonl` 是两条白名单转换结果，测试核对其与清单一致；它同时含两个历史版本，仅作协议演示，不作为训练集发布。

完整 checkpoint／profile／配置／dataset 关联样例由 `scripts/build_offline_example.py` 在仓库之外的全新目录创建，详见 [运行接口](../docs/03-runtime-interfaces.md)。其中权重文件是说明文字，验证／校准均为构造记录；仅演示协议，不用于推理或训练。小型静态任务样例保留入库；真实权重、轨迹及凭据不入库。
