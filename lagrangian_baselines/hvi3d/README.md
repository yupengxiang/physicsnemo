# HVI3D GNS 基线

基于 PhysicsNeMo 原生 MeshGraphNet，学习**当前物理状态 → 下一帧七物理场增量**。本目录保存代码、配置和当前文档；实验产物位于仓库根目录的 `outputs/hvi3d/gns/`。

模型 **1,794,320 参数**，processor 宽度 128、十轮消息传递。训练每样本为目标 16K 的局部 core 加完整十跳 halo，只监督 core；推理每一步使用全分辨率完整图。

默认三卡各一例、不累积，有效 batch 为 3；120k 更新、5k 预热，峰值 LR `0.001 × sqrt(3/32)`，余弦衰减末端比例 0.1。BF16、原生节点预投影和五段 activation checkpoint。

| 入口 | 内容 |
|---|---|
| [结构与职责](docs/architecture.md) | 模块分工及调用关系 |
| [物理与实验协议](docs/protocol.md) | 输入、增量、局部样本权重、图、指标与计时 |
| [开发说明](docs/development.md) | 测试、诊断、工件与数值验收 |
| [简洁性重构与验证](docs/simplicity_refactor.md) | 本轮修复、接口收敛和实际云端证据 |
| [本地 agent 交接](docs/simplicity_handoff.md) | 剩余数据布局、CUDA、生产工件与独立读回验收 |

## 目录

```text
PhysicsNeMo/
├── lagrangian_baselines/hvi3d/
│   ├── cli.py, config.py, schema.py, task.py, checkpoint.py
│   ├── models/gns.py
│   ├── configs/gns_train.yaml, gns_eval.yaml
│   ├── data/, graph/, training/, evaluation/, runtime/
│   ├── diagnostics/, tests/, docs/
│   ├── requirements.txt
│   └── scripts/setup_env.sh
└── outputs/hvi3d/gns/      # 权重、日志、指标、图表；Git 忽略
```

## 环境

以下命令均从仓库根目录执行。基础环境为 Python 3.12、PyTorch 2.13.0+cu130；自有训练、评估、绘图和测试依赖统一在 [requirements.txt](requirements.txt)。安装脚本在现有 `.venv` 中安装依赖并验证环境：

```bash
bash lagrangian_baselines/hvi3d/scripts/setup_env.sh
```

日常使用 `.venv/bin/python` 或 `uv run --no-sync python`；`uv sync` 会按上游锁文件同步环境，可能移除单独安装的依赖。

## 训练与恢复

```bash
.venv/bin/python -m lagrangian_baselines.hvi3d train \
  --config lagrangian_baselines/hvi3d/configs/gns_train.yaml \
  --output-dir outputs/hvi3d/gns/runs/new_run \
  --gpus 1 2 3
```

日志、`last.pt`、`best.pt`、固定 Valid bank 和最佳检查点位于指定输出目录。短运行可加 `--stop-after 20`，不会压缩学习率日程。恢复使用相同配置、数据、归一化、卡数及累积数：

```bash
.venv/bin/python -m lagrangian_baselines.hvi3d train \
  --config lagrangian_baselines/hvi3d/configs/gns_train.yaml \
  --output-dir outputs/hvi3d/gns/runs/new_run \
  --gpus 1 2 3 \
  --resume outputs/hvi3d/gns/runs/new_run/last.pt
```

当目标更新数等于 checkpoint 已提交的更新数时，恢复会补齐未完成的验证和结果发布，不再执行 optimizer 更新。恢复到新空目录时，会先在该目录保存对应的 `last.pt`；已有运行目录仍从自己的 `last.pt` 恢复。训练阶段进度统一记录在 `progress.rankN.json`，验证评分和最佳代次记录在 `validation.jsonl`、`best.json`。

## 推理

本机已有的 110k／120k 评估权重位于 `outputs/hvi3d/gns/checkpoints/`。它们采用当前 v2 格式，只含评估权重；新训练生成的 `last.pt` 另外保存完整恢复状态。

```bash
.venv/bin/python -m lagrangian_baselines.hvi3d evaluate \
  --config lagrangian_baselines/hvi3d/configs/gns_eval.yaml \
  --checkpoint outputs/hvi3d/gns/checkpoints/step_110000.pt \
  --output-dir outputs/hvi3d/gns/evaluation/new_run \
  --gpus 0 1 2 3 --splits test valid
```

每卡独立处理工况，test 完成后再运行 valid。默认每例完整图推进 36 帧，只保存逐例指标和汇总；`--splits test --case trajectory_000407` 可指定单例，`--case-file` 可指定 JSON 列表。卡被占用时可用 `--wait-gpu 秒数` 等待。

`--resume` 跳过身份一致且完整的结果，失败或缺失工况从第一帧重跑；配置身份变化需要新输出目录。显式加 `--export-trajectories` 才生成 H5/XMF；为已有指标补导出时使用 `--resume --export-trajectories`。缺失工况时不生成完整划分总分。

若 H5/XMF 已完成且 H5 内有指标报告，但 `metrics.json` 尚未提交，恢复会直接补提交指标；若指标 JSON 和 H5 报告都缺失，则从第一帧重算。已有有效指标 JSON 时，父进程依据该报告和完整导出配对判断跳过。单例或短 rollout 的汇总记录实际请求范围与完成状态，不声明其满足完整 benchmark 范围。

评估配置现名为 `gns_eval.yaml`。已有启动脚本若显式指定旧名 `gns_inference.yaml`，请更新该路径；配置键值、公共命令和既有 v2 权重格式保持不变。当前本地验收清单见[重构交接](docs/simplicity_handoff.md)，首次目录迁移记录保留在[结构交接](docs/refactor_handoff.md)。

## 测速与曲线

```bash
.venv/bin/python -m lagrangian_baselines.hvi3d.diagnostics benchmark \
  --config lagrangian_baselines/hvi3d/configs/gns_train.yaml \
  --gpus 3 --case trajectory_000571 --frame 6 \
  --checkpoint outputs/hvi3d/gns/checkpoints/step_110000.pt \
  --output outputs/hvi3d/gns/reports/benchmark.json

.venv/bin/python -m lagrangian_baselines.hvi3d.diagnostics plot-training \
  --run outputs/hvi3d/gns/runs/new_run \
  --output outputs/hvi3d/gns/reports/new_run
```

benchmark 默认预热 3 次、测量 20 次；`--profile` 增加同步后的阶段计时，不能与普通端到端计时混用。曲线导出 PNG/PDF，读取实际日志中的七场 loss、固定验证、学习率、梯度、更新时间与显存。
