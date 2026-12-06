# 开发与验收

[返回入口](../README.md) · [结构与职责](architecture.md)

自有实现位于 `lagrangian_baselines/`，运行产物位于仓库根目录 `outputs/<任务>/<模型>/`。上游源码、其他 baseline、数据和已有权重／指标保持独立；正式代码不导入 tests、outputs 或其他 baseline Python 包。

修改或新增基础能力前，先检索当前上游接口；能直接复用就不再自写。需要场景适配时，在[上游复用边界](architecture.md#上游复用边界)说明具体缺口；以相同输入核对语义和成本，不因为名称相似而替换物理或评估协议。

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest lagrangian_baselines/hvi3d/tests -q
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -m pytest \
  lagrangian_baselines/hvi3d/tests/test_graph_model.py \
  lagrangian_baselines/hvi3d/tests/test_core_sampling.py -q
.venv/bin/ruff check lagrangian_baselines/hvi3d
.venv/bin/ruff format --check lagrangian_baselines/hvi3d
```

DDP 测试启动三个本机 Gloo 进程，要求可用的本机网络；CUDA 专项需要可见且空闲的 GPU。沙箱权限导致的不可见／连接失败应单独报告，不能当成正确性通过，也不应删除测试规避。

测试集中覆盖物理变换及七场 loss、FP64 指标、严格半径边界、完整边多重集及顺序、十跳输出和全部梯度、九跳反例、分区概率、HDF5 多布局读取、训练恢复、冻结验证、DDP 样本权重、评估完整集合、身份和导出提交。图 oracle 与小数据 fixture 放在 `tests/helpers.py`。

测试按行为归属组织：`test_cli.py` 验证配置与 launcher；`test_data_reading.py` 验证 reader；`test_windows.py` 验证相邻帧抽样；`test_core_sampling.py` 验证监督 core；`test_export.py` 验证 H5/XMF；`test_training.py` 与 `test_distributed.py` 验证更新、恢复和锁；`test_evaluation.py` 验证集合选择、worker、汇总与续跑。正式模块不导入测试辅助代码。

当前简洁性重构的实际云端验证见[验证记录](simplicity_refactor.md)，需要本地数据、权重、CUDA 或外部 reader 的后续步骤见[本地交接](simplicity_handoff.md)。首次目录迁移的[历史验证](refactor_validation.md)单独保留；历史测试次数不代表后续修改已经通过。

| 诊断命令 | 职责 |
|---|---|
| `benchmark` | 固定真实窗口，复用 prepare_sample 和 train_update；支持单卡或 DDP |
| `plot-training` | 读取当前运行配置与日志，导出 PNG/PDF |
| `check-env` | 实际安装版本、编译 CUDA 版本及 native GNN 前后向；包来源未知时明确记录 |
| `check-h5` | 在 NLS 环境中用独立 reader 读回，生成逐字段字节摘要 |
| `check-xmf` | 独立 VTK 进程读取 XMF，与 H5 oracle 比对 |

HDF5 和 VTK 的读回使用分开的进程，避免两套底层库相互影响。自有环境依赖统一在 `requirements.txt`；训练、推理和 help 无需导入 matplotlib。

执行优化先通过严格 FP32 小图／梯度测试，再做固定真实输入和多步 BF16 重复验证。GPU sum 聚合存在非确定性；必须有独立旧代码 A/A 对照证明误差范围有效，不能把任意差异都归因于浮点噪声。收益用独立进程 A/B/B/A 的实际工作量和热测量报告；冷启动、阶段 profile、完整更新时间分别列出。

新 checkpoint 格式为 `hvi3d_checkpoint_v2`。训练恢复不支持旧工件回退；离线转换只做一次、核对逐张量不变并保存来源摘要。每次启动生成一次源码／依赖来源记录，checkpoint 引用该启动记录。当前数据指纹覆盖 index 与 case H5 的绑定及状态；VDS/external-raw 的底层 backing 文件尚未纳入，真实使用情况与最小修复按本地交接的 F08 先盘点，不能据此声称所有支持布局都具备完整恢复身份保护。
