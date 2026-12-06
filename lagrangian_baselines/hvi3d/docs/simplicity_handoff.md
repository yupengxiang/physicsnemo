# 简洁性重构：本地 agent 实际交接

[任务入口](../README.md) · [本轮实现与云端验证](simplicity_refactor.md) · [架构](architecture.md)

## 接手范围

本轮从 `a82ae7b281ad95816ad1a0997228ca82a5b6a155` 实施审阅计划，继续交付到 [PR #1](https://github.com/yupengxiang/physicsnemo/pull/1) 的 `refactor/hvi3d-module-boundaries` 分支。代码改动、已执行验证和实现指纹见本轮记录；接手时记录实际 `git rev-parse HEAD`，并核对后续是否有新提交。

云端已经实现 F01–F07、S01–S06。F08 需要真实 HDF5 布局证据，尚未改变 reader 支持范围或数据 identity；S07 低收益候选没有实施。官方代码、根依赖、两份实验 YAML、科学协议和已有数据/权重保持原样。

继续在同一 PR 分支补齐以下缺口；若发现本次引入的问题，修复后记录真实验证。不重做目录迁移，不重训 120k 步，不重跑全 Test/Valid。GPU、生产工件和独立读回尚未验收，PR 保持 draft。

## 0. 固定版本与输入

使用当前已能运行项目的本地 Python 3.12 / torch 2.13.0+cu130 环境，不运行 `uv sync` 改写依赖。先记录环境和实际输入，输出全部使用新的目录。下面的路径变量须替换为真实存在的输入；GPU 选择当前空闲卡。

```bash
git rev-parse HEAD
git status --short
git diff --name-only a82ae7b281ad95816ad1a0997228ca82a5b6a155..HEAD -- . ':!lagrangian_baselines/**'

HVI_PYTHON="$PWD/.venv/bin/python"
HVI_GPU=0
HVI_ACCEPTANCE=outputs/hvi3d/gns/simplicity_acceptance
"$HVI_PYTHON" -m lagrangian_baselines.hvi3d.diagnostics check-env \
  --output "$HVI_ACCEPTANCE/env.json"
```

范围检查应无官方目录变更。若有用户的未提交改动，先记录并隔离，不能清除。需要真实 main/evaluation index、冻结 normalization、既有 v2 权重，以及可用的 NLS 和 VTK 解释器。完整训练恢复另需 optimizer/RNG 与同目录 validation/best 历史；weights-only 不能替代。

## 1. F08：先盘点真实布局，再决定最小修复

状态：`WAITING_FOR_LOCAL_LAYOUT_INVENTORY`。云端合成探针证明当前 VDS/external-raw 的 backing 数据变化可能不改变 fingerprint；这不证明真实 canonical 使用这些布局，也不证明历史结果错误。

盘点 main/evaluation index 对实际 case 的绑定，以及实际消费的七字段、三项静态引用、times、导出需要的 particle_id、存在的 case_name dataset。记录：实际文件/组、shape、dtype/endian、chunk/filter、是否 VDS、external raw backing。仅读取布局元数据，不遍历大数组；metric-only 仍不要求或读取粒子 ID 的值。

普通 index `ExternalLink` 指向 case H5 与 dataset 的 `external` raw storage 是不同机制，不能混为一谈。可使用 h5py 的 `dataset.is_virtual`、`dataset.virtual_sources()`、`dataset.external` 等元数据检查，但不要先建立通用递归数据依赖框架。

按证据执行其中一个最小方案：

| 真实布局 | 所需修改 | 验收 |
|---|---|---|
| 实际任务未使用 VDS/external-raw | 在 fingerprint / 请求 identity 构建阶段明确拒绝未完整追踪的布局，收窄正式支持承诺及对应测试 | 对已有完整 metrics 的输出再次请求也必须拒绝，不能因 completed_case 而绕过 |
| 实际任务使用其中一种布局 | 在同一身份边界补入已观察到的 backing 文件身份 | 改 backing 数据必须改变身份；旧结果与旧 checkpoint 不得按原身份复用 |

检查必须早于父进程 `completed_case` 和训练 resume。只在 `_field/read_*` 拒绝不合格，因为完整结果复用可能根本不启动 worker。普通读取、mmap eligibility、原始行范围保护保持；不要更改原数据让它迎合实现。

## 2. CUDA 图与采样回归

状态：`NOT_RUN`，云端没有 CUDA device/driver。S04 改了近边界 CPU 谓词的返回表示，并移除了生产统计；数学表达式未变，仍需真实 GPU 路径证明。

```bash
CUDA_VISIBLE_DEVICES="$HVI_GPU" "$HVI_PYTHON" -m pytest \
  lagrangian_baselines/hvi3d/tests/test_graph_model.py \
  lagrangian_baselines/hvi3d/tests/test_core_sampling.py -q -ra
```

保留原断言和容差，核对完整边多重集/稳定顺序、自环/重边、严格半径和 CPU ambiguity 路径、CPU/CUDA core IDs、十跳输出与全部参数/输入梯度、九跳反例及边工作区与原生前向等价。发生差异时先定位；需要解释浮点波动则做旧代码 A/A，不把任意差异归因于非确定性。

## 3. 三 rank Gloo

状态：`BLOCKED`。云端实际启动三个 rank，但 Gloo 在 TCP device 初始化报 `Operation not permitted`，未到测试主体。实际次数、回环接口尝试及原始错误见本轮验证记录；没有把它们改成 skip 或 pass。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$HVI_PYTHON" -m pytest \
  lagrangian_baselines/hvi3d/tests/test_distributed.py -q -ra
```

应通过现有三个参数化 case：累积 A=1/2 与独立逐样本等权 SGD oracle 一致；rank0 锁失败传播、局部异常退出且 cleanup 无 collective。数学 oracle 不单独证明通信次数，`no_sync` 包住 forward/backward 的源码范围保持。

## 4. 真实 v2 工件与终末收尾

状态：`NOT_RUN`，云端没有生产工件。云端已有小型原生模型的旧/新代码与旧 v2 工件对照，不能替代生产验收。

选一个现有评估权重，记录 SHA256、规格与归一化，使用 `load_checkpoint` 和 `build_model` strict 加载，读取前后原文件哈希不变。另有完整训练工件时，在新目录恢复一到两步，保持配置、数据、world size、accumulation 和原 max_updates 不变。

```bash
HVI_CHECKPOINT=/absolute/path/to/existing_v2_weights.pt
HVI_TRAIN_CHECKPOINT=/absolute/path/to/complete_training_run/last.pt
sha256sum "$HVI_CHECKPOINT" "$HVI_TRAIN_CHECKPOINT"
```

`--stop-after` 是绝对更新目标。未完成日程的工件可用 `completed_update + 1/2`；终末工件只做同目标收尾，不延长日程。如果有终末 validation 中断工件，应验证零 optimizer step、model/optimizer/RNG/exposure 不变、验证与结果发布完成。

恢复到新空目录时，保留原 checkpoint 同目录的 validation/best 历史供恢复；目标应得到可加载的 last.pt。已有目标目录从自己的 last.pt 恢复。`failure.rankN.json` 是历史诊断，不能仅凭其存在判断新恢复失败；当前 `result.json` 和 `progress.rankN.json` 表示本次结果。不要求清理旧诊断文件或复制新目录零步运行不存在的 update 日志。

## 5. 一个真实工况的评估与补导出

状态：`NOT_RUN`。使用同一旧权重、同一 precision、配置、数据和 case，比较固定基线与候选；不要重新保存权重后把新的文件摘要冒充原 identity。基线是 `a82ae7b2`，其配置文件已经叫 `gns_eval.yaml`。

```bash
HVI_CASE=trajectory_000407
HVI_OUT="$HVI_ACCEPTANCE/evaluation"

"$HVI_PYTHON" -m lagrangian_baselines.hvi3d evaluate \
  --config lagrangian_baselines/hvi3d/configs/gns_eval.yaml \
  --checkpoint "$HVI_CHECKPOINT" --output-dir "$HVI_OUT" \
  --gpus "$HVI_GPU" --splits test --case "$HVI_CASE" --rollout-steps 36

"$HVI_PYTHON" -m lagrangian_baselines.hvi3d evaluate \
  --config lagrangian_baselines/hvi3d/configs/gns_eval.yaml \
  --checkpoint "$HVI_CHECKPOINT" --output-dir "$HVI_OUT" \
  --gpus "$HVI_GPU" --splits test --case "$HVI_CASE" --rollout-steps 36 \
  --resume --export-trajectories
```

确认 case 属于真实 Test 划分。再执行第二条命令一次，应列入 `skipped_cases`，没有新推理。第一次补导出从 frame 1 重算；完整 H5/XMF 已有 report、只缺 metrics.json 时则直接补提交。指标 JSON 和 H5 report 都缺失时才需要从 frame 1 重算；有效 JSON 已存在时父进程仍依据该报告与廉价导出配对检查跳过。对缺 report 的磁盘反例只在可丢弃测试副本上操作，不能破坏原结果。

如需新建旧代码 checkout，先确认路径未使用：

```bash
git worktree add --detach ../physicsnemo-before-simplicity \
  a82ae7b281ad95816ad1a0997228ca82a5b6a155
```

比较七场逐帧误差、总分、时间/帧、ID/粒子顺序、静态量、H5 dataset dtype/shape/chunks 与属性、XMF 语义。整体 HDF5 文件字节摘要不能替代内容比较。新目录和性能计时允许变化，科学字段不放宽。

## 6. 独立 NLS / VTK 读回

状态：`NOT_RUN`，需要真实导出及独立 reader 环境。保持两个进程和独立字段表，不把 oracle 改为引用生产 schema。

```bash
HVI_NLS_PYTHON=/absolute/path/to/nls_environment/bin/python
HVI_VTK_PYTHON=/absolute/path/to/vtk_environment/bin/python
HVI_NLS_ROOT=/absolute/path/to/NeuralLagrangianSolver
HVI_MAIN_INDEX=/absolute/path/to/main/dataset.h5
HVI_PARTICLES=ACTUAL_PARTICLE_COUNT

CUDA_VISIBLE_DEVICES='' "$HVI_NLS_PYTHON" -m lagrangian_baselines.hvi3d.diagnostics check-h5 \
  "$HVI_OUT/test/$HVI_CASE/$HVI_CASE.h5" "$HVI_MAIN_INDEX" "$HVI_CASE" \
  "$HVI_ACCEPTANCE/h5_readback.json" --expected-particles "$HVI_PARTICLES" \
  --expected-frames 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 \
    19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 \
  --nls-root "$HVI_NLS_ROOT"

CUDA_VISIBLE_DEVICES='' "$HVI_VTK_PYTHON" -m lagrangian_baselines.hvi3d.diagnostics check-xmf \
  "$HVI_OUT/test/$HVI_CASE/$HVI_CASE.xmf" \
  "$HVI_ACCEPTANCE/h5_readback.json" "$HVI_ACCEPTANCE/xmf_readback.json"
```

使用真实粒子数和生成路径，从候选仓库根运行。不需要渲染图片。

## 7. 真实 torchrun 入口短 smoke

状态：`NOT_RUN`。显式 argv 与 shell 路由已有云端命令捕获验证；本地补实际 GPU 进程启动。

```bash
"$HVI_PYTHON" -m lagrangian_baselines.hvi3d.diagnostics benchmark \
  --config lagrangian_baselines/hvi3d/configs/gns_train.yaml \
  --gpus "$HVI_GPU" --case trajectory_000571 --frame 6 \
  --checkpoint "$HVI_CHECKPOINT" --warmup 1 --iterations 2 \
  --output "$HVI_ACCEPTANCE/benchmark.json"

"$HVI_PYTHON" -m lagrangian_baselines.hvi3d train \
  --config lagrangian_baselines/hvi3d/configs/gns_train.yaml \
  --gpus "$HVI_GPU" --stop-after 2 \
  --output-dir "$HVI_ACCEPTANCE/train_smoke"
```

选择真实 Train case/frame。检查传参、GPU 可见性、训练 phase、模型与正式 step 路径。短运行只验入口，不宣称吞吐提升或收敛改进。

## 8. 外部消费者与接口变化

本地未提交分析脚本不在云端可见范围。检索并更新实际消费者：

| 删除或收窄 | 当前用法 |
|---|---|
| summary.benchmark_eligible | 使用 requested_cases、identity 中的 rollout_steps、complete_split/status 等实际范围事实；不自行从 test 标签推定资格 |
| metrics.json.complete | 完整原子提交的 metrics.json 及匹配 identity 表示已提交；旧文件额外 complete=True 自然忽略 |
| validation 独立 progress.json | 运行阶段统一 progress.rankN.json；分数读取 validation.jsonl/best.json |
| PredictionExport 的可选 case_name、chunk_size、通用数组转换、finish(metrics=...) | 使用 reader 的 CPU 元数据、必填 case_name、固定 chunk、finish(report)；实例只发布一次 |
| 图 statistics 参数 | 正式图接口不再产生遥测字典；测试观察保持在测试侧 |
| load_config(kind) 空路径模式 | 传明确 YAML 路径，内容必须是 mapping |

不要为未观察到的消费者增加兼容层。旧正常 v2 权重和完整结果应能自然读取；H5 complete、协议标识和状态布局未删除。

## 回填要求

每项记录实际代码 SHA、命令、解释器/依赖、GPU/卡数、输入/权重摘要、输出/日志和 `PASSED / FAILED / SKIPPED / BLOCKED / NOT_RUN`。失败保留原始异常，阻塞写明确缺口，不能将跳过或初始化失败计为通过。

如有本地修复，提交到同一 PR，并更新本轮验证记录。图拓扑、采样、权重键、身份、恢复科学状态或导出协议出现差异时先停该项并修复；不通过修改容差、协议或原工件消除差异。全部必须 gate 完成后再由维护者决定合并。
