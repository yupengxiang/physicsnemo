# 文件结构重构：本地验收交接

[任务入口](../README.md) · [当前结构](architecture.md) · [云端验证记录](refactor_validation.md)

本文保留首次目录迁移（`a293d58c` → `a82ae7b2`）的交接记录。后续简洁性修复、当前验证状态与待办以[本轮实现记录](simplicity_refactor.md)和[本地交接](simplicity_handoff.md)为准。

## 当前状态与范围

本分支已完成上一轮审阅中的 B1–B6 代码迁移、调用者更新、测试归位和用户文档更新。基准提交为 `a293d58c9d529dfe3cd5743bdbf68de63ca73255`，目标分支为 `refactor/hvi3d-module-boundaries`。实现及交接文件全部位于 `lagrangian_baselines/`；官方目录和根依赖配置未修改。

本地接手的主要工作是补齐 CUDA、真实数据、既有生产工件及独立读回环境的验收。请先读[验证记录](refactor_validation.md)，只补缺口，并在同一分支修复本次重构引入的问题。不要重做整个目录方案，也不要重训 120k 步或重跑全 Test/Valid 集。

## 已完成的归属调整

| 原位置 | 当前所有者 | 保持的约定 |
|---|---|---|
| task 中四项字段布局常量 | `schema.py` | 七场顺序、16 通道不变 |
| config 中 ROOT | `__init__.py:TASK_ROOT` | 标准库任务路径，不引入重依赖 |
| data/source | `data/hdf5.py` | 整个 reader、mmap、校验和指纹 |
| data/sampling | `data/splits.py`、`training/windows.py` | 发布顺序、epoch 排列、seed/draw |
| evaluation/runner 中 select_cases | `data/splits.py:select_evaluation_cases` | 明确路径参数、原返回三元组与筛选顺序 |
| graph/partition | `training/core_sampling.py` | 文件内容不变，随机流字符串保留 |
| training/loop | `training/step.py`、`training/runner.py` | 单次更新与运行生命周期分开 |
| distributed 中 sample_draw | `training/step.py` | 原签名、global draw 公式与计算顺序 |
| runtime/checkpoint | 根级 `checkpoint.py` | HVI3D v2、state_dict、RNG、恢复事务 |
| runtime/artifacts | `runtime/files.py`、`runtime/provenance.py` | JSON/摘要与来源记录分开 |
| distributed 中本地锁实现 | `files.directory_lock` + `distributed.run_lock` | 本地互斥与 rank0 协调分开，退出无 collective |
| evaluation/runner 中 worker | `evaluation/worker.py` | job 格式、失败分类和资源释放顺序 |
| diagnostics/benchmark | `diagnostics/benchmark_training.py` | 公共 `diagnostics benchmark` 命令不变 |
| 旧评估 YAML 名称 | `configs/gns_eval.yaml` | 两份 YAML 内容不变，显式旧路径须更新 |
| 混合 reader/window/export 测试 | `test_data_reading.py`、`test_windows.py`、`test_export.py` | 所有原测试断言保留 |
| test_partition | `test_core_sampling.py` | 所有 core/CPU/CUDA 测试保留 |

原有 57 个测试函数全部保留，新增 6 个针对本次提取的回归：三个 selector 正向测试、真实 worker `--help` 子进程、目录锁主体异常释放、三 rank 锁失败传播与局部异常退出。参数化后的实际测试数量与结果见验证记录。

## 不可改变的合同

- 状态字段、归一化、18 维输入、16 维增量、七场 mean loss 求和、damage 不可逆投影保持。
- 严格半径 `< radius`、完整边多重集及顺序、自环、不截邻居、完整 processor-hop halo、core 等样本权重保持。
- `_ANCHOR_STREAM` 的历史字符串不能因改名调整。保持 seed+epoch 的窗口排列、global draw、累积与 DDP 的 loss 权重和 `no_sync` 范围。
- checkpoint v2、TASK/GRAPH/METRIC/EXECUTION 协议、model state_dict 键、逐 rank RNG、验证 bank、日志截断与 best 提交边界保持。
- 普通 split 保留发布顺序，Extra 保留 sorted 差集；requested 只筛选。background 仍要求显式列表，现有代码不强制列表长度为 118。
- 同一既有 checkpoint 字节、数据路径及文件状态、有效配置下的评估 identity 应相同。新保存 checkpoint 含新的源码 provenance，其文件 SHA 和对应评估 checkpoint_sha256 正常变化。
- H5 和 XMF 各自原子替换，以同身份配对判定完成；没有跨两个文件的原子文件系统事务。完整 writer 校验与 resume 的廉价检查都要保留。
- 官方文件、原始数据、已有 outputs 和权重不能为了通过验收而改写；不得放宽断言、加入静默 fallback 或升级协议绕开差异。

## 本地执行顺序

### 1. 固定代码与现有环境

在 PR 分支上记录实际 HEAD、工作区状态和当前机器环境。使用已经能运行本项目的环境；不改官方依赖或运行 `uv sync`。以下变量请用实际已有路径替换，GPU 要明确选择空闲设备。

除旧版参照运行外，所有命令均从候选仓库根目录执行。进入旧 worktree 比较后，先返回候选根目录，再运行本节 NLS/VTK 的 `-m` 入口。

```bash
git rev-parse HEAD
git status --short
git diff --name-only a293d58c9d529dfe3cd5743bdbf68de63ca73255..HEAD -- . ':!lagrangian_baselines/**'

HVI_PYTHON="$PWD/.venv/bin/python"
HVI_GPU=0
"$HVI_PYTHON" -m lagrangian_baselines.hvi3d.diagnostics check-env \
  --output outputs/hvi3d/gns/structure_acceptance/env.json
```

最后一个命令的参数以 `diagnostics check-env --help` 为准。若本地环境未配置，按原 [setup_env.sh](../scripts/setup_env.sh) 的前提准备，不把云端 CPU 环境当作正式 CUDA 环境。差异范围检查应无输出；存在用户先前改动时单独记录，不擅自清除。

### 2. CPU/Gloo 与 CUDA 回归

云端结果可作为已执行证据；本地更换运行环境后，先执行现有测试以确认安装与通信可用。

```bash
CUDA_VISIBLE_DEVICES='' "$HVI_PYTHON" -m pytest \
  lagrangian_baselines/hvi3d/tests \
  --ignore=lagrangian_baselines/hvi3d/tests/test_distributed.py -q -ra

CUDA_VISIBLE_DEVICES='' "$HVI_PYTHON" -m pytest \
  lagrangian_baselines/hvi3d/tests/test_distributed.py -q -ra

CUDA_VISIBLE_DEVICES="$HVI_GPU" "$HVI_PYTHON" -m pytest \
  lagrangian_baselines/hvi3d/tests/test_graph_model.py \
  lagrangian_baselines/hvi3d/tests/test_core_sampling.py -q -ra
```

CUDA 关重点是 Warp 严格拓扑/边界/顺序、完整十跳 core 输出与全部参数及输入梯度、九跳反例、边工作区与原生前向等价、CPU/CUDA core ID 一致。三 rank Gloo 测试包括累积 A=1/2 与独立 SGD oracle，以及获取锁失败广播与退出不等待 peer。不能用 mock 多卡结果替代真实 Gloo。

`test_real_frozen_statistics_roundtrip_when_available` 依赖已有冻结统计文件。缺少时记录 SKIPPED；不要伪造同名文件消除 skip。

### 3. 消费既有 v2 生产工件

选一个已有评估权重，记录绝对路径、SHA256、模型规格、归一化摘要及读取前后文件摘要。通过当前 `checkpoint.load_checkpoint` 和 `build_model` 严格加载，检查无 missing/unexpected keys。若另有完整训练 checkpoint，在新输出目录按原配置/world size/accumulation 恢复一到两步；weights-only 不能代替完整训练恢复。

训练的 `--stop-after` 是绝对更新目标，应设为 checkpoint 的 `completed_update + 1/2`，且不超过原 `max_updates`。已经完成全日程的 checkpoint 不适用于续训烟测，不得修改 max_updates 绕过身份校验。恢复到新的空输出目录时，`--resume` 直接指向原完整运行目录的 `last.pt`，保留其同目录 `validation.jsonl` 和 `best_checkpoints/` 供验证历史恢复。目标目录非空时，只能从该目录自己的 `last.pt` 恢复。

```bash
HVI_CHECKPOINT=/absolute/path/to/existing_v2_checkpoint.pt
sha256sum "$HVI_CHECKPOINT"
```

本地 agent 可用已有 CPU fixture 经验诊断接口，但只有真实生产工件通过才可将该项改为 PASSED。没有完整训练 checkpoint 时，明确写 `BLOCKED / NOT_AVAILABLE`。

### 4. 一个真实工况的 36 步评估、补导出与跳过

在候选代码使用一个新的输出目录；下例 case 必须实际属于本地 Test 划分。评估 YAML 内数据路径也须真实存在。使用同一 checkpoint、精度、配置与数据做旧/新比较；旧版工作区固定为基准提交，评估配置使用旧文件名，不能加载一份重新保存后摘要不同的权重冒充同身份。

```bash
HVI_CASE=trajectory_000407
HVI_OUT=outputs/hvi3d/gns/structure_acceptance/metrics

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

再运行第二条命令一次：同身份完整结果应列入 `skipped_cases`，不再实际推理。补导出第一次会从 frame 1 重跑该工况，而不是从上次尾帧继续。检查实际子进程运行的是 `evaluation.worker`，GPU 可见性正确，metric-only 未读取或导出不需要的粒子 IDs，缺例不能发布完整总分。

旧版参照可在单独 detached 工作区运行：

```bash
git worktree add --detach ../physicsnemo-before-structure \
  a293d58c9d529dfe3cd5743bdbf68de63ca73255
```

若该目录已存在，核对后复用或选择新目录，不覆盖。旧/新都记录实际执行代码 SHA、输入/权重身份、36 帧七场误差、粒子数/顺序、真实时间、静态量及请求集合。需要解释 GPU 数值差异时，先跑旧版 A/A 量化固有非确定性，沿用已有容差，不因重构临时放宽。

### 5. NLS H5 与独立 VTK 读回

导出路径为 `$HVI_OUT/test/$HVI_CASE/$HVI_CASE.h5` 及同名 `.xmf`。运行前以实际生成路径为准。粒子数从真实源读取，两个解释器均须为已有可用环境；NLS 与 VTK 分进程。

```bash
HVI_NLS_PYTHON=/absolute/path/to/nls_environment/bin/python
HVI_VTK_PYTHON=/absolute/path/to/vtk_environment/bin/python
HVI_NLS_ROOT=/absolute/path/to/NeuralLagrangianSolver
HVI_MAIN_INDEX=/absolute/path/to/main/dataset.h5
HVI_PARTICLES=ACTUAL_PARTICLE_COUNT

CUDA_VISIBLE_DEVICES='' "$HVI_NLS_PYTHON" -m lagrangian_baselines.hvi3d.diagnostics check-h5 \
  "$HVI_OUT/test/$HVI_CASE/$HVI_CASE.h5" "$HVI_MAIN_INDEX" "$HVI_CASE" \
  outputs/hvi3d/gns/structure_acceptance/h5_readback.json \
  --expected-particles "$HVI_PARTICLES" \
  --expected-frames 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 \
    19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 \
  --nls-root "$HVI_NLS_ROOT"

CUDA_VISIBLE_DEVICES='' "$HVI_VTK_PYTHON" -m lagrangian_baselines.hvi3d.diagnostics check-xmf \
  "$HVI_OUT/test/$HVI_CASE/$HVI_CASE.xmf" \
  outputs/hvi3d/gns/structure_acceptance/h5_readback.json \
  outputs/hvi3d/gns/structure_acceptance/xmf_readback.json
```

比较数据集、属性、帧索引、时间、ID 和 XMF 语义；HDF5 容器文件整体字节摘要不用于替代内容比较。独立 NLS/VTK oracle 不应改成引用生产 schema 后自证正确。

### 6. 短运行入口验收与回填

用一个固定真实窗口执行短 benchmark，确认 `benchmark_training → step.train_update` 调用。训练 CLI 的 torchrun 路径做一次短运行，输出使用新目录；`--stop-after` 不改变生产学习率日程。

```bash
"$HVI_PYTHON" -m lagrangian_baselines.hvi3d.diagnostics benchmark \
  --config lagrangian_baselines/hvi3d/configs/gns_train.yaml \
  --gpus "$HVI_GPU" --case trajectory_000571 --frame 6 \
  --checkpoint "$HVI_CHECKPOINT" --warmup 1 --iterations 2 \
  --output outputs/hvi3d/gns/structure_acceptance/benchmark.json

"$HVI_PYTHON" -m lagrangian_baselines.hvi3d train \
  --config lagrangian_baselines/hvi3d/configs/gns_train.yaml \
  --gpus "$HVI_GPU" --stop-after 2 \
  --output-dir outputs/hvi3d/gns/structure_acceptance/train_smoke
```

运行前通过 `benchmark --help` 核对本命令参数。短运行只验入口，不宣称性能改进或收敛结论。

在同一 PR 更新验证记录：每项列出 `PASSED / FAILED / SKIPPED / BLOCKED / NOT_RUN`、实际命令、解释器/卡/输入/工件、结果与日志位置。若发现图/ID/采样/权重键/identity/恢复/导出语义变化，暂停该项并修复，不合并；完成剩余验收后再由维护者决定是否合并。

## 后续已修复的入口问题

首次目录迁移时保留了 benchmark 程序化 `main(argv)` 转入 torchrun 后重新读取 `sys.argv[1:]` 的既有问题。该问题已在后续简洁性重构 F05 中修复，并覆盖显式 argv 与 diagnostics shell 路由；具体证据见[本轮记录](simplicity_refactor.md)。
