# 文件结构重构：云端验证记录

[当前结构](architecture.md) · [本地接手步骤](refactor_handoff.md) · [开发说明](development.md)

验证日期：2026-12-05（America/Los_Angeles）。基准为 `a293d58c9d529dfe3cd5743bdbf68de63ca73255`，候选为 `refactor/hvi3d-module-boundaries` 的本次实现。代码在独立工作区验证；原版保留用于直接对照。最终 PR 提交记录标识交付 revision。

## 结论与状态

**结构迁移及云端可执行的 CPU 回归已完成。多进程 Gloo 在云端环境初始化失败；CUDA、真实数据与生产工件验收尚待本地完成，因此 PR 保持 draft。**

| 验收项 | 原版 | 候选 | 判断 |
|---|---:|---:|---|
| 非 distributed CPU 测试 | 88 passed / 12 skipped | 93 passed / 12 skipped | PASSED；新增 5 项 CPU 回归通过，全部原参数化 case 和 skip 集合保留 |
| 三 rank Gloo，默认网络选择 | 2 failed | 3 failed | BLOCKED（环境）；均在 Gloo TCP device 初始化报 Operation not permitted |
| 三 rank Gloo，显式回环接口 | 2 failed | 3 failed | BLOCKED（环境）；同一权限错误，无测试主体通过证据 |
| 旧/新独立进程六步 CPU 训练 | 同一输入与配置 | 精确比较通过 | PASSED：模型、optimizer、RNG、身份、曝光、验证 bank、科学日志 |
| 旧版第 3 步 v2 工件由新版恢复到第 6 步 | 旧版完整运行目录副本 | 与旧版连续六步精确一致 | PASSED；只证明合成 fixture 工件兼容 |
| 新 worker 真实子进程 --help | 无此模块路径 | 标准库 Python -S 成功 | PASSED；没有把它当作真实 GPU rollout |
| 主 CLI、train/evaluate 与五个诊断 help | 原入口 | 全部成功 | PASSED |
| Ruff check / format、53 个 Python 编译、shell 语法 | 基准未修改 | 全部通过 | PASSED |
| 源码来源覆盖、内部 import、官方目录边界 | 固定基准 | 41 个正式任务模块覆盖、无环、官方差异为零 | PASSED |
| CUDA 图/梯度/core | 11 个参数化 case 跳过 | 相同 11 个跳过 | SKIPPED；本机无 CUDA driver/device |
| 真实冻结 normalization | 1 个 case 跳过 | 同一个跳过 | SKIPPED；该本地文件不在云端 |
| 既有生产 v2 权重/完整训练工件 | 未提供 | 未执行 | BLOCKED；不能用 fixture 测试代替 |
| 真实 case 36 步、补导出、resume 跳过、短 GPU 训练/benchmark | 数据与 GPU 不可用 | 未执行 | BLOCKED |
| 独立 NLS H5 / VTK 读回 | 外部环境和真实导出不可用 | 未执行 | BLOCKED |

Gloo 的 `failed` 是 pytest 实际结果，未改成 skip 或 pass。验收状态标为 BLOCKED 是因为新旧版本均在同一环境初始化阶段失败，算法和锁测试主体尚未获得运行证据。没有修改测试来规避限制，也没有更改官方 DistributedManager。

## 验证环境

临时 CPU 环境没有改动仓库依赖文件。Python 为 `3.12.16`；系统 `Linux-6.18.64-x86_64-with-glibc2.41`；`torch.cuda.is_available() == False`，`torch.version.cuda is None`。

| 包 | 实际版本 |
|---|---|
| torch | 2.13.0+cpu |
| torchvision | 0.28.0+cpu |
| torch-geometric | 2.8.0.post1 |
| torch-scatter | 2.1.2 |
| numpy | 2.5.5 |
| h5py | 3.16.0 |
| warp-lang | 1.20.0 |
| tensordict | 0.15.6 |
| pytest | 9.1.1 |
| ruff | 0.17.6 |
| psutil | 7.2.2 |
| PyYAML | 6.0.4 |
| timm | 1.0.31 |
| s3fs | 2026.9.0 |

`torch-scatter==2.1.2` 使用该 CPU PyTorch 和 gcc/g++ 从原始包构建，未修改其实现。首次环境准备遇到缺少 tensordict 及默认 clang++ 不存在，补齐依赖并选用现有 g++ 后解决；正式基准与候选测试使用同一完成后的环境。没有把早期收集失败算作通过。

## 实际测试命令

两份 checkout 分别执行相同命令，使用同一个解释器；日志与 JUnit XML 记录了参数化 case 及跳过原因。下面 `HVI_TEST_PYTHON` 是这次实际解释器路径。

```bash
HVI_TEST_PYTHON=/workspace/scratch/59e6bf81feca/refactor_work/venv/bin/python

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$HVI_TEST_PYTHON" -m pytest \
  lagrangian_baselines/hvi3d/tests \
  --ignore=lagrangian_baselines/hvi3d/tests/test_distributed.py -q -ra

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$HVI_TEST_PYTHON" -m pytest \
  lagrangian_baselines/hvi3d/tests/test_distributed.py -q -ra

CUDA_VISIBLE_DEVICES='' GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 \
  "$HVI_TEST_PYTHON" -m pytest \
  lagrangian_baselines/hvi3d/tests/test_distributed.py -q -ra --tb=short
```

原版目录 `/workspace/scratch/59e6bf81feca/physicsnemo-review`；候选目录 `/workspace/scratch/59e6bf81feca/physicsnemo-refactor`。两个版本源码路径不同，测试数据分别由现有 fixture 在临时目录生成。完整日志与 XML 随本次交付的验证日志 ZIP 提供，摘要如下。

### CPU 原始测试输出

<details>
<summary>基准：88 passed / 12 skipped</summary>

```text
......................................s.s.sssssss.s..................... [ 72%]
............s....s..........                                             [100%]
=============================== warnings summary ===============================
../refactor_work/venv/lib/python3.12/site-packages/torch/jit/_script.py:1488
../refactor_work/venv/lib/python3.12/site-packages/torch/jit/_script.py:1488
  /workspace/scratch/59e6bf81feca/refactor_work/venv/lib/python3.12/site-packages/torch/jit/_script.py:1488: DeprecationWarning: `torch.jit.script` is deprecated. Please switch to `torch.compile` or `torch.export`.
    warnings.warn(

lagrangian_baselines/hvi3d/tests/test_evaluation.py: 14 warnings
  /workspace/scratch/59e6bf81feca/refactor_work/venv/lib/python3.12/site-packages/torch/jit/_script.py:365: DeprecationWarning: `torch.jit.script_method` is deprecated. Please switch to `torch.compile` or `torch.export`.
    warnings.warn(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
SKIPPED [3] lagrangian_baselines/hvi3d/tests/test_graph_model.py:27: requires visible CUDA
SKIPPED [3] lagrangian_baselines/hvi3d/tests/test_graph_model.py:51: requires visible CUDA
SKIPPED [1] lagrangian_baselines/hvi3d/tests/test_graph_model.py:93: requires visible CUDA
SKIPPED [2] lagrangian_baselines/hvi3d/tests/test_graph_model.py:102: requires visible CUDA
SKIPPED [1] lagrangian_baselines/hvi3d/tests/test_graph_model.py:123: requires visible CUDA
SKIPPED [1] lagrangian_baselines/hvi3d/tests/test_partition.py:152: CUDA unavailable
SKIPPED [1] lagrangian_baselines/hvi3d/tests/test_task_metrics.py:97: Optional host's frozen TF3 normalization artifact is unavailable
88 passed, 12 skipped, 16 warnings in 28.52s
```

</details>

<details>
<summary>候选：93 passed / 12 skipped</summary>

```text
.............................s.........................................s [ 68%]
.s.sssssss.s........s............                                        [100%]
=============================== warnings summary ===============================
../refactor_work/venv/lib/python3.12/site-packages/torch/jit/_script.py:1488
../refactor_work/venv/lib/python3.12/site-packages/torch/jit/_script.py:1488
  /workspace/scratch/59e6bf81feca/refactor_work/venv/lib/python3.12/site-packages/torch/jit/_script.py:1488: DeprecationWarning: `torch.jit.script` is deprecated. Please switch to `torch.compile` or `torch.export`.
    warnings.warn(

lagrangian_baselines/hvi3d/tests/test_evaluation.py: 14 warnings
  /workspace/scratch/59e6bf81feca/refactor_work/venv/lib/python3.12/site-packages/torch/jit/_script.py:365: DeprecationWarning: `torch.jit.script_method` is deprecated. Please switch to `torch.compile` or `torch.export`.
    warnings.warn(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
SKIPPED [1] lagrangian_baselines/hvi3d/tests/test_core_sampling.py:152: CUDA unavailable
SKIPPED [3] lagrangian_baselines/hvi3d/tests/test_graph_model.py:27: requires visible CUDA
SKIPPED [3] lagrangian_baselines/hvi3d/tests/test_graph_model.py:51: requires visible CUDA
SKIPPED [1] lagrangian_baselines/hvi3d/tests/test_graph_model.py:93: requires visible CUDA
SKIPPED [2] lagrangian_baselines/hvi3d/tests/test_graph_model.py:102: requires visible CUDA
SKIPPED [1] lagrangian_baselines/hvi3d/tests/test_graph_model.py:123: requires visible CUDA
SKIPPED [1] lagrangian_baselines/hvi3d/tests/test_task_metrics.py:97: Optional host's frozen TF3 normalization artifact is unavailable
93 passed, 12 skipped, 16 warnings in 28.33s
```

</details>

### Gloo 原始失败位置

所有失败都发生在 `distributed.initialize("cpu") → DistributedManager.initialize_env → dist.init_process_group → ProcessGroupGloo`，早于优化更新或锁测试主体。默认接口与回环接口重试分别报告：

```text
RuntimeError: [enforce fail at /__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/device.cc:186] rv != -1. -1 vs -1. Operation not permitted
RuntimeError: [enforce fail at /__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/device.cc:33] rv != -1. -1 vs -1. Operation not permitted
```

候选失败的三个 case 为：

- `test_ddp_equal_sample_weight_and_no_sync[1]`
- `test_ddp_equal_sample_weight_and_no_sync[2]`
- `test_ddp_directory_lock_broadcast_and_rank_local_cleanup`

本地 agent 应原样运行这三项。新增锁回归设置了有限外层超时，且测试 cleanup 明确禁止 collective；这些静态证据不替代真实三 rank 通过结果。

## 旧/新代码与旧工件直接对照

除了分别运行原有测试，还用现有 `tests.test_training.cpu_config` 和 `tests.helpers.dense_graph` 建立一个固定合成输入。两份 checkout 在独立 Python 进程运行，使用同一数据文件路径和配置，原生小规格 MeshGraphNet，单线程 FP32 CPU，六次正式优化更新。CPU 拓扑使用现有独立 dense oracle，未声称验到了 Warp GPU 构图。

1. 原版完整训练 6 步，并另建一个原版第 3 步停止的完整运行目录。
2. 候选完整训练 6 步；另复制原版第 3 步完整目录，由候选读取旧 v2 `last.pt` 恢复到第 6 步。
3. 以原版连续训练为参照，用 `rtol=0, atol=0` 逐张量比较两个候选结果的模型与 optimizer 状态；逐项精确比较所有 rank RNG、identity、validation bank、exposure、loss/LR/field losses/grad norm、case/frame/draw/core 与图规模等样本元数据，以及 best 的 update/loss。
4. 核对原版两份 checkpoint 的读取前后 SHA256 未改变。

时间、RSS、输出路径和源码 provenance 属于预期可变记录，不要求相同。第一次比较驱动漏排除了 `rss_bytes`，按既定合同修正驱动后对同一批已生成结果重做比较；没有修改生产代码、训练结果或既有测试断言。模型、optimizer 与 RNG 等科学状态的精确断言未放宽。

实际比较输出：

```json
{
  "status": "PASSED",
  "updates": 6,
  "exact_comparisons": [
    "model",
    "optimizer",
    "rank_rng",
    "identity",
    "validation_bank",
    "exposure",
    "scientific_logs"
  ],
  "baseline_artifacts_unmodified": true,
  "candidate_resumed_baseline_v2": true
}
```

该驱动、三个阶段命令说明、原始日志及环境记录保存在配套验证日志 ZIP。它证明此次移动可消费旧代码生成的 v2 合成工件；真实生产权重、GPU 和完整真实工况仍须按本地交接验收。

## 静态边界与可复核指纹

- 所有修改和新增都在 `lagrangian_baselines/`；相对基准的官方目录 diff 为空。原版工作树未修改。
- 53 个 Python 文件编译通过；Ruff 检查与格式检查通过（其 54 个检查对象包含任务 `.ruff.toml`）。
- 原有 57 个测试函数全部保留，当前为 63 个；JUnit 也确认所有旧参数化 CPU case 和完全相同的 skip 集合仍在。
- 全部 110 个旧生产顶层函数/类都有迁移落点；101 个忽略 import 后 AST 一致，其余差异只涉及批准的入口、selector、draw、锁、provenance 和局部整数校验归属。
- 字段/协议/随机流等 17 项定义不变；模型、半径图、halo、GPU device 模块、独立 NLS/VTK 检查器、依赖与安装脚本逐字不变；两份 YAML 只有评估文件名变化，解析值相同。
- 标准库 `python -S` 可以导入 schema、TASK_ROOT、文件工具并实际调用 provenance，不加载 torch、NumPy、h5py 或 physicsnemo。provenance 正确覆盖 41 个正式任务 Python 文件。
- 内部模块引用无悬空、无生产依赖环；生产代码不引用 tests。旧 import 与动态 worker 路径已更新。
- 主 CLI、train、evaluate、五个 diagnostics help 和新的真实 worker 子进程均通过。正式训练/评估 help 不提前导入 torch、PyG、matplotlib 或 VTK。

已验证的非文档实现文件清单有 58 项（Python、YAML、TOML、requirements、shell）。对其 `{仓库相对路径: 文件SHA256}` 字典按 `sort_keys=True, separators=(",", ":")` JSON 编码后的 SHA256 为：

```text
83b8bb455913fa340f00db0a9211daa8694fb355a769e9ff9faca129d381e2e6
```

完整清单在验证日志 ZIP 的 `validated_source_manifest.json`。提交前再次核对该指纹，避免测试后代码继续改变却沿用旧结果。

## 剩余工作与发布状态

本地可执行步骤、输入要求、完整命令、恢复限制和停止条件在 [refactor_handoff.md](refactor_handoff.md)。首先补齐三 rank Gloo 和 CUDA 专项，然后核验既有 v2 生产工件、一个真实 case 的 36 步评估/补导出/resume，以及 NLS/VTK 独立读回。代码已交付可审阅分支；这些运行证据完成前保留 draft，不宣称全部运行验收通过。
