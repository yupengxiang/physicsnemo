# HVI3D GNS 代码结构

[返回任务入口](../README.md) · [物理协议](protocol.md) · [开发与验收](development.md)

所有场景代码在 `lagrangian_baselines/hvi3d/`，通过 import 使用上游 PhysicsNeMo。官方 `physicsnemo/`、`examples/`、`test/` 及根依赖配置保持独立。任务仍通过仓库根目录的 `python -m lagrangian_baselines.hvi3d` 启动。

## 模块归属

| 位置 | 负责的能力 | 调用与边界 |
|---|---|---|
| `__init__.py` | 标准库定义的 `TASK_ROOT` | 保持轻量；不导入工作流或模型 |
| `cli.py`、`config.py` | 用户参数、配置解析与校验、GPU 选择及启动 | CLI 延迟导入 runner；配置只描述数据，不拥有任务路径 |
| `schema.py` | 七场顺序、宽度、16 通道状态布局 | 纯常量；reader、物理计算、指标、导出与绘图共享 |
| `task.py` | 冻结归一化、输入编码、增量目标、物理推进及七场 loss | 依赖 schema 与 PyTorch；保留科学协议 |
| `models/gns.py` | 原生 MeshGraphNet 构造和完整图推理的边工作区适配 | 复用 PhysicsNeMo；不承担训练或评估生命周期 |
| `checkpoint.py` | HVI3D v2 权重、完整恢复状态、原子保存与日志恢复 | 任务专用工件，可依赖 model/task/runtime；不导入 runner |
| `configs/gns_train.yaml`、`gns_eval.yaml` | 明确的 GNS 训练、评估配方 | 字段定义在 config；相对路径基于 YAML 所在目录 |
| `data/hdf5.py` | HDF5/mmap 读取、消费校验、真实时间、粒子顺序与数据指纹 | 保持 reader 及资源生命周期整体；不选择训练窗口 |
| `data/splits.py` | 发布划分与评估集合选择 | 普通划分保留发布顺序；Extra 为排序差集；requested 只过滤 |
| `graph/radius.py`、`graph/halo.py` | 完整严格半径图、稳定边序、边特征与完整入边 halo | 图操作接受粒子位置或已有图；不定义监督采样策略 |
| `training/windows.py`、`core_sampling.py` | 确定性相邻帧窗口、均匀 anchor 与监督 core | 训练策略；grid core 只消费位置，halo 另由 graph 提供 |
| `training/sample.py` | LocalBatch 准备与无副作用 forward loss | 组合 reader、core、radius、halo、task 和 model |
| `training/step.py` | 全局 draw、LR、optimizer、累积/DDP 单次更新 | 复用 sample；训练与 benchmark 共用同一更新实现 |
| `training/runner.py`、`validation.py` | 整场训练生命周期；固定验证 bank、状态保护、最佳代次发布 | runner 独占运行 phase 和恢复收尾；validation 复用 sample，只负责评分和 best 发布 |
| `evaluation/runner.py` | 请求身份、resume、case 分片、子进程清理及汇总 | 只启动固定 worker 模块；不直接运行 GPU 工况 |
| `evaluation/worker.py` | 单 GPU 子进程入口、模型构建、逐例执行与失败分类 | 继承父进程指定的 GPU 可见性；调用 rollout |
| `evaluation/rollout.py` | 每步完整图自回归推进 | 使用 data、task、model、graph、metrics；可选 export |
| `evaluation/metrics.py`、`results.py` | FP64 指标；逐例提交、精确请求集合汇总 | 指标不依赖 trainer；缺例不发布完整集合总分 |
| `evaluation/export.py` | 可选 H5/XMF、帧顺序、完成判定与发布 | 消费 reader/task 已验证的 CPU 数据；两文件各自原子替换，完整恢复要求同身份配对及指标报告 |
| `runtime/files.py` | JSON、摘要、纯本地目录锁 | 标准库工具；评估直接使用本地锁 |
| `runtime/distributed.py`、`device.py` | DDP 通信/RNG/协同锁；GPU 选择与内存预算 | 训练锁通过 rank0 获取并传播错误；退出不增加 collective |
| `runtime/provenance.py` | 源码与依赖来源 | 从 TASK_ROOT 递归记录正式 Python 模块，排除 tests |
| `diagnostics/` | benchmark、绘图、环境检查、独立 H5/XMF 读回 | benchmark_training 直接调用 step；NLS/VTK oracle 保持独立 |
| `tests/` | 独立小图 oracle、数值、恢复和提交边界回归 | 不被正式代码导入 |
| 仓库根 `outputs/hvi3d/gns/` | 权重、日志、指标与图表 | 由命令行显式选择；不放在任务源码目录 |

## 两条工作流

训练由 runner 管理运行与提交；单次优化由 step 完成。固定验证复用样本和 loss 路径，benchmark 也直接复用正式更新。

```mermaid
flowchart TD
    C["CLI + Config"] --> R["training.runner"]
    R --> S["training.step"]
    R --> V["training.validation"]
    R --> K["checkpoint + runtime"]
    B["diagnostics benchmark"] --> S
    S --> P["training.sample"]
    V --> P
    P --> D["data + windows + core_sampling"]
    P --> G["graph radius + halo"]
    P --> M["task + models.gns"]
```

评估由父进程决定请求集合、resume 和每卡分工，子进程在指定设备可见性下创建模型。每个工况内继续逐帧使用完整图。

```mermaid
flowchart TD
    C["CLI + Config"] --> R["evaluation.runner"]
    R --> I["data.splits + checkpoint + files"]
    R --> W["evaluation.worker subprocess"]
    W --> P["evaluation.rollout"]
    P --> D["data + graph + task + model"]
    P --> M["metrics + results"]
    P --> X["optional H5/XMF export"]
    R --> Q["results summaries"]
```

训练的一次前向覆盖一个 core 及其完整十跳上下文，只有 core 计入监督。推理每轮保留整幅粒子图；`edge_batch_size` 仅限制独立边 MLP 的临时工作区，每层仍聚合所有边后才更新节点。

## 依赖约定

共享 schema 不依赖张量、存储或工作流；data 不反向导入 training/evaluation；graph 不管理监督 core；训练与评估通过 task/model/data/graph 等明确模块共享能力，不互相导入 runner。普通文件工具不依赖 torch/DDP；任务 checkpoint 仍可依赖模型规格、物理协议和运行支持。

数据值在消费边界检查，配置在启动时检查，loss 与推进后的状态检查有限性，结果在提交边界核对身份。内部受控张量不重复同一份全量校验。GPU 位置供 core 选择和构图复用，只有 HDF5 行读取需要的 IDs 返回 CPU。

core/window 消费已验证配置和 reader 产生的非空样本域；core 仍检查新生成坐标的有限性与数值范围。validation 每次消费当前运行构建的固定 bank，持久化 history/best 的身份验证保留。writer 消费 float64 时间、int64 粒子 ID、CPU 引用张量及 FP32 物理状态，固定既有 chunk 布局；不再重复扫描原始物理值。

评估的两个完成检查保留不同职责：父进程廉价检查报告与导出配对，worker 完整匹配时间、粒子、静态量和 H5 中的指标报告。缺文件视为待计算；权限、文件系统不支持或一般 I/O 故障直接报告。目录锁也只把真实锁竞争转换为占用信息。

目录锁有两种调用环境：评估父进程直接用 `files.directory_lock`；多卡训练使用 `distributed.run_lock`，只有 rank0 实际持锁，获取失败向其他 rank 传播。退出路径只释放本地资源，不等待可能已失败的 peer。

任务目录保存共享的物理协议、读取与指标。模型用 `models/<模型>.py` 命名，配置用 `configs/<模型>_<用途>.yaml` 命名，产物按 `outputs/<任务>/<模型>/` 隔离。目前只实现 GNS；新增模型时再添加实际需要的接入方式。本轮实现与验证见[简洁性重构](simplicity_refactor.md)，剩余工作见[本地交接](simplicity_handoff.md)。

## 上游复用边界

新增能力先检查当前 PhysicsNeMo 的模型、算子、datapipe 和示例。现有接口满足任务协议时直接调用；自有代码只负责场景协议、组合调用及已核实缺失的适配。

| 能力 | 当前复用与保留原因 |
|---|---|
| 模型与训练重算 | 直接构造 [MeshGraphNet](../../../physicsnemo/models/meshgraphnet/meshgraphnet.py)，使用原生 encoder、processor、decoder、节点预投影和 activation checkpoint；没有自建 GNN 层。 |
| 完整图推理 | 上游 MeshGraphNet 没有限制边工作区的接口。适配器分批调用原生 encoder/MLP/节点层，每层缓存一次节点投影，仍聚合完整图。直接逐批调用整个 MeshEdgeBlock 会重复全场投影；Test407 首帧约 146.8 万节点的热态前向对照为 1.82 s → 2.28 s，故保留缓存适配。该测量不是完整 rollout 精度结论。 |
| 邻域搜索 | 直接调用 [radius_search](../../../physicsnemo/nn/functional/neighbors/radius_search/radius_search.py) 的 Warp 后端，不自建哈希网格。自有 FP64 筛选维持严格 `distance < radius` 和已有数值边界协议；上游搜索接受边界距离且采用 FP32 候选计算。 |
| 图容器与索引 | 直接使用 PyG `Data` 和 `EdgeIndex.sort_by("col", stable=True)`，保留边序、重边、自环和孤立节点。与上游 MGN 接口一致，不再维护自有 Graph、CSR 缓存或转换层。 |
| core 与十跳 halo | halo 直接调用 PyG `k_hop_subgraph`，与官方 [X-MeshGraphNet 示例](../../../examples/reservoir_simulation/xmgn/src/preprocessor.py) 一致，保留完整入边诱导图。局部 anchor/core 抽样仍由任务定义；上游 DistributedGraph 的跨卡分区属于不同训练方式。 |
| 多卡初始化 | 使用 [DistributedManager.initialize_env/cleanup](../../../physicsnemo/distributed/manager.py)；模型封装、梯度同步和 no_sync 使用 PyTorch DDP，与上游训练示例一致。 |
| HVI 读取 | 上游 [HDF5Reader](../../../physicsnemo/datapipes/readers/hdf5.py) 按首维读样本或按文件读取完整字段，未提供外链工况、时间帧及任意 halo 行的联合读取；保留 canonical HVI reader 和 mmap 选行。官方 LagrangianDataset 的 TFRecord、多帧速度和加速度目标也不等同于本任务七场增量。 |
| 更新与恢复 | 直接使用 PyTorch AdamW、autocast、梯度裁剪。上游 StaticCaptureTraining 每次调用执行一次 optimizer step，不直接覆盖我们的可配置累积、固定验证和提交步数。上游 [checkpoint](../../../physicsnemo/utils/checkpoint.py) 分别保存模型与训练状态，各文件原子写入；自有单文件工件保证模型、optimizer、逐 rank RNG、验证 bank、曝光和提交步数一起提交。 |
| 指标与导出 | 保留跨 baseline 的七场协议、逐例宏平均及 NLS H5/XMF 格式。上游 [relative_l2](../../../physicsnemo/metrics/general/relative_error.py) 使用平方范数分母截断，与本协议的 `norm(target) + 1e-8` 不同；Mesh/PyVista/Zarr I/O 也不提供该粒子时序格式。 |
