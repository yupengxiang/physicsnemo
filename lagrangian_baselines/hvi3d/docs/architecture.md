# HVI3D GNS 代码结构

[返回任务入口](../README.md)

所有场景代码在 `lagrangian_baselines/hvi3d/`，通过 import 使用上游 PhysicsNeMo；上游目录不放本场景逻辑。

| 位置 | 唯一职责 | 主要依赖 |
|---|---|---|
| `cli.py`、`config.py` | 启动参数、物理 GPU 选择、两份明确配置 | runtime、training、evaluation |
| `task.py` | 七物理场编码、增量目标、物理推进、七场等权 loss | PyTorch、冻结归一化 |
| `models/gns.py` | GNS 的原生 MeshGraphNet 构造、推理边工作区 | PhysicsNeMo、PyG |
| `configs/gns_train.yaml`、`gns_inference.yaml` | GNS 训练与评估配方 | config |
| `data/source.py` | HDF5、mmap、当前工况元数据、消费数据校验 | h5py、NumPy |
| `data/sampling.py` | 发布划分、确定性相邻帧抽样 | source |
| `graph/radius.py` | 完整严格半径图、稳定边序、边特征 | 上游 radius_search、PyG Data/EdgeIndex |
| `graph/partition.py` | 均匀锚点、固定网格及过密网格细分 | PyTorch |
| `graph/halo.py` | 完整十跳诱导图与 core 映射 | PyG k_hop_subgraph、Data |
| `training/sample.py` | 准备 LocalBatch、计算无副作用 loss | data、graph、task、models.gns |
| `training/loop.py` | 梯度累积、DDP 更新、LR、日志和提交 | sample、validation、runtime |
| `training/validation.py` | 固定 Valid 样本、验证状态保护、最佳代次 | 同一 sample/loss 路径 |
| `evaluation/rollout.py` | 逐帧完整图预测和物理量评分 | task、models.gns、graph、metrics |
| `evaluation/runner.py` | 每卡独立工况 worker，test 后 valid | rollout、results、runtime |
| `evaluation/metrics.py`、`results.py` | FP64 指标、原子工况提交、精确请求集合汇总 | 不依赖 trainer |
| `evaluation/export.py` | 可选 H5/XMF 成对导出 | 不管理 GPU 或模型 |
| `runtime/` | GPU 选择、DDP、目录锁、v2 checkpoint、来源记录 | 上游 DistributedManager、PyTorch |
| `diagnostics/` | 正式流程测速、绘图、环境及导出读回 | 复用正式模块 |
| `tests/` | 独立小图 oracle、数值和运行事务回归 | 不被正式代码导入 |
| 仓库根目录 `outputs/hvi3d/gns/` | 权重、日志、指标与图表 | CLI 指定输出路径 |

```mermaid
flowchart LR
    C[CLI + Config] --> T[Training loop]
    C --> E[Evaluation runner]
    D[HDF5 source] --> S[LocalBatch preparation]
    G[Radius graph + grid + halo] --> S
    S --> L[forward_loss]
    L --> T
    E --> R[Full graph rollout]
    D --> R
    G --> R
    M[Task + Model] --> L
    M --> R
    R --> Q[Metrics + atomic results]
    R --> X[Optional H5/XMF]
    T --> K[Checkpoint + validation history]
```

训练的一次前向覆盖一个 core 及其完整十跳上下文，只有 core 计入监督。推理每轮保留整幅粒子图；`edge_batch_size` 仅限制独立边 MLP 的临时工作区，每层仍聚合所有边后才更新节点。

数据值在消费边界检查；配置在启动时检查；loss 和推进后的状态检查有限性；结果在提交边界核对身份。内部受控张量不重复做同一份全量校验。GPU 位置供空间分区和构图复用，只有 HDF5 行读取需要的 IDs 返回 CPU。

任务目录保存共享的物理协议、数据读取和指标，模型实现用 `models/<模型>.py` 命名，配置用 `configs/<模型>_<用途>.yaml` 命名，产物用仓库根目录 `outputs/<任务>/<模型>/` 隔离。目前训练和推理流程只实现 GNS；新增模型时再添加其实际需要的接入方式。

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
