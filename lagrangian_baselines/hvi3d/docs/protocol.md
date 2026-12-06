# HVI3D 模型与实验协议

[运行入口](../README.md) · [结构](architecture.md)

实现使用原生 PhysicsNeMo MeshGraphNet 的残差边／节点更新，在动态粒子图上学习物理场增量。它是本场景的 GNS 风格基线，当前没有原始 GNS 的多帧历史输入或噪声增强。

## 物理状态与监督

| 字段 | 通道 | 约定 |
|---|---:|---|
| position | 3 | 物理米 |
| velocity | 3 | 物理速度 |
| density | 1 | 输入按粒子初始密度缩放 |
| energy | 1 | asinh 变换 |
| stressd | 6 | xx、xy、xz、yy、yz、zz |
| eps_equiv | 1 | 等效塑性应变 |
| damage | 1 | [0, 1]，推进时不可逆 |

[schema.py](../schema.py) 定义七场顺序与 16 通道布局；[task.py](../task.py) 将状态、原始二值 object ID 和 `mass_initial / 2.224e-8` 编码为 18 维节点输入。输出是七物理场共 16 通道的编码增量；逆变换后加到当前物理状态，不直接预测绝对下一帧。

沿用冻结的 Transolver-3 七场变换：连续字段的输入／增量各自使用相应统计，density 增量按初始密度缩放，energy 逆变换的 asinh 坐标截断到 [-25, 25]。damage 使用原始增量，推进时限于 `[0, 1-current_damage]`；其余物理量不增加投影规则。归一化内容嵌入 checkpoint，推理不重新统计。

loss 是七个字段 MSE 之和，各字段内部先平均粒子和通道，使用 FP32。原始输出在投影前接受监督。不能改成所有 16 通道一次平均，否则会改变各字段权重。

## 一个训练样本

一个样本是一个局部 core 加上原始完整图中的十跳入边依赖，只监督 core。先选择 case/frame，再在当前帧全粒子中均匀抽 anchor，选择其所在的固定原点网格。默认格子边长 6 mm、core 目标上限 16,384；过密格子沿同一 anchor 逐级八分，重合坐标按行 ID 细分。不做全场空间排序，也不按 halo 边数继续缩 core。

若一个确定性分区 C 含 n_C 个粒子，总数为 N，则均匀 anchor 使 `P(C)=n_C/N`。使用 core mean 后：

\[
\mathbb E_C\left[\frac1{n_C}\sum_{i\in C}\ell_i\right]
=\sum_C\frac{n_C}{N}\frac1{n_C}\sum_{i\in C}\ell_i
=\frac1N\sum_i\ell_i.
\]

因此每个样本等权，不能再次按 core 大小加权。W 张卡、每卡累积 A 个样本时，各样本 loss 除以 A，DDP 再平均 W 个 rank；仅最后一次累积同步梯度，然后一次裁剪与 AdamW 更新。零基更新 u、累积位置 a 的全局 draw 为 `u*W*A + a*W + rank`，不重复、不额外保存可漂移的游标。

帧对按发布 Train 列表构造，每个 epoch 使用 `seed + epoch` 排列。实际 core 数随帧和分区变化，日志记录的 `supervised_particles` 才是监督曝光；累计曝光不是去重粒子数。局部计算与同一 core 在全图中的输出／梯度等价，采样目标具有上述期望；这不代表每次优化更新等同于全帧训练。

完整上下文等价要求局部消息运算、LayerNorm 和冻结统计。引入全节点 BatchNorm、全局池化或其他非局部操作时必须重新验收。

## 图与模型

半径 0.4 mm，边严格满足 `distance < radius`，包含自环，不截邻居数。GPU 使用上游 Warp HashGrid 搜索保守扩大半径的候选，再用 FP64 严格筛选；少数浮点边界歧义使用原 CPU 谓词决定。边输入为 `[(x_dst-x_src)/radius, exp(-distance²/radius²)]`。

候选搜索要求 FP32 坐标、`2^-30 <= radius <= 2^30`、`max_abs_coordinate/radius <= 2^20`。越界显式失败。图容器使用 PyG `Data`，边由 `EdgeIndex.sort_by("col", stable=True)` 按 destination 稳定排序；halo 使用 `k_hop_subgraph` 提取完整十跳入边依赖，保留方向、重数、自环和完整诱导边。它与选择监督 core 的网格分区是两项独立操作。

[models/gns.py](../models/gns.py) 明确 processor 宽度 128、encoder/decoder 宽度 256、十轮消息传递，共 1,794,320 参数。使用原生节点预投影的边 MLP、ReLU、sum 聚合和 LayerNorm。训练的 5 段 activation checkpoint 是重算策略，仍执行十轮消息传递。

推理每一步均使用全分辨率完整图；边批次只限制独立边 MLP 的临时空间，每层聚合全部边后更新节点。没有 core 分块推理。新状态由整个当前帧产生，从新预测位置重建下一步的图；真值仅用于评分。

## 数据与验证

[data/hdf5.py](../data/hdf5.py) 保留 canonical H5 粒子行顺序和真实时间。训练先读取所有当前坐标；其余输入和静态引用只取完整 halo 行，下一帧目标只取 core 行。连续、原生 dtype 的 sec2 数组采用私有 mmap，其他存储布局使用 HDF5。两条读取路径均返回拥有自身存储的 CPU 张量，且只验证实际消费的数值；不修改数据集。

固定 Valid bank 只使用 Valid 工况，监督协议与训练相同；验证保护模式、梯度及随机数状态。`best.pt` 按固定局部单步 loss 选择，不能称为所有 rollout 任务的最优权重。`last.pt` 是训练恢复的提交边界；中断验证在下一次更新前补做。目标等于已提交 update 时，恢复只补齐验证与结果发布，不增加优化步，也不改变学习率日程或身份约定。

## 完整场指标

正式范围为 Test90、Valid90、Extra115 和显式冻结列表的 Train-background118。Extra 是扩展索引减 main 索引。默认 frame 0 自回归预测 frames 1..36，评分排除 frame 0，始终覆盖全部粒子。

[metrics.py](../evaluation/metrics.py) 在减法前转 FP64，累积全部粒子。六个字段用逐帧 relative L2，damage 用 MAE；七字段容差为 `[.045, .1, .045, .3, .3, .15, .035]`。先对每例帧误差汇总，再算该例七字段归一化 RMS，最后各工况等权平均。请求集合有缺失时，完整集合总分为 null。

指标默认始终保存；H5/XMF 显式可选，保留原始粒子 ID、七物理场、静态引用、真实时间和帧索引。恢复只复用同身份的完整工况。OOM 不改变科学协议或触发隐式降精度，未知异常使任务失败。

## 计时解释

一次更新包含读取、分区、完整图、halo、编码、前后向、梯度同步及优化器。训练日志记录每样本墙钟及最慢 rank 的计算区间，后者截至 optimizer 完成、未含报告收集。`benchmark` 的完整调用计时另外包含报告通信；`benchmark --profile` 额外同步记录阶段时间，会增加测量开销。显存 allocated/reserved 是 PyTorch 分配器峰值，不等于整卡 NVML 占用。

读取耗时包含页缓存、数组复制、转换和校验，不能直接当成磁盘等待或 RAID 吞吐。固定窗口 A/B 必须使用同一 case/frame/draw、模型与优化器初态、core/halo 和卡数。短窗口只说明执行成本，不说明训练收敛或完整分布吞吐。
