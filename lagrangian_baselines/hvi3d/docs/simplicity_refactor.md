# 简洁性重构：实现与云端验证

[任务入口](../README.md) · [模块职责](architecture.md) · [本地 agent 交接](simplicity_handoff.md)

日期：2026-12-05（America/Los_Angeles）。本轮继续更新 [PR #1](https://github.com/yupengxiang/physicsnemo/pull/1)，范围仅限 `lagrangian_baselines/`。

| 版本 | 提交 |
|---|---|
| 首次结构重构前 main | `a293d58c9d529dfe3cd5743bdbf68de63ca73255` |
| 本轮审阅与实施基线 | `a82ae7b281ad95816ad1a0997228ca82a5b6a155` |
| 本轮实际验证的实现 | `6e1555a19241e144aa9867382f6ffdd33003a288` |
| 交付分支 | `refactor/hvi3d-module-boundaries`；后续文档提交不改变已验证的实现清单 |

## 结果与范围

**F01–F07 与 S01–S06 已实现，完整非 distributed CPU 套件为 103 passed / 12 skipped。** 原生小模型六步训练、旧 v2 第三步工件恢复、采样和 H5/XMF 内容的旧/新对照通过。三 rank Gloo 实际运行在通信初始化受环境权限阻塞；CUDA、真实工件与独立 NLS/VTK 验收尚未完成，PR 保持 draft。

F08 的 VDS/external-raw 指纹问题等待本地真实布局盘点后再实施最小修复。S07 低收益候选没有实施。没有新增生产目录、通用 validator、manager 或兼容框架；13 个生产 Python 文件合计增加 115 行、删除 280 行，净减少 165 行。行数只描述 diff，不作为质量或性能结论。

官方 `physicsnemo/`、`examples/`、`test/`、根依赖和锁文件均未修改。两份 YAML、任务数值变换、模型、训练单步、halo、DDP、原 reader、独立 H5/XMF oracle 与安装依赖文件逐字不变。修改后的源码没有依赖外部 agent 的临时脚本。

## 已完成的修改

| 编号 | 当前行为 | 责任与边界 |
|---|---|---|
| F01 | 合法等目标 resume 执行零次新 step，继续 validation/history/best/result 收尾；新目标目录缺 last.pt 时按原 all-rank 协议补齐 | 不改变 max_updates、identity、checkpoint 格式；已有目标 checkpoint 不重写 |
| F02 | JSONL 恢复保留完整前缀时补齐每行 newline，后续追加不再拼接两个对象 | 原文归档、未来/损坏记录截断、原子 replace 保留 |
| F03 | 文件锁仅转换 BlockingIOError；导出完成检查只把缺文件及已知不完整结构视为 pending | 权限、文件系统不支持和一般 I/O 错误向上传播；完整 H5 无法打开不会被静默覆盖 |
| F04 | writer.finish(report) 要求报告；metrics.json 缺失时，worker 从 H5 恢复报告，H5 报告也缺失则重算 | H5/XMF 配对完整且 H5 有报告时零推理补提交；有效 JSON 已存在时父进程仍用该报告与廉价导出检查判断跳过 |
| F05 | benchmark main 只确定一次 argv；固定 benchmark token 转发，worker 直接运行 | 正常 shell 和显式 main([...]) 均保留参数；父进程不导入原生模型依赖 |
| F06 | 删除无依据的 benchmark_eligible | 保留 requested_cases、identity/rollout_steps、complete_split/status 等事实 |
| F07 | selector 接受真正的非空唯一字符串 list，拒绝 JSON object | 一次构建 requested set，普通 split 发布顺序和 Extra 差集顺序保持 |
| S01 | load_config 必须提供路径，YAML 必须是 mapping | 删除无成功模式的 None 分支和 falsey 兜底；数值/未知键/相对路径验证保留 |
| S02 | core/window/validation 删除由配置、reader 或本次内部构建保证的重复检查；restore_training 消费已按 training=True 读取的工件 | 新运算后有限性、core 范围与终止、行范围、持久化身份验证保留 |
| S03 | writer 消费 reader/task 的规范 CPU 输入，固定既有 chunk、显式 case_name，移除重复全量扫描及通用转换 | dtype/layout、帧顺序、完整计数、磁盘内容匹配与发布保留 |
| S04 | 删除无人消费的生产 statistics，CPU 严格判定直接返回 mask | CPU FP64 端点减法、NumPy einsum、严格 `< radius²`、候选和稳定边序保持 |
| S05 | 删除唯一 producer 恒真写入的 metrics.json.complete 及读取分支 | 旧 JSON 的多余 complete=True 自然忽略；H5 的真实 complete 状态继续保留 |
| S06 | runner 独占 progress.rankN.json；validation 只负责 score/best，复用 append_jsonl | last.pt→validation、generation→log→best 顺序保持 |

删除内部检查时逐个追踪了实际调用者。core 配置类型/正数负例移到 `test_cli.py` 的配置边界，原 core 数值范围和终止 oracle 保留；CUDA ambiguity 的观察移入测试 spy。`_ANCHOR_STREAM` 字面量、七场协议、v2 标识和权重键保持。

两份 YAML 继续显式表达参考实验配方，未因与默认值重复而删除实验设置。`ModelSpec`、`HaloGraph`、`LocalBatch`、`FrameMetrics` 保留。两个导出完成检查仍分别承担父进程廉价探测与 worker 完整匹配/恢复，不合并成重复全量读回。

### 实施提交

- `7b0f4eb`：恢复收尾、JSONL、锁异常和训练状态/校验职责。
- `7f0391c`：显式配置、benchmark 参数及轻量入口回归。
- `adcb37d`：selector、采样和图接口简化。
- `6e1555a`：导出报告恢复、错误分类与结果契约。

## 当前实际验证

| 验收 | 实际结果 | 覆盖与限制 |
|---|---|---|
| 全部非 distributed CPU 测试 | **103 passed / 12 skipped**，31.75 s | JUnit 115 case、0 failure、0 error；包含新回归，非全 GPU 通过 |
| 训练专项 | **12 passed** | 中间/终末中断、等目标新目录、模型/optimizer/全部 RNG、日志 newline、锁错误与 fd 释放 |
| 导出/评估专项 | **4 + 12 passed** | 帧顺序、未完成拒绝、报告恢复、缺报告重算、I/O 分类、identity、旧 JSON、worker/summary |
| 轻量入口/配置 | **16 passed** | YAML mapping、路径/未知键、core 参数的单一配置边界、显式 argv 与 shell 路由 |
| 原生六步旧/新独立进程 | **精确一致** | 相同合成数据与配置、单线程 FP32、真实 MeshGraphNet 前后向，现有 dense CPU 图 oracle |
| 旧版第三步 v2 → 候选第六步 | **精确一致** | 恢复完整旧目录；39 个原始 fixture/基线工件文件哈希不变 |
| core/window/CPU 谓词实际模块 A/B | **36 / 20 / 3 组精确一致** | core IDs/anchor/depth、window draws、严格 FP64 谓词；不替代 CUDA |
| H5/XMF 旧/新序列化 | **全部内容一致** | 16 个 H5 组/数据集的属性、数据字节、dtype、shape、chunks；XMF 字节一致 |
| 损坏的完整路径 H5 | **原始 OSError，未覆盖** | 实际 file signature not found；未创建 partial；不是伪造真实磁盘故障 |
| 主/训练/评估/诊断/benchmark/worker help | **6 个实际进程全部成功** | worker 使用 python -S；另有受控 worker 路由探针，未冒充 GPU smoke |
| Ruff、格式、54 Python 编译、shell 语法、diff whitespace | **通过** | 新增一个 test_cli.py；没有为通过检查改科学断言 |
| 三 rank Gloo，默认接口 | **3 failed，BLOCKED** | TCP device 初始化 Operation not permitted，未到测试主体 |
| 三 rank Gloo，显式 lo | **3 failed，BLOCKED** | 相同权限问题，无多卡通过证据 |
| CUDA | **11 个 case skipped** | 无 CUDA driver/device |
| 本地冻结 normalization | **1 个 case skipped** | 真实文件未提供，没有制造同名文件消除 skip |
| 真实数据/生产权重/NLS/VTK | **NOT_RUN** | 本地交接列出输入、命令和判定 |

专项测试是开发阶段定位证据，与最终 103 个通过 case 有重叠，不能相加宣称更高的全套通过次数。本轮没有采用上一轮 93 passed 的历史次数充当候选结果。

### 精确比较范围

基线连续 6 步、基线停止于第 3 步、候选连续 6 步、候选读取基线第 3 步完整工件后恢复到第 6 步，四个训练进程均退出 0。精确比较 model、optimizer、全部 rank RNG、config、identity、validation bank、exposure、更新/验证科学日志、best 代次及分数和 result。

只排除时间、RSS、输出 checkpoint 路径和源码 provenance；数值容差为零。使用真实原生模型，但构图为既有独立 dense CPU oracle，不声称覆盖 Warp GPU。序列化 A/B 使用相同合成物理帧，验证写盘内容，不冒充真实 36 步 rollout。

早期依赖尚未完成时训练专项曾为 6 passed / 6 failed，失败均来自缺 torch_scatter；依赖补齐后无需改源码即通过。跨 checkout 比较器初版错误地假设 optimizer 字典键全为字符串，只修正仓库外比较器后对同一批结果重新比较；未改产物、预期值或容差。

### Gloo 原始错误

两个接口设置的失败都发生在 `distributed.initialize → DistributedManager.initialize_env → init_process_group → ProcessGroupGloo`，早于 SGD 或锁测试主体：

```text
RuntimeError: [enforce fail at /__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/device.cc:186] rv != -1. -1 vs -1. Operation not permitted
RuntimeError: [enforce fail at /__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/device.cc:33] rv != -1. -1 vs -1. Operation not permitted
```

三个 case 保持原样：`test_ddp_equal_sample_weight_and_no_sync[1]`、`[2]` 和 `test_ddp_directory_lock_broadcast_and_rank_local_cleanup`。没有修改上游初始化或改用 mock 消除失败。

## 环境与实际命令

临时 CPU 环境独立于仓库依赖；Python 3.12.16，torch 2.13.0+cpu，torchvision 0.28.0+cpu，torch-geometric 2.8.0.post1，torch-scatter 2.1.2，warp-lang 1.20.0，tensordict 0.15.6，NumPy 2.5.5，h5py 3.16.0，pytest 9.1.1，ruff 0.17.6。torch-scatter 使用现有 gcc/g++ 从原始包构建；未修改其实现或项目依赖。`torch.cuda.is_available() == False`，`torch.version.cuda is None`。

以下命令从候选仓库根执行：

```bash
HVI_TEST_PYTHON=/workspace/scratch/59e6bf81feca/simplicity_work/venv/bin/python

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$HVI_TEST_PYTHON" -m pytest \
  lagrangian_baselines/hvi3d/tests \
  --ignore=lagrangian_baselines/hvi3d/tests/test_distributed.py -q -ra

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$HVI_TEST_PYTHON" -m pytest \
  lagrangian_baselines/hvi3d/tests/test_distributed.py -q -ra --tb=short

CUDA_VISIBLE_DEVICES='' GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 \
  "$HVI_TEST_PYTHON" -m pytest \
  lagrangian_baselines/hvi3d/tests/test_distributed.py -q -ra --tb=short

"$HVI_TEST_PYTHON" -m ruff check lagrangian_baselines
"$HVI_TEST_PYTHON" -m ruff format --check lagrangian_baselines
bash -n lagrangian_baselines/hvi3d/scripts/setup_env.sh
git diff --check
```

实际 Gloo 外层另设 120 秒进程期限，分别在 19.22 / 21.62 秒正常返回 pytest failure，没有触发期限。完整 stdout、JUnit、独立比较驱动、源清单和环境 JSON 保存在本轮验证材料包；不把临时依赖、合成数据或日志放进生产模块。

## 验证源码指纹

实现清单包含 59 个非 Markdown 跟踪文件（54 Python、2 YAML、TOML、requirements、shell）。对 `{仓库相对路径: 文件SHA256}` 按 `sort_keys=True, separators=(",", ":")` 编码的清单摘要为：

```text
6c696a1153de76d7d7a501585dcb9322caec37a3da20c61a3e80673947e7b6b3
```

该清单与已测试实现一致，后续文档提交不改变它。GitHub 发布的实现与云端测试快照的 Git tree 同为 `c7321805206c0a1ad3d99e5de1e12b336ada9c80`；通过连接器生成的提交元数据没有改变源码内容。相对本轮基线和 main 的官方目录 diff 均为空。初次审阅、实现、独立复核和最终测试的区别在材料中保留；尚未取得的 GPU、生产工件及 F08 数据证据见[本地交接](simplicity_handoff.md)。
