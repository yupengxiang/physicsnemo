# HVI3D 模型配置

[GNS 训练](gns_train.yaml)和[GNS 评估](gns_eval.yaml)提供必填数据路径及运行参数；对应实现为 [models/gns.py](../models/gns.py)。配置按 `<模型>_<用途>.yaml` 命名：训练和 benchmark 默认读取 `gns_train.yaml`，evaluate 默认读取 `gns_eval.yaml`。

数值默认值及启动校验在 [config.py](../config.py)；配置文件必须是 YAML mapping，机器路径没有代码默认值，未知字段直接报错。两份 YAML 明确记录参考实验配方，即使某个数值等于 dataclass 默认值也保留。

`TrainConfig` 明确模型宽度、十跳处理层数、core 目标、网格、优化器、学习率、累积及验证。峰值学习率为 `lr_reference * sqrt(卡数 × accumulation_steps / lr_reference_batch)`。

`EvalConfig` 只控制数据位置、精度、搜索批次、独立边批次、推进步数和内存预算。模型、半径和归一化由 checkpoint 决定。输出目录、GPU、checkpoint 和工况选择由 CLI 指定。

YAML 内相对路径基于 YAML 所在目录；CLI 路径基于当前工作目录。GPU 预算是本进程 PyTorch 分配器的上限，并同时限制在物理总显存的 95%；实际限额记录在设备信息中。

实验产物按任务和模型放在仓库根目录的 `outputs/hvi3d/gns/`，运行示例见 [README](../README.md)。
