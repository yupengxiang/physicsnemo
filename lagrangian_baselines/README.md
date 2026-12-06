# 自有拉格朗日模型基线

本目录保存我们的场景适配、模型、训练与评估代码，通过导入使用 PhysicsNeMo。

目前实现的是 [HVI3D 七场 GNS 基线](hvi3d/README.md)：以原生 MeshGraphNet 为骨干，使用动态粒子半径图。

代码按任务组织，模型实现和配置名称包含模型名。当前 GNS 使用 `hvi3d/models/gns.py`、`hvi3d/configs/gns_train.yaml` 和 `gns_eval.yaml`。任务内部的数据、训练、评估与运行支持职责见[结构与调用关系](hvi3d/docs/architecture.md)。

实验产物统一放在仓库根目录的 `outputs/<任务>/<模型>/`；当前为 `outputs/hvi3d/gns/`，由根目录 `.gitignore` 忽略。任务目录只保留代码、配置、测试和当前文档。新增基线沿用这一命名方式，具体入口随模型实现添加。
