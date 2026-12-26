# 复现实验

以下研究脚本在调用端直接计算，不使用统一入口的计算配置。重任务请在 Colab 算力实例内执行，并在结束前回收产物。用户搜索见[使用指南](../SEARCH.md)。

## 只读核验随包结果

在仓库根目录运行以下命令。两个审计脚本需要安装项目 Python 依赖，无需设置 `PYTHONPATH`，也不需要下载权重、相图或开发包。若使用外部环境，将 `.venv/bin/python` 换成对应解释器。

```bash
.venv/bin/python -B scripts/audit_macroreact_folds.py
.venv/bin/python -B scripts/audit_macroreact_ablation.py
.venv/bin/python -B scripts/macroreact_folds.py --help
.venv/bin/python -B scripts/macroreact_ablation.py --help
```

新克隆没有原始运行目录。三折审计从 [逐折表](../SEARCH.md#已记录的实验结果) 复算三折均值和样本标准差，并核对留出母体数。消融审计从 [全库数据](../data/stage_v2.js) 统计六组派工、导出和各档命中，逐条比对默认组的 1,000 个终态标记。输出的 `scope` 分别为 `published_fold_counts` 和 `published_dispatch_counts`，`receipts_checked` 为 `false`。这些检查不能证明逐条运行记录或跨折去重结果。

若对应运行目录已存在，审计会检查原始记录，资料不全时直接报错。要强制检查完整记录，请使用下文的 `--records`。千条 MP 盲评有独立的交付数据，用 `bash generate.sh --verify` 核验。

## 三折母体隔离验证

需使用跟踪文件干净的同一 Git 提交、可用热索引和完整开发包。以下命令将在本机冻结新划分并启动计算。

```bash
.venv/bin/python -B scripts/macroreact_folds.py freeze
.venv/bin/python -B scripts/macroreact_folds.py run
.venv/bin/python -B scripts/audit_macroreact_folds.py --records
```

1. `freeze` 将 1,879 个可编辑母体按 ID 切为 627 / 626 / 626，平衡匿名骨架、是否来自原 400 个种子及每原子体积是否超过 30 Å³。当前划分不读取带隙或模型分数。历史实验有额外的带隙分层，因此重新冻结不保证逐折 ID 与历史记录相同。划分保存在 `runs/macroreact_1000_3fold/splits.json`，已存在的实验目录会阻止重建。
2. `run` 会启动三次完整的千条预算计算。各折以 101、202、303 为种子，在独立进程中依次运行，互不传递候选或配额。启动前校验划分和版本，已存在的运行会被拒绝。
3. 审计脚本只读运行记录，在标准输出打印 JSON。保留原运行路径并启用 Python 断言。脚本核对派工、逐条终态、双视角标签、计费、配额和时间，再按相同匹配容差计算跨折重合。母体 ID 互斥，骨架和生成的终态仍可重合。

## 全库千条受控消融

在仓库根目录使用同一开发包和物理资源。所有组固定种子 7，使用 7 个单线程 CPU 工作进程，按组串行执行。索引、日志、计时和原始结果保存在忽略的 `runs/macroreact_ablation_1000/`。以下命令启动真实离线计算，不读取模型服务凭据。

```bash
.venv/bin/python -B scripts/macroreact_ablation.py prepare
.venv/bin/python -B scripts/macroreact_ablation.py probe
.venv/bin/python -B scripts/macroreact_ablation.py run
.venv/bin/python -B scripts/audit_macroreact_ablation.py --records
```

1. `prepare` 分别准备现版及旧物理配置的索引。两种配置使用相同母体，允许的替位邻接表不同。
2. `probe` 将每组限制在首波，保留千条预算的派工节奏，随机组和关闭拓扑预筛的单点组各重复一次。可在后三条命令中都指定相同的 `--reference`，指向含 `contract.json`、`candidates.jsonl` 和完整终检记录的默认组目录，其上一级须有外部计时 `wall.json` 与 `run.log`。仅当首波 40 次派工的输入、动作和逐条结算一致时才复用该组。未指定或存在差异时重跑完整组。
3. `run` 先核对预检，再执行正式组。每组沿用千条预算，实际导出可能不足 1,000。保留原目录，缺失或不完整的记录会阻止审计。
4. 审计脚本在标准输出打印 JSON。以终检结果回填派工和导出顺序，曲线从零开始，每点按普通、严格、高置信排列。空间群保持率比较实际用于编辑的直接父体与子代终检晶胞，容差 0.01 Å 和 5°。按直接父体中被替换原子的对称等效位点数，把单点替位分为单原子轨道和多位点轨道，分别统计分型与高置信命中。六组并集凸包将所有导出作为竞争相，按各组严格、低磁矩且符合填充要求的化学式计数。

若已有其余五组的记录与索引，可仅在 `probe` 和 `run` 两条命令末尾加 `--arm single_no_topo_gate`。该组单独保存预检结果，原组记录保持不变。随后按原来的 `--reference` 设置审计六组。各组分别校验运行时版本、首波和结算记录。

| 组名 | 相对完整组的改动 |
| --- | --- |
| `full` | 默认全库搜索 |
| `single_only` | 仅生成单点替位，其余预算、排序与检查不变 |
| `no_topo_gate` | 放行静态平庸类，同时去掉静态拓扑置信度在排序和席位判定中的影响。保留预测异常、磁矩、能量和电子填充检查 |
| `single_no_topo_gate` | 仅生成单点替位，同时按上一组的规则关闭拓扑预筛，补齐两种编辑策略与两种预筛设置的四种组合 |
| `random_rank` | 对通过静态与兄弟凸包检查的每个菜单独立随机打乱，截取至多 8 项。保留母体轮转、席位上限、次席配方去重和骨架预约 |
| `legacy_physics` | 整组关闭物理升级，恢复未预缩放的固定晶格弛豫、旧替位邻接表和奇电子检查，关闭能量偏移校准。保留混合轨道、共同的兄弟凸包检查和骨架预约 |
