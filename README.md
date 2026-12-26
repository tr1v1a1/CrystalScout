# CrystalScout

**Symmetry-Constrained and Physics-Guided Scientific Agent for Topological Crystal Discovery**

## Introduction

晶体替位会同时改变局部配位、电子填充和空间群对称性。CrystalScout 从已有晶体出发，在对称性与物理约束下搜索可能稳定的拓扑材料。系统以单点替位、Wyckoff 等价轨道替位和协同替位构造候选，并允许沿晶轴有序扩胞。宏观规划器（MacroReAct）根据各批次的物理反馈调整搜索，目标编译器（Goal Compiler）将自然语言中的母体偏好与终态要求分开。在以 Materials Project（MP）为搜索期参考的盲评中，预选面板导出的 1,000 个结构中有 832 个满足严格拓扑筛选条件，其中 438 个通过加严筛选。这些计数基于 CHGNet 与 XBERT 的代理评估，候选的稳定性及拓扑性质仍需独立验证。

## Agent Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="CrystalScout 的搜索与物理反馈回路、两种可选语言模型任务和名单冻结后的独立终评" width="780">
</p>

**搜索与反馈**　`agent` 按波次分配局部编辑和有序扩胞的名额。`memory` 记录母体谱系、尚未使用的编辑和在途结构预留的骨架名额。`physics` 生成并筛选候选，在常驻进程池中执行弛豫和分类。调度器用本轮物理结果更新前沿，未用名额归还相应骨架。异价协同替位要求电荷补偿，绝缘体候选另查原胞填充。静态筛选还限制位点磁矩和分解能。

**可选的模型调用**　默认搜索采用确定性调度。指定开放目标时，`llm` 可调用 `tools` 中的[六项规划工具](SEARCH.md#纯-mp-盲评与决策工具)，首次通过校验的终态判据随即固定，后续可调整母体池与编辑规则。固定双路由的在线复核使用独立的 `submit_wave_selection` 函数，在单一连续会话中选择高能尾部候选。两种任务的请求预算与可执行操作各自独立。

**独立终评**　搜索结束并冻结导出名单后，才接入 5,000 条新颖性参考记录。V5 终检、原胞与惯用胞分类、联合凸包分析均关联到同一批保存的弛豫末态。终评信息不回流到搜索。

## Results

### 千条 MP 盲评核心指标

六组实验使用相同的预选面板与随机种子 7。400 个无标签母体中有 399 个可编辑，覆盖 281 个匿名骨架簇。搜索仅用 MP 的 105,583 个已知约化配比排除已有组成。对新颖性参考库、开发先例和带隙模型的搜索期读取次数均为 0。下表为**高能尾部连续会话复核**的结果，S、T、I 的分母均为有效导出数 N。

| 指标 | 结果 | 判定或统计范围 |
|---|---:|---|
| 正式派工 F / 有效导出 N | 1,018 / 1,000 | 18 次未导出。固定前 1,000 次派工时，N = 982，S / T / I = 850 / 816 / 425 |
| 普通 S.U.N.（S） | 866（86.6%） | 公开 V5 的有效性、稳定性及新颖性判据 |
| 严格拓扑 S.U.N.（T） | 832（83.2%） | 在 S 内检查末态质量、保存胞拓扑分类及结构重复 |
| T 的拓扑分类 | 415 / 417 | 拓扑半金属（TSM）与拓扑绝缘体或拓扑晶体绝缘体（TI/TCI） |
| 加严候选（I） | 438（43.8%） | 在 T 内进一步约束分解能、原子力及两种晶胞表示的分类 |
| I 中双表示均判为 TI/TCI | 187 | 同一末态的原胞和惯用胞均判为 TI/TCI |
| 联合凸包 J / 能量上移后 J⁺ | 743 / 414 | 从 T 独立筛选并按化学式去重。全体候选能量上移 24.51 meV/atom 后重建凸包 |
| J⁺ 的两步敏感性检查 | 407 / 349 | 限定 MP 化合物配比超过 2 个的体系，再排除共含 Zr/Hf、Pd/Pt 或 Rh/Ir 的配方 |
| 连续会话与输入缓存 | 41 次 / 91.30% | 输入 350,947 个 token，缓存命中 320,428 个，输出 1,019 个 |

I 要求有符号分解能 ≤ −25 meV/atom，末态单点最大原子力 ≤ 0.05 eV/Å，原胞和惯用胞均判为非平庸，且惯用胞非平庸概率 ≥ 0.80。J 排除原胞电子数与绝缘体预测不相容的候选，并要求低磁矩及联合凸包稳定性。I 与 J 回答不同的筛选问题，详见[判据与电子诊断](docs/methods.md#终检与电子诊断)。两种晶胞表示的预测一致仍不足以确定能隙和拓扑不变量，需进一步开展含自旋轨道耦合的第一性原理计算（DFT+SOC）。

### 受控基线对照、逐席归因与隔离消融

预选面板各组均导出 1,000 条，逐席比较固定 161 组原候选与备选池。历史三折互斥划分母体，全库消融使用 1,879 个可编辑母体。各组的 F、N 和模型请求数可能不同，以下按比较范围分别列出。

| 比较范围 | 方法或条件 | 样本数 | S / T / I | 补充统计 |
|---|---|---:|---|---|
| 预选面板 | 几何随机 | 1,000 | 381 / 231 / 90 | J / J⁺ = 199 / 98 |
| 预选面板 | 热力学排序 | 1,000 | 918 / 551 / 344 | J / J⁺ = 528 / 370 |
| 预选面板 | 全代理局部编辑 | 1,000 | 791 / 754 / 438 | J / J⁺ = 708 / 424 |
| 预选面板 | 宏观规划 | 1,000 | 797 / 760 / 414 | J / J⁺ = 699 / 407 |
| 预选面板 | 固定双路由混合基线（R4） | 1,000 | 821 / 790 / 421 | J / J⁺ = 709 / 406 |
| 预选面板 | **高能尾部连续会话复核** | **1,000** | **866 / 832 / 438** | **J / J⁺ = 743 / 414** |
| 同池逐席 | R4 原选择 | 161 | 65 / 62 / 18 | 固定搜索前缀 |
| 同池逐席 | 最低静态能规则（min-E） | 161 | 113 / 106 / 35 | 相对 R4 增加 44 个 T |
| 同池逐席 | 语言模型选择（LLM） | 161 | 113 / 106 / 37 | 相对 min-E 增加 2 个 I |
| 母体隔离 | 第 1 折，627 个母体 | 911 | 635 / 585 / 321 | 208 个终态骨架簇 |
| 母体隔离 | 第 2 折，626 个母体 | 933 | 664 / 618 / 316 | 203 个终态骨架簇 |
| 母体隔离 | 第 3 折，626 个母体 | 923 | 662 / 619 / 317 | 212 个终态骨架簇 |
| 全库消融 | 完整配置 | 1,000 | 856 / 790 / 487 | 确定性调度 |
| 全库消融 | 仅单点替位 | 1,000 | 765 / 674 / 244 | 保留拓扑预筛 |
| 全库消融 | 关闭拓扑预筛 | 1,000 | 980 / 454 / 267 | 保留混合编辑 |
| 全库消融 | 仅单点替位且关闭拓扑预筛 | 1,000 | 974 / 226 / 81 | 同时改变两项设置 |
| 全库消融 | 随机排序 | 1,000 | 640 / 585 / 302 | 保留物理筛选 |
| 全库消融 | 早期物理配置 | 1,000 | 792 / 735 / 310 | 多项物理设置共同变化 |

**完整运行**　固定双路由混合基线（Fixed Dual-Route Baseline, R4）在局部替位与沿最短轴有序扩胞之间分配名额。高能尾部连续会话复核（Full-Horizon Tail Review）保留低分解能核心及所有非正分解能候选，两者并集为 794 席。相较 R4，复核组多 42 个 T 和 17 个 I，但 T 覆盖的骨架簇从 279 降至 275，I 覆盖的骨架簇从 179 降至 175。全代理局部编辑组的 I 与复核组相同，J⁺ 多 10 个。

**逐席归因**　161 组可比选择中，模型实际替换 87 席。相对于 R4 原选择，同池最低静态能规则（Minimum Static-Energy Rule, min-E）已使 T 从 62 增至 106。模型与 min-E 仅有 14 处分歧，S、T、I 的净差为 0、0、+2。逐席对照没有独立推进后续波次，因此完整运行中新增的 42 个严格命中不能单独归因于语言模型。

**隔离与消融**　三折严格命中率的等权均值与样本标准差为 65.84% ± 1.47%。随机种子和母体子集同时改变，折间差异包含两者的影响。全库消融中，关闭拓扑预筛后 S 从 856 增至 980，T 从 790 降至 454。母体来源和预算不同，预选面板的命中率不能直接外推到全库。详见[逐折计数与实验条件](SEARCH.md#已记录的实验结果)。

## Verification & Artifacts

在有提交记录的仓库根目录运行 `bash generate.sh --verify`，即可用 Python 3.11+ 标准库核对千条基线。核验按候选编号和导出顺序关联输入、保存末态、CIF 与各项判据，无需模型权重、开发包或网络服务。完整物理复算需另行配置科学环境。不同实验独立编号，候选 ID 仅在各自的实验中有效。

| 归档文件与文档 | 用途 |
|---|---|
| [input.json](input.json) · [result.json](result.json) | 按导出顺序保存的结构和千条 MP 盲评汇总 |
| [候选明细](candidates_summary.csv) · [逐结构物理记录](evidence/experiments/candidate_audit.json) | 核对母体、替位方式、能量、力、分类及电子诊断 |
| [映射表](evidence/relaxation/mapping.json) · [弛豫末态](evidence/relaxation/final_structures.json.gz) · [V5 结果](evidence/relaxation/results.json) | 按零基序号关联输入、末态与终检结果 |
| [双晶胞分类](evidence/topology/dual_cells.json) · [加严筛选](evidence/topology/investment_report.json) | 比较原胞与惯用胞的分类，核对 I 的判定 |
| [相图核验](evidence/convex_hull/phase_verification.json) · [物理汇总](evidence/experiments/physics.json) | 核对 MP 参考相图、联合凸包和能量偏移敏感性 |
| [六组曲线与逐席对照](data/baseline_v3.js) · [末态 CIF](data/blind_cifs.js) · [补充测量](data/blind-data.js) | 查阅导出前缀、模型请求、晶胞体积和周期邻接图连通性 |
| [全库数据](data/stage_v2.js) · [三折与消融核验](scripts/REPRODUCTION.md) | 核对独立实验的公开计数，区分汇总核验与逐条原始记录审计 |
| [方法与判据](docs/methods.md) · [搜索与目标](SEARCH.md) · [运行指南](docs/usage.md) | 查阅阈值、模型局限、预算、环境与复算步骤 |

## Quick Start

核验既有结果只需第一行命令。搜索和物理复算默认使用 Colab CPU，需登录 Colab CLI，也可[配置本地后端](docs/usage.md#计算配置)。全库搜索另需 `development.json`，固定面板使用随仓库提供的母体。以下目标示例将 Sb 限定在母体，将 Bi 和中心对称性限定在终态。

```bash
goal='从含 Sb 的母体出发，终态必须含 Bi 且中心对称。'
```

| 任务 | 命令 | 前提与资源消耗 |
|---|---|---|
| 离线核验 | `bash generate.sh --verify` | 只读封存记录，无模型调用 |
| 检查计算配置 | `bash generate.sh --DEVICE setup --test` | 默认查询 Colab 访问权限，不分配实例 |
| 两结构物理检查 | `bash generate.sh --smoke-test --run-dir runs/crystal-smoke` | 真实弛豫与终评，不调用语言模型 |
| 配置开发数据 | `bash generate.sh --DEVICE setup --development-dir "$HOME/crystal-data/development"` | 改为实际开发包目录 |
| 默认全库搜索 | `bash generate.sh --search --run-dir runs/library-150` | 目标 150 条，确定性调度，可加 `--target-exports 1000` |
| 检查目标缓存 | `bash generate.sh --search --goal "$goal" --inspect` | 不派工，默认后端仍可能连接 Colab |
| 复用已验证的目标 | `bash generate.sh --search --goal "$goal" --run-dir runs/goal-offline` | 无可用缓存时停止。命中后执行物理计算 |
| 配置在线模型 | `bash generate.sh --API setup` | 仅在线模式需要。另加 `--test` 会发送可能计费的请求 |
| 在线目标编译 | `bash generate.sh --search --goal "$goal" --live --run-dir runs/goal-live` | 允许首次编译及受阻时调整，模型请求可能计费 |
| 固定双路由基线 | `bash generate.sh --search --r4-panel 1000 --run-dir runs/panel-fixed` | 预选面板，不调用语言模型 |
| 高能尾部复核 | `bash generate.sh --search --r4-panel 1000 --live --run-dir runs/panel-review` | 预选面板，允许连续会话，模型请求可能计费 |

每次新搜索使用独立的运行目录。`--target-exports 1000` 与 `--r4-panel 1000` 的母体来源和调度方式不同，重新运行也可能因代理模型、硬件和在线决策而得到不同的终态。各入口的限制见[搜索预算](SEARCH.md#选择预算)与[固定面板方法](SEARCH.md#固定双路由与高能尾部复核)。

## Repository Structure

```text
CrystalScout/
├── generate.sh                 命令行入口与计算后端选择
├── runtime/
│   ├── src/
│   │   ├── agent/              cli.py、campaign.py、routes.py 负责入口、波次和路由调度
│   │   ├── llm/                planner.py、slate_session.py 管理规划、会话与缓存用量
│   │   ├── tools/              schemas.py、decisions.py、compiler/ 定义工具并编译目标
│   │   ├── memory/             frontier.py、reservations.py 管理谱系、游标与骨架配额
│   │   └── physics/            operators.py、screen.py、evaluation/ 执行编辑、筛选与终评
│   ├── configs/                结构约束
│   ├── data/                   固定母体、留出划分和策略
│   └── resources/              科学资源清单及安装位置
├── scripts/                    安装、离线核验、数据导出、实验审计与单元测试
├── docs/                       方法、计数判据与运行指南
├── assets/                     架构图、字体和公式渲染资源
├── data/                       盲评曲线、末态 CIF、补充测量与独立全库数据
├── evidence/                   终检、分类、相图与逐结构审计记录
├── input.json                  按导出顺序保存的输入晶体
├── result.json                 盲评汇总
└── candidates_summary.csv      逐候选指标
```

`runtime/src` 为导入根。`arch_v2` 与旧顶层模块仅保留兼容入口，指向上述各包中的同一实现。

## References

- **CrystalFormer**　Zhendong Cao, Xiaoshan Luo, Jian Lv, Lei Wang (2024). [Space Group Informed Transformer for Crystalline Materials Generation](https://arxiv.org/abs/2403.15734). 相关工作讨论了空间群和 Wyckoff 位置在晶体生成中的作用。
- **MatLLMSearch**　Jingru Gan et al. (2025). [MatLLMSearch: Crystal Structure Discovery with Evolution-Guided Large Language Models](https://arxiv.org/abs/2502.20933). [上游代码](https://github.com/JingruG/MatLLMSearch)提供演化搜索与评估方法。
- **公开 V5 评估资源**　[quantllm/mindnone-matgen 第 5 版](https://www.kaggle.com/datasets/quantllm/mindnone-matgen/versions/5)包含所用评估器和拓扑分类资源。
- **拓扑分类**　[DC-XB / XBERT](https://github.com/haosheng-21/DC-XB-model)用于晶体拓扑类别的代理预测。
- **能量、力与热力学参考**　[CHGNet 0.4.2](https://pypi.org/project/chgnet/0.4.2/)用于结构弛豫和单点计算，分解能基于[固定的 MP 参考相图](https://figshare.com/ndownloader/files/48241624)。

## License

本仓库的源代码与脚本采用 [MIT 许可证](LICENSE)。[第三方字体与公式渲染库](assets/vendor/)、[科学数据集与预训练权重](runtime/resources/manifest.json)分别遵循各自的上游许可。
