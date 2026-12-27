# CrystalScout

**Data-Driven Topological Crystal Discovery through Symmetry-Constrained Search and Agent Decisions**

## Introduction

晶体结构的组合空间随元素种类与可编辑位点数量迅速增长，而结构弛豫与性质评估的计算成本限制了大规模枚举搜索。如何在有限计算预算下识别最具潜力的候选结构，是高通量拓扑材料发现面临的重要挑战。

我们提出 CrystalScout，一种结合晶体对称性、物理代理模型与智能体决策的材料搜索框架。该方法通过对称性约束下的元素替位、电荷补偿与有序扩胞生成候选结构，利用代理模型进行快速预筛，并引入智能体规划搜索路径、分配评估资源与优化候选选择。

在涵盖 399 个母体晶体的对照实验中，CrystalScout 的最优策略在 1,000 个有效导出结构中获得 **832 个严格拓扑 S.U.N. 候选（83.2%）**，较固定双路由基线增加 **42 个**。进一步的消融实验表明，拓扑预筛对搜索效率具有重要贡献，而在相同备选集合下，大语言模型与最低静态能选择策略获得了相同的严格命中数。

## Companion Project

[CrystalEditor](https://github.com/tr1v1a1/CrystalEditor) 是面向同一任务的姐妹项目。

| 项目 | 晶体编辑主体 | 智能体职责 |
|---|---|---|
| [CrystalEditor](https://github.com/tr1v1a1/CrystalEditor) | LLM 编写并修订离散编辑程序 | 结构提案、诊断修订与跨波续编 |
| **CrystalScout** | 对称性约束下的晶体编辑算子 | 路由分配、代理预筛后的规划与选优 |

两个项目共享代理评估体系。CrystalEditor 按正式评估预算统计产率，CrystalScout 按有效导出数统计产率。母体面板和搜索空间也有所不同，绝对命中率不宜直接用于项目排名。

## Agent Architecture

<p align="center"><img src="assets/architecture.svg" alt="CrystalScout 的路由调度、对称性算子编辑、代理预筛与候选选优流程" width="960"></p>

1. **路由决策**。调度器根据母体谱系、候选供给和剩余配额分配局部替位与最短轴有序扩胞的名额。
2. **算子编辑材料**。底层算子执行单点替位、Wyckoff 等价轨道替位、异价协同电荷补偿及有序扩胞。
3. **代理打分与决策**。静态预筛检查电子填充、局域磁矩、分解能和拓扑预测。宏观规划可调整路线，连续会话复核组只在高能尾部的合规备选中择一。
4. **弛豫与终评**。常驻物理进程池执行结构弛豫，调度器更新谱系、竞争凸包和骨架配额。导出名单封存后，独立核验新颖性与各项评价指标。

## Results

### 核心指标

高能尾部连续会话复核组共正式派工 1,018 次，有效导出 1,000 个结构，导出率为 98.23%。主命中率以有效导出数为分母。报告中的有效交付结构数 E 对应工程记录中的有效导出数 N。

| 指标 | 结果 | 统计口径 |
|---|---:|---|
| 有效交付结构 E | 1,000 / 1,018 | 覆盖 986 种约化化学式 |
| **严格拓扑 S.U.N. T** | **832 / 1,000（83.2%）** | TI/TCI 417，TSM 415 |
| 深稳拓扑候选 T_deep | 470 | 浅稳候选 362 |
| 高置信候选 I | 438 | 其中 187 个在原胞与惯用胞下均判为 TI/TCI |
| 填充相容绝缘体候选 TI_fill | 417 | 来自 417 个严格 TI/TCI 命中 |
| 低磁矩严格拓扑 T_low-μ | 832 | 最大绝对位点磁矩 < 0.10 μB |

S.U.N. 表示稳定性、唯一性和新颖性。普通 S.U.N. 命中为 866（86.6%）。严格拓扑命中进一步要求通过质量与去重检查，且保存胞预测为 TI/TCI 或 TSM。

深稳候选要求 E_d ≤ −25 meV/atom。高置信候选进一步要求最大原子力 ≤ 0.05 eV/Å，原胞与惯用胞均判为非平庸，且惯用胞非平庸概率 ≥ 0.80。

各指标的子集可以重叠。电子填充相容不能单独确定绝缘态或实际带隙。详见[指标定义与统计口径](docs/methods.md#终检与电子诊断)。

所有稳定性与拓扑分类结果均基于 CHGNet 和 XBERT 的代理预测，以固定的 Materials Project 相图为热力学参考，并在候选名单冻结后使用 5,000 条参考记录核验组成与结构新颖性。

### 保存胞分类

XBERT 将拓扑绝缘体与拓扑晶体绝缘体合并为 TI/TCI，另两类为拓扑半金属（TSM）和平庸类（Trivial）。

| 保存胞预测类别 | 全部 1,000 个评估结构 | 严格拓扑命中 |
|---|---:|---:|
| TI/TCI | 494 | 417 |
| TSM | 460 | 415 |
| Trivial | 46 | 0 |

1,000 个有效导出结构中，原胞与惯用胞的预测类别在 965 个末态上一致。高置信筛选要求两种表示均为非平庸类，允许两者的具体类别不同。

### 预选面板六组对照

六组实验共用 399 个可编辑母体和随机种子 7，各有效导出 1,000 个结构。搜索期间不读取新颖性参考库。

| 策略 | 普通 S | 严格拓扑 T | 高置信 I | 联合凸包 J⁺ | 模型请求 |
|---|---:|---:|---:|---:|---:|
| 几何随机 | 381 | 231 | 90 | 98 | 0 |
| 热力学排序 | 918 | 551 | 344 | 370 | 0 |
| 全代理局部编辑 | 791 | 754 | 438 | 424 | 0 |
| 宏观规划 | 797 | 760 | 414 | 407 | 60 |
| 固定双路由混合基线（R4） | 821 | 790 | 421 | 406 | 0 |
| **高能尾部连续会话复核** | **866** | **832** | **438** | **414** | **41** |

连续会话复核组的严格命中数最高。全代理局部编辑与复核组均得到 438 个高置信候选，能量上移后前者多保留 10 种联合凸包化学式。

连续会话复核共处理 67 个子批次，发起 41 次模型请求，输入缓存命中率为 91.30%。

### 联合凸包与能量敏感性

固定 MP 参考相，将全部候选的能量统一上移 +24.51 meV/atom，重建联合凸包。以下各项按约化化学式去重计数。

| 筛选条件 | 保留化学式数 |
|---|---:|
| 原始能量下的联合凸包 J | 743 |
| 能量上移后的联合凸包 J⁺ | 414 |
| 排除 MP 已知化合物配比不足 3 个的体系 | 407 |
| 再排除共含 Zr/Hf、Pd/Pt 或 Rh/Ir 的配方 | 349 |

联合凸包筛选与高置信筛选分别从严格拓扑命中出发。能量上移用于检验系统误差敏感性，不能解释为合成概率。

### 决策归因与泛化消融

| 对照实验 | 主要结果 |
|---|---|
| 固定备选池的 161 席逐席对照 | R4 原选择、最低静态能规则（min-E）、LLM 分别获得 62、106、106 个严格命中 |
| 固定前 1,000 次派工 | 有效导出 982 个结构，S/T/I 为 850/816/425 |
| 历史三折母体隔离 | 严格命中率 65.84% ± 1.47% |
| 全库关闭拓扑预筛 | 严格命中从 790 降至 454 |
| 全库关闭拓扑预筛并限定单点替位 | 严格命中降至 226 |

在固定备选池的逐席比较中，LLM 与 min-E 仅有 14 席选择不同，严格命中净差为零，高置信候选净增 2 个。完整运行的后续候选与配额会随选择改变，因此多出的 42 个严格命中不能单独归因于语言模型。

三折结果按各折实际导出量计算，再报告等权均值与样本标准差。全库消融使用 1,879 个可编辑母体，与预选面板的六组实验分别统计。

[完整实验配置](SEARCH.md#已记录的实验结果) · [计数与逐席归因](docs/methods.md#千条盲评的计数与归因) · [复现范围](scripts/REPRODUCTION.md)

## Interactive Report

下载完整仓库后，用浏览器打开[本地离线报告](report.html)。

报告包含结果与指标、系统架构、理化特征、实验对比、局限与展望五个页面。可切换六组累计命中曲线，查看逐席决策、联合凸包与连续会话的缓存记录。

晶胞检视器展示高能尾部连续会话复核组的 1,000 个有效导出结构。可按元素、空间群、编辑路线与命中集合筛选，旋转查看弛豫末态，并下载 CIF 或导出筛选结果 CSV。

## Verification & Artifacts

在仓库根目录执行 `bash generate.sh --verify`，可使用 Python 3.11+ 标准库离线核对已封存的千条 MP 盲评结果。

| 文件与目录 | 内容 |
|---|---|
| [input.json](input.json) · [result.json](result.json) | 导出结构和盲评汇总 |
| [candidates_summary.csv](candidates_summary.csv) | 逐候选类别、物理量与筛选标记 |
| [evidence/](evidence/) | 弛豫末态、晶胞分类、联合凸包和实验诊断 |
| [data/](data/) | 六组累计曲线、末态 CIF 与补充测量 |
| [scripts/](scripts/) | 数据核验、消融审计与浏览器回归测试 |
| [docs/](docs/) · [SEARCH.md](SEARCH.md) | 方法判据、搜索配置与运行说明 |

离线核验使用保存的结构、代理评估结果和统计记录，不重新运行结构弛豫或分类模型。三折与全库消融的公开计数核验范围见[复现实验说明](scripts/REPRODUCTION.md#只读核验随包结果)。

## Quick Start

推荐使用 Python 3.11 或 3.12。物理计算默认使用 Colab CPU，也可配置本地后端。以下命令均在仓库根目录执行。

| 任务 | 命令 | 说明 |
|---|---|---|
| 离线核验 | `bash generate.sh --verify` | 无需模型权重或 API 凭据 |
| 检查计算配置 | `bash generate.sh --DEVICE setup --test` | 检查设备访问，不申请实例 |
| 安装环境与资源 | `bash generate.sh --setup` | 建立本地科学环境并下载公开资源 |
| 冒烟测试 | `bash generate.sh --smoke-test` | 实际生成并评估两个结构 |
| 默认全库搜索 | `bash generate.sh --search` | 需要 `development.json`，默认目标为 150 个有效导出 |
| 开放目标搜索 | `bash generate.sh --search --goal "<目标>"` | 离线复用已校验配方，在线编译须加 `--live` |
| 固定双路由试跑 | `bash generate.sh --search --r4-panel 1000` | 使用预选面板，无需开发包 |
| 配置模型 | `bash generate.sh --API setup` | 配置模型端点与本地凭据 |
| 连续会话复核 | `bash generate.sh --search --r4-panel 1000 --live` | 调用在线模型，可能计费 |
| 单元测试 | `python3 -B -m unittest discover -s scripts -p 'test_*.py'` | 使用已安装项目依赖的 Python 环境 |

全库搜索与固定面板均会执行实际物理计算。使用 Colab 后端时可能消耗计算配额。在线模型调用和计算实例的配置相互独立。

详见[运行指南](docs/usage.md)与[搜索说明](SEARCH.md)。

## Repository Structure

| 路径 | 职责 |
|---|---|
| `runtime/src/agent/` | 搜索调度、批次控制与候选分配 |
| `runtime/src/llm/` | 宏观规划、连续会话与上下文缓存 |
| `runtime/src/memory/` | 母体谱系、候选前沿与骨架配额 |
| `runtime/src/tools/` | 规划工具、目标编译与规则校验 |
| `runtime/src/physics/` | 对称性编辑、静态预筛、结构弛豫与终评 |
| `runtime/resources/` | 科学资源清单与本地资源 |
| `runtime/data/` | 搜索所需的固定数据 |
| `data/` | 盲评数据、累计曲线与末态 CIF |
| `evidence/` | 逐候选物理记录和评价证据 |
| `scripts/` | 安装、数据核验、实验审计与测试 |
| `assets/` | 架构图、样式、交互脚本与本地依赖 |
| `docs/` | 方法说明与运行指南 |
| `generate.sh` | 统一命令入口 |
| `report.html` | 离线交互报告 |

## References

- **晶体生成与搜索** · [CrystalFormer](https://arxiv.org/abs/2403.15734) · [MatLLMSearch](https://arxiv.org/abs/2502.20933) · [MatLLMSearch 源码](https://github.com/JingruG/MatLLMSearch)
- **机器学习势与相图** · [CHGNet 0.4.2](https://pypi.org/project/chgnet/0.4.2/) · [Materials Project 固定相图](https://figshare.com/ndownloader/files/48241624)
- **拓扑分类与评估** · [Kaggle V5 评估资源](https://www.kaggle.com/datasets/quantllm/mindnone-matgen/versions/5) · [DC-XB / XBERT](https://github.com/haosheng-21/DC-XB-model)
- **封存后新颖性评价** · [5,000 条参考结构](https://drive.google.com/file/d/14e5p3EoKzOHqw7hKy8oDsaGPK6gwhnLV/view?usp=sharing)

## License

本仓库源码与脚本采用 [MIT License](LICENSE)。`assets/vendor/` 中的字体与 KaTeX 遵循随包许可。外部数据、模型权重和上游代码遵循各自的许可条款，来源见[资源清单](runtime/resources/manifest.json)。
