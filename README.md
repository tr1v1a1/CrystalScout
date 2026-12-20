# TopoMatAgent

**Symmetry-Constrained and Physics-Informed Agent for Topological Materials**

## Introduction

拓扑材料的发现面临庞大的晶体构型空间、复杂的电子结构以及高昂的物性计算成本，如何在有限计算资源下高效搜索兼具稳定性、新颖性与非平庸拓扑性质的晶体，是 AI4S 中具有挑战性的问题。本项目从拓扑能带的对称性保护与绝热稳定性出发，将物理先验嵌入智能体的搜索空间与决策过程，以 Wyckoff 等价轨道为基本编辑单元，将高维晶体生成问题转化为对称性约束下的离散化学搜索。通过分层 Agent 架构，融合自适应种子调度、LLM 多目标决策、弛豫前物理预筛与并行科学计算，构建物理反馈驱动的自主探索闭环。最终，在 1,000 个有效导出结构中，严格拓扑 S.U.N. 代理命中率达到 65.5%。

## Agent Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="TopoMatAgent Three-Layer Architecture" width="620">
</p>

## Results

### 核心指标（归档最终方案）

| 归档实验指标 | 结果 |
| --- | --- |
| 公开 V5 普通 S.U.N. | 688 / 1,000 个有效结构（68.8%） |
| 项目严格拓扑 S.U.N. | 655 / 1,000 个（65.5%），其中 375 个拓扑半金属（TSM）、280 个拓扑绝缘体类（TI/TCI） |
| 严格命中中的高置信拓扑候选 | 287 个，其中 106 个在原胞与惯用胞下均判为 TI/TCI |
| 联合凸包稳定且末态低磁矩（< 0.10 μB） | 536 个不重复化学式（185 类骨架）；+24.5 meV/atom 能量上移后保留 310 个，排除稀疏体系及同族共存标记后保留 243 个 |
| 归档运行开销（含 589.15 秒终评） | 墙钟 35.3 分钟（2.12 秒/结构），482 次排序请求，565,003 tokens |

### 基线与方法演进对照

| 方案 | 种子 / 元素域 | 核心改动 | 严格拓扑 S.U.N. | 墙钟速度 | Token 消耗 |
| --- | --- | --- | --- | --- | --- |
| 基线：单点替换 | 52 种子 | 单点替位、串行执行，无物理预筛与骨架配额 | 215 / 1,000（21.5%） | 19.19 秒/个 | 91.2 万 |
| 并发搜索 | 80 种子 | 引入 Wyckoff 菜单编辑与并发选号、常驻物理进程（未加四项物理检查与骨架配额） | 776 / 1,000（77.6%） | 2.11 秒/个 | 85.3 万 |
| 加入四项物理检查 | 400 种子 / 62 元素 | 切换至 400 种子，引入四项物理检查、V/Fe/Co/Ni 磁矩门控与每骨架 ≤ 5 配额 | 656 / 1,000（65.6%） | 5.75 秒/个 | 191.9 万 |
| 物理检查 + 并发 | 400 种子 / 62 元素 | 新增跨通道骨架预约、父节点几何复用并精简磁矩计算 | 647 / 1,000（64.7%） | 2.46 秒/个 | 126.4 万 |
| **最终方案** | **400 种子 / 62 元素** | **保留全部四项物理检查与 8 并发 / 4 常驻物理池，优化推理配置** | **655 / 1,000（65.5%）** | **2.12 秒/个** | **56.5 万** |

## 归档与文档

| 归档文件与文档 | 用途 |
| --- | --- |
| [input.json](input.json) | 按生成顺序保存的 1,000 个晶体结构，可直接用于重评 |
| [result.json](result.json) · [物理汇总](evidence/experiments/rep10_physics.json) | 核对命中数、运行开销、联合凸包与能量偏移敏感性 |
| [candidates_summary.csv](candidates_summary.csv) · [evidence/](evidence/) | 按候选编号从明细表查找末态 CIF、双表示分类和物理检查记录 |
| [方法与计数口径](docs/methods.md) · [运行指南](docs/usage.md) | 查阅筛选阈值与复算范围，或配置环境、使用外部输入和恢复运行 |

## Quick Start

以下命令在仓库根目录执行。支持 Debian、Ubuntu 和 macOS，Windows 可使用 WSL2 中的 Ubuntu 或 Debian。推荐 Python 3.11 或 3.12，全量相图重评建议预留至少 12 GB 可用内存。

| 任务 | 命令 |
| --- | --- |
| 离线核验归档（仅需 Python 标准库） | `bash generate.sh --verify` |
| 安装科学环境和资源（首次需联网） | `bash generate.sh --setup` |
| 安装后离线试跑 2 个结构 | `bash generate.sh --smoke-test` |
| 安装后重评归档坐标 | `bash generate.sh --evaluate input.json` |
| 配置正式生成所用的 API | `bash generate.sh --API setup` |
| 开始正式生成（默认目标 1,000 个结构） | `bash generate.sh --run` |
| 使用自定义种子和参考库生成 | `bash generate.sh --run --seeds <seeds.json> --reference <ref.csv>`（详见 [运行指南](docs/usage.md)） |

## Repository Structure

```text
TopoMatAgent/
├── runtime/
│   ├── src/arch_v2/
│   │   ├── generation_loop.py     # Agent 主循环
│   │   ├── campaign_state.py      # 状态与种子调度
│   │   ├── operators.py           # 对称性编辑算子
│   │   ├── ballots.py             # LLM 决策接口
│   │   ├── worker_pool.py         # 并行科学计算
│   │   ├── toolkit.py             # 科学工具接口
│   │   └── stage_a/
│   │       ├── screen.py          # 静态物理预筛
│   │       ├── physical_gates.py  # 物理约束
│   │       └── settlement.py      # 终评与结算
│   ├── data/
│   └── resources/
├── scripts/                       # 环境配置与实验核验
├── evidence/                      # 科学计算证据
├── docs/                          # 方法与使用说明
├── generate.sh                    # 统一运行入口
├── input.json                     # 生成的晶体结构
└── result.json                    # 实验结果
```

## References

- **CrystalFormer** 探索了利用空间群与 Wyckoff 位置生成晶体的方法，与本项目的对称性约束搜索相关。Zhendong Cao, Xiaoshan Luo, Jian Lv, Lei Wang (2024). [Space Group Informed Transformer for Crystalline Materials Generation](https://arxiv.org/abs/2403.15734)
- **MatLLMSearch** 研究了演化引导的晶体结构搜索，也是本项目所用 V5 评估器的上游来源。Jingru Gan et al. (2025). [MatLLMSearch: Crystal Structure Discovery with Evolution-Guided Large Language Models](https://arxiv.org/abs/2502.20933) · [代码仓库](https://github.com/JingruG/MatLLMSearch)
- **公开 V5 资源包**提供本项目使用的 `matllmsearch_evaluator` 评估器与 `xbert_topology_screening` 拓扑筛选包。[Kaggle 数据集 quantllm/mindnone-matgen，第 5 版](https://www.kaggle.com/datasets/quantllm/mindnone-matgen/versions/5)
- **DC-XB / XBERT** 是拓扑分类器的上游模型。分类器与权重随 V5 资源包分发，随附许可文件标注上游代码采用 MIT 协议。[DC-XB-model 仓库](https://github.com/haosheng-21/DC-XB-model)
- **机器学习势与相图**：结构弛豫和能量、力的计算使用 `chgnet==0.4.2`。分解能计算使用固定的 Materials Project 参考相图包络。[CHGNet 软件包](https://pypi.org/project/chgnet/0.4.2/) · [Figshare 相图文件](https://figshare.com/ndownloader/files/48241624) · [资源版本与校验值](runtime/resources/manifest.json)
