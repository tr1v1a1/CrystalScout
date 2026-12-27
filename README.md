# CrystalScout

**Symmetry-Constrained and Physics-Guided Scientific Agent for Topological Crystal Discovery**

## Introduction

CrystalScout 从已知晶体出发，在对称性约束下进行元素替位和有序扩胞，根据物理反馈搜索可能稳定的拓扑材料。大语言模型（LLM）可规划搜索路线，也可在固定双路由基线上通过连续会话复核静态分解能较高的候选。在以 Materials Project（MP）为搜索期参考的盲评中，高能尾部连续会话复核的严格命中数最多，1,000 个导出结构中有 832 个满足严格拓扑 S.U.N. 判据，438 个进一步通过加严筛选。结果来自 CHGNet 和 XBERT 的代理评估，拓扑性质仍需 DFT+SOC 验证。

## Agent Architecture

<p align="center"><img src="assets/architecture.svg" alt="CrystalScout 的搜索、物理反馈与独立终评流程" width="780"></p>

搜索默认采用确定性调度，LLM 按需启用。导出名单冻结后，系统用 5,000 条参考记录独立核验新颖性。

## Results

六组共用 399 个可编辑母体的预选面板，名单冻结前不读取新颖性参考库。下表列出**高能尾部连续会话复核**的结果。

| 指标 | 结果 |
|---|---|
| 普通 S.U.N.（S） | 866（86.6%） |
| 严格拓扑 S.U.N.（T） | **832（83.2%）**，TSM 415 / TI/TCI 417 |
| 加严候选（I） | 438，其中 187 个在原胞和惯用胞下均判为 TI/TCI |
| 联合凸包 J / 候选能量上移 24.5 meV/atom 后 J⁺ | 743 / 414 个化学式 |
| 连续会话 | 41 次请求，输入缓存命中率 91.3% |

详见[S.U.N. 与加严判据](docs/methods.md#终检与电子诊断)与[联合凸包筛选](docs/methods.md#千条盲评的计数与归因)。

### 六组对照（各导出 1,000 个结构）

| 策略 | S / T / I | J⁺ | 模型请求 |
|---|---:|---:|---:|
| 几何随机 | 381 / 231 / 90 | 98 | 0 |
| 热力学排序 | 918 / 551 / 344 | 370 | 0 |
| 全代理局部编辑 | 791 / 754 / 438 | 424 | 0 |
| 宏观规划 | 797 / 760 / 414 | 407 | 60 |
| 固定双路由混合基线（R4） | 821 / 790 / 421 | 406 | 0 |
| **高能尾部连续会话复核** | **866 / 832 / 438** | **414** | **41** |

- **逐席归因**　同一备选池的 161 席中，R4 原选择、最低静态能规则（min-E）和 LLM 的严格命中数分别为 62、106 和 106，完整运行多出的 42 个严格命中不能单独归因于 LLM。
- **三折母体隔离**　严格命中率为 65.84% ± 1.47%。
- **全库消融**　关闭拓扑预筛后，T 从 790 降至 454。

查看[完整对照与实验条件](SEARCH.md#已记录的实验结果)。

## Verification & Artifacts

在仓库根目录运行 `bash generate.sh --verify`，仅需 Python 3.11+ 标准库即可离线核对千条 MP 盲评的全部计数。

| 文件与目录 | 内容 |
|---|---|
| [input.json](input.json) · [result.json](result.json) | 导出结构与盲评汇总 |
| [candidates_summary.csv](candidates_summary.csv) · [evidence/](evidence/) | 逐候选指标、弛豫末态、分类与相图证据 |
| [data/](data/) | 六组累计命中曲线、末态 CIF 与补充测量 |
| [docs/](docs/) · [SEARCH.md](SEARCH.md) · [scripts/REPRODUCTION.md](scripts/REPRODUCTION.md) | 方法判据、搜索配置与复现范围 |

## Quick Start

物理计算默认使用 Colab CPU，也可按[运行指南](docs/usage.md#计算配置)切换到本地后端。

| 任务 | 命令 | 说明 |
|---|---|---|
| 离线核验 | `bash generate.sh --verify` | 无需模型权重 |
| 检查计算配置 | `bash generate.sh --DEVICE setup --test` | 不分配实例 |
| 两结构试跑 | `bash generate.sh --smoke-test` | 弛豫与终评 |
| 默认全库搜索 | `bash generate.sh --search` | 需 [development.json](SEARCH.md#准备资源和索引) |
| [开放目标搜索](SEARCH.md#用一句话指定目标) | `bash generate.sh --search --goal "<目标>"` | 加 `--live` 才在线编译，可能计费 |
| [预选面板复现](SEARCH.md#固定双路由与高能尾部复核) | `bash generate.sh --search --r4-panel 1000` | 加 `--live` 启用尾部复核 |
| 配置 API | `bash generate.sh --API setup` | 在线调用前配置 |

## Repository Structure

```text
CrystalScout/
├── generate.sh       命令行入口
├── runtime/src/
│   ├── agent/        搜索与批次调度
│   ├── llm/          规划、会话与缓存
│   ├── memory/       母体谱系与骨架配额
│   ├── tools/        规划工具与目标编译
│   └── physics/      晶体编辑、筛选与终评
├── scripts/          安装、核验与测试
├── data/             盲评数据与曲线
├── evidence/         逐候选物理证据
├── docs/             方法与运行指南
└── assets/           架构图与字体
```

## References

- [CrystalFormer](https://arxiv.org/abs/2403.15734)　空间群约束与 Wyckoff 位置
- [MatLLMSearch](https://arxiv.org/abs/2502.20933) · [上游代码](https://github.com/JingruG/MatLLMSearch)　演化搜索与评估
- [V5 评估资源](https://www.kaggle.com/datasets/quantllm/mindnone-matgen/versions/5)　结构与组成评估
- [DC-XB / XBERT](https://github.com/haosheng-21/DC-XB-model)　拓扑分类
- [CHGNet 0.4.2](https://pypi.org/project/chgnet/0.4.2/) · [MP 参考相图](https://figshare.com/ndownloader/files/48241624)　弛豫与分解能

## License

源代码与脚本采用 [MIT 许可证](LICENSE)，[字体与公式库](assets/vendor/)及[数据与模型权重](runtime/resources/manifest.json)遵循各自的上游许可。
