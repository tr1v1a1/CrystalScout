# TopoMatAgent

**面向拓扑材料的对称性约束与物理引导搜索**

TopoMatAgent 从已有晶体出发，用单点、Wyckoff 等价轨道和协同替位产生候选。物理预筛、并行弛豫、凸包比较、骨架配额和原始 V5 终检共同决定哪些结构可以导出。拓扑分类是模型预测，命中数用于比较同一评估口径下的搜索结果。

| 搜索方式 | 适合的任务 | 入口 |
|---|---|---|
| 全库默认 | 从 1,879 个可编辑母体中批量寻找候选，确定性调度，0 次语言模型请求 | `bash generate.sh --search` |
| 开放目标 | 用一句话分别指定母体偏好和终态要求，按波次探索，离线复用已验证配方 | `bash generate.sh --search --goal "$goal"` |

开放目标只在显式指定 `--live` 时允许付费编译和受阻调整。搜索路线可以变化，首次编译确认的终态条件保持冻结。两种模式共享同一物理评估流程。

## 快速上手

**只核对 v1.0 归档**，在仓库根目录运行 `bash generate.sh --verify`。该命令只需 Python 标准库，离线检查根目录的 [input.json](input.json)、[result.json](result.json) 及对应结构和证据。归档计数为 **688 / 655 / 287**。

**新计算默认使用 Colab CPU**。本机需要 Python 3.11+、Git 和已登录的 `colab` CLI。以下命令从仓库根目录执行。先用两个晶体检查完整物理流程，无需语言模型凭据或全库开发数据。

```bash
bash generate.sh --DEVICE setup --test
bash generate.sh --smoke-test --run-dir runs/crystal-smoke
```

在新目录查看 `input.json`、`result.json` 和物理明细。运行日志保存在 `runs/colab/<会话名>/`。脚本回收结果后关闭该会话并检查会话列表。传输范围、资源缓存、显式路由和失败恢复见[运行指南](docs/usage.md)。

**选择计算资源**　默认使用标准 Colab CPU。用 `bash generate.sh --DEVICE setup` 交互配置，或用 `bash generate.sh --DEVICE setup --backend colab --runtime cpu --workers auto` 直接保存。用 `--show` 查看生效值，`--test` 仅检查账号或本地环境，不开机。设备配置与 `--API setup` 分开保存。

**配置在线模型**　仅在需要付费调用时运行 `bash generate.sh --API setup`。用 `--show` 核对生效值，`--test` 会向服务发出一次真实请求。默认 `REASONING_EFFORT=default` 沿用服务端设置，省略 `reasoning`。可用 `bash generate.sh --API setup --effort low` 单独调整。旧版在线断点请沿用原服务、模型和 `medium`。详见[配置与断点兼容说明](docs/usage.md#api-配置与-responses-协议)。

**开始全库搜索**，按[数据准备说明](SEARCH.md)提供 `development.json`。默认搜索从坐标重建几何索引。

```bash
bash generate.sh --DEVICE setup --development-dir "$HOME/crystal-data/development"
```

默认搜索目标 150 条，也可选择 1,000 条。每次运行使用新目录，实际导出量取决于可用候选。

```bash
bash generate.sh --search --run-dir runs/library-150
# 正式档可改用下行
# bash generate.sh --search --target-exports 1000 --run-dir runs/library-1000
```

开放目标可先查缓存。下面的查询不派工，不调用语言模型，默认仍需连接 Colab。首次在线编译、可选双视角排序与三折验证命令见 [SEARCH.md](SEARCH.md)。

```bash
goal='从含 Sb 的母体出发。终态必须含 Bi、中心对称、成键秩为 3，原胞和惯用胞均判为 TI_or_TCI。'
bash generate.sh --search --goal "$goal" --inspect
```

无参数运行 `bash generate.sh` 显示帮助。全库 `--search` 与原有 `--run` 共用物理终检。`--run` 使用默认 400 个种子或用户种子，默认由付费模型选择动作，也可用 `--selector utility` 或 `--selector random` 在同一菜单内离线排序。外部种子、参考库和断点恢复见[运行指南](docs/usage.md)。

## 已有千条实验对照

每行分母都是 1,000 个有效导出。普通 SUN 由公开 V5 计分，严格拓扑 SUN 另加末态质量、拓扑预测和去重条件，加严档进一步检查能量、力和双视角分类。详见[方法与计数口径](docs/methods.md)。

| 搜索方式 | 母体数 | 普通 SUN | 严格拓扑 SUN | 加严档 | 终态骨架簇 | 有效分钟 | 在线请求 / Token |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1.0 发布归档 | 400 | 688 | 655 | 287 | 235 | 34.77 | 482 / 565,003 |
| 400 母体本地调度 | 400 | 831 | 795 | 461 | 230 | 23.88 | 0 / 0 |
| **全库默认** | **1,879** | **856** | **790** | **487** | **361** | **28.69** | **0 / 0** |

全库默认的 790 条严格命中占导出的 79.0%。以 1,023 次正式派工为分母则为 77.2%，两种比率都未计入 47,501 次静态评估。有效时间从运行合同起点计至物理结算，扣除续跑停顿。全库默认版端到端为 28.77 分钟。与 400 母体本地调度相比，全库增加 131 个骨架簇，严格命中少 5 条。各方案的母体、代码和运行环境均有差异，单次对照无法分离单个改动的影响。`--verify` 的核验范围限于第一行。

**三折隔离验证**将 1,879 个母体按 ID 分为互斥的 627 / 626 / 626 条，种子为 101 / 202 / 303。各折目标均为 1,000 条，实际导出 911 / 933 / 923 条。三折等权均值 ± 样本标准差为 922.3 ± 11.0 条、普通 SUN 率 70.86% ± 1.04%、严格拓扑 SUN 率 65.84% ± 1.47%。合并去重得到 2,606 个独立终态和 410 个匿名骨架簇。详见[实验条件与逐折数据](SEARCH.md)。

## 实验数据与 v1.0 归档

[全库实验说明](SEARCH.md)涵盖默认搜索、六组消融、三折验证和开放目标实验。[全库候选数据](data/stage_v2.js)包含 1,000 条有效导出的筛选结果和显示用数值，不含坐标。

`bash generate.sh --verify` 核对根目录的 v1.0 归档。全库实验和 v1.0 分别编号，不能按编号跨版本关联。

归档严格命中 655 条，其中 375 条为 TSM、280 条为 TI/TCI。287 条加严候选中，106 条在原胞和惯用胞下均判为 TI/TCI。

| 归档文件与文档 | 用途 |
| --- | --- |
| [input.json](input.json) | 按生成顺序保存的 1,000 个晶体结构，可直接用于重评 |
| [result.json](result.json) · [物理汇总](evidence/experiments/rep10_physics.json) | 核对命中数、运行开销、联合凸包与能量偏移敏感性 |
| [candidates_summary.csv](candidates_summary.csv) · [evidence/](evidence/) | 按候选编号从明细表查找末态 CIF、双表示分类和物理检查记录 |
| [方法与计数口径](docs/methods.md) · [运行指南](docs/usage.md) | 查阅筛选阈值与复算范围，或配置环境、使用外部输入和恢复运行 |

## 目录结构

```text
TopoMatAgent/
├── generate.sh                    统一入口
├── SEARCH.md                      数据、预算、目标和实验说明
├── runtime/
│   ├── src/arch_v2/
│   │   ├── compiler_agent/        工具协议、谓词沙箱和在线用量控制
│   │   ├── physics/               晶胞与周期几何
│   │   ├── stage_a/               物理预筛、骨架配额和结算
│   │   ├── worker_pool.py         常驻物理进程
│   │   └── terminal.py            整批终检
│   ├── data/                      固定输入与策略
│   └── resources/                 科学资源清单与本地安装位置
├── scripts/                       安装、核验、三折验证和离线测试
├── docs/                          运行指南与方法
├── evidence/                      v1.0 归档证据和精简验证数据
├── input.json                     v1.0 导出结构
├── result.json                    v1.0 结算结果
├── candidates_summary.csv         v1.0 候选明细
├── assets/                        报告图形
└── data/                          报告数据
```

## 参考资料

- **CrystalFormer** 探索了利用空间群与 Wyckoff 位置生成晶体的方法，与本项目的对称性约束搜索相关。Zhendong Cao, Xiaoshan Luo, Jian Lv, Lei Wang (2024). [Space Group Informed Transformer for Crystalline Materials Generation](https://arxiv.org/abs/2403.15734)
- **MatLLMSearch** 研究了演化引导的晶体结构搜索，也是本项目所用 V5 评估器的上游来源。Jingru Gan et al. (2025). [MatLLMSearch: Crystal Structure Discovery with Evolution-Guided Large Language Models](https://arxiv.org/abs/2502.20933) · [代码仓库](https://github.com/JingruG/MatLLMSearch)
- **公开 V5 资源包**提供本项目使用的 `matllmsearch_evaluator` 评估器与 `xbert_topology_screening` 拓扑筛选包。[Kaggle 数据集 quantllm/mindnone-matgen，第 5 版](https://www.kaggle.com/datasets/quantllm/mindnone-matgen/versions/5)
- **DC-XB / XBERT** 是拓扑分类器的上游模型。分类器与权重随 V5 资源包分发，随附许可文件标注上游代码采用 MIT 协议。[DC-XB-model 仓库](https://github.com/haosheng-21/DC-XB-model)
- **机器学习势与相图**：结构弛豫和能量、力的计算使用 `chgnet==0.4.2`。分解能计算使用固定的 Materials Project 参考相图包络。[CHGNet 软件包](https://pypi.org/project/chgnet/0.4.2/) · [Figshare 相图文件](https://figshare.com/ndownloader/files/48241624) · [资源版本与校验值](runtime/resources/manifest.json)
