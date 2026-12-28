# CrystalScout

**Data-Driven Topological Crystal Discovery through Symmetry-Constrained Search and Agent Decisions**

CrystalScout 用对称性约束下的算子生成候选结构，并由智能体规划搜索与选择候选，姐妹项目 [CrystalEditor](https://github.com/tr1v1a1/CrystalEditor) 则让大语言模型直接编写编辑程序。

## Introduction

晶体结构的组合空间随元素种类与可编辑位点数量迅速增长，而结构弛豫与性质评估的计算成本限制了大规模枚举搜索。如何在有限计算预算下识别最具潜力的候选结构，是高通量拓扑材料发现面临的重要挑战。

我们提出 CrystalScout，一种结合晶体对称性、物理代理模型与智能体决策的材料搜索框架。该方法通过对称性约束下的元素替位、电荷补偿与有序扩胞生成候选结构，利用代理模型进行快速预筛，并引入智能体规划搜索路径、分配评估资源与优化候选选择。

在涵盖 399 个母体晶体的对照实验中，CrystalScout 的最优策略在 1,000 个有效导出结构中获得 **832 个严格拓扑 S.U.N. 候选（83.2%）**，较固定双路由基线增加 **42 个**。进一步的消融实验表明，拓扑预筛对搜索效率具有重要贡献，而在相同备选集合下，大语言模型与最低静态能选择策略获得了相同的严格命中数。

## Architecture

<p align="center">
  <picture>
    <source media="(max-width: 1023px)" srcset="assets/architecture-mobile.svg">
    <img src="assets/architecture.svg" width="960" alt="从对称性编辑、代理预筛与智能体选择到结构弛豫和盲评">
  </picture>
</p>

对称性算子生成候选结构，代理模型预筛稳定性与拓扑性质，智能体决定哪些结构进入弛豫。

## Results

六组策略共用 399 个母体，每组各导出 1,000 个有效结构。

严格命中须满足稳定性、唯一性和新颖性（S.U.N.），且保存胞的拓扑预测为非平庸；联合凸包 J⁺ 按约化化学式计数。

| 策略 | 普通 S.U.N. | 严格拓扑 S.U.N.（产率） | 高置信候选 | 联合凸包 J⁺ |
|---|---:|---:|---:|---:|
| 几何随机 | 381 | 231/1,000 (23.1%) | 90 | 98 |
| 热力学排序 | 918 | 551/1,000 (55.1%) | 344 | 370 |
| 全代理局部编辑 | 791 | 754/1,000 (75.4%) | 438 | 424 |
| 宏观规划 | 797 | 760/1,000 (76.0%) | 414 | 407 |
| 固定双路由基线 | 821 | 790/1,000 (79.0%) | 421 | 406 |
| **连续会话选择策略** | **866** | **832/1,000 (83.2%)** | **438** | **414** |

- **连续会话选择**共执行 1,018 次正式评估（导出率 98.23%）。832 个严格命中包括 417 个 TI/TCI（全部填充相容）和 415 个 TSM；832 个均满足低磁矩条件，470 个达到深稳标准；438 个高置信候选中，187 个在原胞与惯用胞下均判为 TI/TCI。
- **决策归因**方面，在 161 组相同备选中，固定双路由原选择、最低静态能规则和 LLM 的严格命中数分别为 **62 / 106 / 106**，完整运行多出的 42 个命中不能单独归因于 LLM。
- **消融与泛化**方面，全库（1,879 个母体）关闭拓扑预筛后严格命中由 790 降至 454；历史三折母体隔离的严格命中率为 **65.84% ± 1.47%**。
- **代理评估**采用 `chgnet==0.4.2` 加载 CHGNet 0.3.0 权重，依据固定的 Materials Project（MP）相图判断稳定性，由 XBERT 完成拓扑三分类，名单冻结后使用 5,000 条参考记录核验新颖性。

## Interactive Report

[本地离线报告](report.html)包含结果与指标、系统架构、理化特征、实验对比四个页面。

下载仓库后用浏览器打开，可比较六组曲线、筛选和旋转查看 1,000 个晶胞，导出 CIF 或 CSV。

## Quick Start

在仓库根目录执行，前两步无需模型。

```bash
bash generate.sh --verify                                      # 离线核验公开结果
xdg-open report.html                                           # Linux 桌面打开报告
bash generate.sh --setup                                       # 安装搜索依赖与本地物理模型
COMPUTE_BACKEND=local bash generate.sh --search --r4-panel 80  # 用自带 399 个母体本地试跑，导出 80 个结构
```

环境要求、全库搜索开发包与在线模式（`--live`）见[运行指南](docs/usage.md)与[搜索配置](SEARCH.md)。

## Documentation & Structure

- [指标定义与筛选条件](docs/methods.md#终检与电子诊断) · [联合凸包与能量敏感性](docs/methods.md#联合凸包与能量敏感性) · [决策归因](docs/methods.md#千条盲评的计数与归因)
- [搜索配置与消融](SEARCH.md#已记录的实验结果) · [复现范围](docs/usage.md#复现范围) · [三折验证与复现边界](scripts/REPRODUCTION.md)

```text
CrystalScout/
├── runtime/        智能体调度、对称性编辑与物理评估
├── data/           基准对比曲线与导出晶胞
├── evidence/       弛豫、相图与拓扑评估记录
├── scripts/        报告导出、结果核验与测试
├── docs/           方法说明与运行指南
└── assets/         架构图、样式与本地依赖
```

## References

- **晶体生成与搜索** · [CrystalFormer](https://arxiv.org/abs/2403.15734) · [MatLLMSearch](https://arxiv.org/abs/2502.20933) · [MatLLMSearch 源码](https://github.com/JingruG/MatLLMSearch)
- **机器学习势与相图** · [CHGNet Python 包 0.4.2](https://pypi.org/project/chgnet/0.4.2/) · [Materials Project 固定相图](https://figshare.com/ndownloader/files/48241624)
- **拓扑分类与评估** · [Kaggle 评估资源](https://www.kaggle.com/datasets/quantllm/mindnone-matgen/versions/5) · [DC-XB / XBERT](https://github.com/haosheng-21/DC-XB-model)
- **新颖性核验** · [5,000 条参考结构](https://drive.google.com/file/d/14e5p3EoKzOHqw7hKy8oDsaGPK6gwhnLV/view?usp=sharing)

## License

源码与脚本采用 [MIT License](LICENSE)。外部数据与模型的授权信息见[资源清单](runtime/resources/manifest.json)。

随附许可包括 [KaTeX](assets/vendor/katex/LICENSE)、[Lora](assets/vendor/fonts/OFL-Lora.txt) 和 [Poppins](assets/vendor/fonts/OFL-Poppins.txt)。
