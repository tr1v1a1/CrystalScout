# CrystalScout

**Data-Driven Topological Crystal Discovery through Symmetry-Constrained Search and Agent Decisions**

CrystalScout 由智能体规划搜索并选择候选。姐妹项目 [CrystalEditor](https://github.com/tr1v1a1/CrystalEditor) 让语言模型直接编写和修订晶体编辑程序。

## Introduction

晶体结构的组合空间随元素种类与可编辑位点数量迅速增长，而结构弛豫与性质评估的计算成本限制了大规模枚举搜索。如何在有限计算预算下识别最具潜力的候选结构，是高通量拓扑材料发现面临的重要挑战。

我们提出 CrystalScout，一种结合晶体对称性、物理代理模型与智能体决策的材料搜索框架。该方法通过对称性约束下的元素替位、电荷补偿与有序扩胞生成候选结构，利用代理模型进行快速预筛，并引入智能体规划搜索路径、分配评估资源与优化候选选择。

在涵盖 399 个母体晶体的对照实验中，CrystalScout 的最优策略在 1,000 个有效导出结构中获得 **832 个严格拓扑 S.U.N. 候选（83.2%）**，较固定双路由基线增加 **42 个**。进一步的消融实验表明，拓扑预筛对搜索效率具有重要贡献，而在相同备选集合下，大语言模型与最低静态能选择策略获得了相同的严格命中数。

## Architecture

<p align="center">
  <picture>
    <source media="(max-width: 680px)" srcset="assets/architecture-mobile.svg">
    <img src="assets/architecture.svg" width="960" alt="从对称性编辑、代理预筛与智能体选择到结构弛豫和盲评">
  </picture>
</p>

对称性算子生成候选结构，代理模型预筛稳定性与拓扑性质，智能体决定哪些结构进入弛豫。

## Results

六组共用 399 个母体，各导出 1,000 个有效结构。
[S.U.N.](docs/methods.md#终检与电子诊断) 指稳定性、唯一性和新颖性。[J⁺](docs/methods.md#联合凸包与能量敏感性) 按约化化学式计数，其余列按结构计数。

| 策略 | 普通 S.U.N. | 严格拓扑 S.U.N. | 高置信候选 | 联合凸包 J⁺ |
|---|---:|---:|---:|---:|
| 几何随机 | 381 | 231 | 90 | 98 |
| 热力学排序 | 918 | 551 | 344 | 370 |
| 全代理局部编辑 | 791 | 754 | 438 | 424 |
| 宏观规划 | 797 | 760 | 414 | 407 |
| 固定双路由基线 | 821 | 790 | 421 | 406 |
| 连续会话选择策略 | 866 | **832** | 438 | 414 |

- **连续会话选择**　1,018 次正式评估，导出率 98.23%。严格命中 **832/1,000（83.2%）**，含 417 个填充相容的 TI/TCI 和 415 个 TSM。
  832 个均满足低磁矩条件，470 个达到深稳标准。438 个高置信候选中，187 个在原胞与惯用胞下均判为 TI/TCI。
- **[决策归因](docs/methods.md#千条盲评的计数与归因)**　在 161 组相同备选中，固定双路由原选择、最低静态能规则和 LLM 的严格命中数为 **62 / 106 / 106**。完整运行增加的 42 个命中不能单独归因于 LLM。
- **[消融与泛化](SEARCH.md#已记录的实验结果)**　全库（1,879 个母体）关闭拓扑预筛后，严格命中从 790 降至 454。历史三折母体隔离的严格命中率为 **65.84% ± 1.47%**。
- **代理评估**　`chgnet==0.4.2` 加载 CHGNet 0.3.0 权重，配合固定 MP 相图与 XBERT 三分类，名单冻结后用 5,000 条参考记录核验新颖性。

## Interactive Report

[本地离线报告](report.html)包含结果与指标、系统架构、理化特征、实验对比四个页面。

下载仓库后用浏览器打开，可比较六组曲线、筛选和旋转查看 1,000 个晶胞，导出 CIF 或 CSV。

## Quick Start

在仓库根目录离线核验（Python 3.11+）。

```bash
bash generate.sh --verify
xdg-open report.html  # Linux 桌面
```

如需重新搜索，可用自带的 399 个母体在本地计算，目标为导出 80 个结构。

```bash
bash generate.sh --setup  # 安装依赖并下载权重
COMPUTE_BACKEND=local bash generate.sh --search --r4-panel 80
# 全库搜索需另备开发包，在线选择需加 --live
```

详见[运行指南](docs/usage.md)与[搜索配置](SEARCH.md)。

## Documentation & Structure

- [编辑规则与筛选条件](docs/methods.md)
- [复现范围](docs/usage.md#复现范围) · [三折验证与消融实验](scripts/REPRODUCTION.md)
- [智能体与物理计算](runtime/src/)
- [输入结构](input.json) · [评估汇总](result.json) · [候选明细](candidates_summary.csv)
- [弛豫、相图与拓扑评估记录](evidence/)
- [报告数据](data/) · [导出与验证脚本](scripts/)

## References

- [CrystalFormer](https://arxiv.org/abs/2403.15734) · [MatLLMSearch](https://arxiv.org/abs/2502.20933)（[代码](https://github.com/JingruG/MatLLMSearch)）
- [CHGNet](https://pypi.org/project/chgnet/0.4.2/) · [Materials Project 相图](https://figshare.com/ndownloader/files/48241624) · [DC-XB / XBERT](https://github.com/haosheng-21/DC-XB-model)
- [评估资源](https://www.kaggle.com/datasets/quantllm/mindnone-matgen/versions/5) · [新颖性参考库](https://drive.google.com/file/d/14e5p3EoKzOHqw7hKy8oDsaGPK6gwhnLV/view?usp=sharing)

## License

源码采用 [MIT License](LICENSE)。第三方许可见 [KaTeX](assets/vendor/katex/LICENSE)、[Lora](assets/vendor/fonts/OFL-Lora.txt) 和 [Poppins](assets/vendor/fonts/OFL-Poppins.txt)。
[外部数据、权重与代码](runtime/resources/manifest.json)遵循各自的许可条款。
