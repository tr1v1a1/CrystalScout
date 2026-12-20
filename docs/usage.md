# 运行指南

以下命令从仓库根目录执行。完整命令列表见 `bash generate.sh --help`。核验已发布的结构与计数只需运行 `bash generate.sh --verify`。

## 安装科学环境与资源

`bash generate.sh --setup` 创建或复用仓库内的 `.venv`，安装依赖，从三个无需密钥的公开源下载科学资源，并检查安装。资源包括公开 V5 评估代码 `matllmsearch_evaluator`、拓扑分类代码 `xbert_topology_screening`、上游参考库、MP 相图与模型权重。脚本按[资源清单](../runtime/resources/manifest.json)核对 21 个文件的 SHA-256，跳过已匹配的文件。

- **解释器选择**：推荐 Python 3.11 或 3.12。已安装 `uv` 时，若系统 `python3` 为 3.11 或 3.12，安装脚本优先使用它，否则由 `uv` 选择 3.12。可用 `PYTHON_BIN` 显式指定安装用的解释器。
- **安装排错**：无 `uv` 时需已有 Python 3.11 或更高版本及 `venv`。Linux 缺少 `venv` 时，可安装对应版本的 `python3-venv` 或使用 `uv`。若安装失败后留下 Python 3.13 的 `.venv`，先将其移至备份目录，再用推荐版本重跑安装。
- **已有科学环境**：可用 `bash generate.sh --setup-resources` 单独补齐资源。运行时用 `C4_PYTHON` 指定 Python 可执行文件的绝对路径，用 `C4_RESOURCE_ROOT` 指向已安装且哈希匹配的资源目录。用 `bash generate.sh --check-env` 检查依赖、设备与资源。
- **设备选择**：科学计算默认使用可用的 CUDA，macOS 或无 CUDA 时使用 CPU。可用 `DEVICE=cpu` 或 `DEVICE=cuda` 显式选择。GPU 模式需安装驱动及支持该设备的 PyTorch。

## 生成、输出与断点恢复

安装环境与资源后，`--smoke-test` 使用确定性规则选择动作编号，离线生成并终评两个结构。`--run` 启动正式生成，需配置下文的 API。无参数执行 `bash generate.sh` 时，服务地址、模型标识和凭据齐全才开始正式生成，配置不全时显示归档位置与用法后正常退出。

```sh
bash generate.sh --smoke-test --run-dir /tmp/crystal-smoke
bash generate.sh --run --run-dir /tmp/crystal-live
```

`--run-dir` 指定新运行目录，`OUTPUT_DIR` 设置默认父目录。新实验默认写入 `runs/stage_a_YYYYmmdd_HHMMSS/input.json`。物理结算完成后，脚本打印坐标文件路径和评估计数。与[归档坐标](../input.json)一样，输出是按生成顺序排列的 JSON 数组，每项采用 `pymatgen.core.structure.Structure.as_dict()` 格式。

运行中断后，使用原运行目录，例如 `bash generate.sh --resume /tmp/crystal-live`。程序核对服务配置与输入的一致性，从最后一次已提交的外层批次继续。

## 参数与外部输入

命令行参数优先于对应的环境变量。

| 参数 | 环境变量 | 用途与默认值 |
| --- | --- | --- |
| `--seeds PATH` | `SEED_PATH` | 默认使用包内 400 个种子。外部 CSV 须含 `structure` 列，可附 `mbid` 或 `id` 及 `e_hull_distance`。JSON 支持结构数组、带 `id` 和 `structure` 的记录数组，以及含 `seeds` 数组的对象。 |
| `--reference PATH` | `DATASET_PATH` | 生成、离线试跑和重评共用的新颖性参考库，默认含 5,000 条结构。接受含 `structure` 列的 CSV 或结构 JSON 数组。参考 CSV 以 `mbid` 为匹配标识，缺失时用行号。 |
| `--target-exports N` | `TARGET_EXPORTS` | 正式生成的目标有效结构数，默认 1,000。离线试跑固定为 2。 |
| `--output PATH` | `OUTPUT_JSON` | 将结算后的坐标另存一份至指定的新文件路径。 |

```sh
bash generate.sh --run --seeds seeds.json --reference reference.csv --target-exports 20 --output generated.json
```

外部种子须为 62 元素域内的三维周期有序结构，且至少有一个可替位轨道。加载时会报告可用数。CSV 的单字段长度上限为 131,072 字符，超大晶胞序列化后若超过上限，请使用结构 JSON 数组。使用外部参考库时，程序仍核验全部 21 个科学资源。替换参考库仅影响新颖性判定，热力学凸包仍使用 154,718 条 MP 参考相。

## API 配置与 Responses 协议

`bash generate.sh --API setup`（别名 `--setup-api`）将交互式配置保存到本地 `.api.env`，权限为 `0600`，已列入 `.gitignore`。支持 `--show`、`--test`、`--clear` 和 `--from-env`。也可直接设置 `API_BASE_URL`（服务基础地址，如 `https://host/v1`）、`MODEL`（模型标识）和 `API_KEY`（凭据）。环境变量优先于本地文件。

1. 服务须支持 Bearer 鉴权及 `POST <API_BASE_URL>/responses`。基础地址中省略 `/responses` 后缀。仅提供 `/chat/completions` 的服务无法直接接入。
2. 正式请求使用严格的 `text.format` / `json_schema`、`reasoning.effort="medium"`、`store=false` 和 `max_output_tokens=8192`。
3. 响应须为 HTTP 200 且 `status="completed"`。`output` 文本须给出合法、不重复的动作编号，返回的模型名须与配置匹配（允许日期后缀）。`usage` 中的 `input_tokens`、`output_tokens` 和 `total_tokens` 须为非负整数，前两项之和须等于第三项。
4. `bash generate.sh --API setup --test` 发起轻量探测，使用 `max_output_tokens=1024`，跳过 `usage` 加和检查。正式运行按上述完整协议验证响应。

## 物理边界、预算与并发

- **搜索范围**：62 元素域排除 Cr、Mn 及 Ce–Yb 中的 12 种镧系元素。物理预筛、每个匿名骨架最多 5 个结构的限制以及运行预算都会影响产量，小种子集可能达不到目标。若候选全部被物理预筛淘汰，程序以非零状态退出，运行目录的 `result.json` 记录实际生成数和停止原因。
- **预算与归档耗时**：默认上限为 36,000 秒（10 小时）、900 次排序请求和 800 万 tokens。归档运行使用 8 路并行排序，实际发起 482 次请求、消耗 565,003 tokens，35.3 分钟墙钟时间包含 589.15 秒终评。
- **物理计算资源**：搜索期通过 `Popen` 启动 4 个独立常驻物理进程，每个进程各自加载弛豫模型、拓扑模型和参考库。并发数不会随显存自动下调。单进程初始化上限为 180 秒，单个物理任务上限为 150 秒。结算时的末态磁矩复核固定使用 CPU。全量 MP 相图重评建议预留至少 12 GB 可用内存，实际需求取决于参考库与结构规模。

## 复核候选

`bash generate.sh --evaluate input.json` 对指定坐标重新运行公开 V5 和项目拓扑评估。[V5 原始输出](../evidence/relaxation/results.json)保留上游评估器结果。[逐结构明细](../candidates_summary.csv)可按编号关联[末态 CIF](../evidence/relaxation/final_cifs/)、[原胞与惯用胞分类](../evidence/topology/dual_cells.json)和[逐结构物理检查](../evidence/experiments/rep10_candidate_audit.json)。

[物理汇总](../evidence/experiments/rep10_physics.json)提供联合凸包、末态低磁矩与能量上移敏感性检查（+24.5 meV/atom）的逐层计数。[方法与计数口径](methods.md)说明筛选阈值、物理解释边界和复算范围。
