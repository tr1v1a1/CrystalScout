# CrystalScout 运行指南

以下命令从仓库根目录执行。用 `bash generate.sh --help` 查看完整命令，或用 `bash generate.sh --verify` 离线核验[项目说明](../README.md#results)和[交互报告](../report.html)中的主实验计数。

### 复现范围

| 任务 | 所需资源 | 是否需要模型权重 | 是否需要在线 API | 当前公开复现程度 |
|---|---|---|---|---|
| 交付核验（Artifact Verification） | 仓库文件、Python 3.11+ | 否 | 否 | 可逐条核对主实验 1,000 个候选及对应 CIF。[三折与全库消融](../scripts/REPRODUCTION.md#只读核验随包结果)仅核验公开计数和已发布标记 |
| 报告复现（Report Reproduction） | 浏览器和随仓数据。重新导出补充测量另需 pymatgen | 否 | 否 | 可离线查看四页报告、下载结构和重建补充测量。重建六组原始曲线还需各组运行记录 |
| 重新执行流程（Workflow Re-execution） | Git 检出、科学环境、公开资源和算力。全库模式另需开发数据 | 是 | 固定面板无需，在线规划与复核需要 | 可在内置的 399 个可编辑母体上启动新计算。[全库数据](#开发数据依赖)未随仓分发 |
| 精确复现历史实验（Exact Historical Reproduction） | 原始运行记录、历史划分、模型与环境、在线决策和缓存状态 | 重新计算时需要 | 重跑在线策略需要 | 公开材料不足以逐步重放所有实验或复现耗时 |

表中的在线 API 指语言模型服务。下载科学资源需要网络。默认计算后端为 Colab CPU，可能消耗配额。资源就绪后选择本地后端，可在无网络条件下运行固定面板。

## 选择任务

| 任务 | 命令 | 数据和费用 |
|---|---|---|
| 核对千条 MP 盲评 | `--verify` | 仅读本地交付数据 |
| 测试物理计算 | `--smoke-test` | 自带种子，实际弛豫和终评 2 个结构，不调用语言模型 |
| 准备全库 | `--prepare` | 另需 4 个开发文件，建索引。加 `--check` 只检查 |
| 全库搜索 | `--search` | 1,879 个可编辑母体，默认目标 150 条，不调用语言模型 |
| 按目标搜索 | `--search --goal "终态必须含 Bi"` | 默认全库目标模式最多派工 160 次。复用已验证配方，显式 `--live` 才允许付费调用 |
| 固定面板 | `--search --r4-panel 1000` | 固定双路由使用预选母体。显式 `--live` 才允许模型复核高能尾部 |
| 从种子生成 | `--run`、`--resume DIR` | 默认 400 个种子，可替换种子和参考库，默认用付费模型排序，也可选择本地排序。续跑也可用于试跑，不能用于全库搜索 |
| 重新计分 | `--evaluate [FILE]` | 已有坐标，重新弛豫、算凸包及分类，无需开发包 |

## 开发数据依赖

`DEVELOPMENT_DIR` 指向开发数据目录，缺省为科学资源目录下的 `development/`。`--setup` 和 `--setup-resources` 均不提供这四个开发文件。公开新颖性参考库含 5,000 条记录，不能直接用作开发包。

| 使用方式 | 所需的开发数据 | 其他条件 |
|---|---|---|
| `--verify`、打开报告、按公开计数核对三折与消融 | 无 | 全部可离线完成。两个研究审计脚本另需 Python 项目依赖 |
| `--search --r4-panel 80`、`200` 或 `1000` | 无 | 使用仓库内 400 个母体中的 399 个可编辑母体。固定策略无需目标配方，只有 `--live` 启用在线复核 |
| `--search --goal "..." --panel-pilot` | 无 | 同一内置面板。离线运行需要匹配当前目标、模式及代码版本的配方 |
| `--search`、`--search --mp-blind`、未排序的全库 `--goal` | `development.json` | 每次重建几何索引，不需要先运行 `--prepare`。未开启 `--live` 的目标搜索仍需有效配方 |
| `--prepare`、`--prepare --check`、`--prepare --ranked`、`--goal "..." --ranked` 和重新执行三折或消融 | `development.json`、`anonymous.json`、`phases.jsonl`、`proxy.json` | 见[文件用途与索引准备](../SEARCH.md#准备资源和索引)。历史排序另需与索引匹配的双晶胞排序缓存 |
| `--search --goal "..." --inspect` | 无 | 只检查配方缓存。需要科学依赖和 Git 版本，所选计算后端仍可能联网 |
| `--run`、`--resume`、`--smoke-test`、`--evaluate` | 无 | 生成、续跑和重评有各自的输入或运行目录要求。生成默认用在线模型，试跑与重评无需模型服务 |

[全库几何入口](../runtime/src/memory/library.py)要求 `development.json` 是含 2,320 个条目的对象。每个键须等于记录的 `mbid`，`structure` 为有序晶体结构，编号须与 813 条留出记录互斥。预选面板只读取 [rep7_seeds.csv](../runtime/data/stage_a/rep7_seeds.csv) 的 `mbid` 与 `structure` 列。两种入口均会检查划分。仓库不含可直接复用的用户目标配方。

实际搜索、生成或重评需要科学环境、模型权重和算力。先下载资源，选择本地后端并关闭在线模型调用，才能断网执行。使用默认 Colab 后端时，即使不调用语言模型，也会访问网络并可能消耗计算配额。

## 计算配置

```bash
bash generate.sh --DEVICE setup               # 交互设置，回车保留当前值
bash generate.sh --DEVICE setup --backend colab --runtime cpu --fallback none --sessions 1 --device auto --workers auto
bash generate.sh --DEVICE setup --show
bash generate.sh --DEVICE setup --test
# 仅本次覆盖
MAX_WORKERS=1 bash generate.sh --smoke-test
# 将环境变量持久化
DEVELOPMENT_DIR="$HOME/crystal-data/development" bash generate.sh --DEVICE setup --from-env
```

`--device setup`、`--setup-device` 也可使用。配置保存在仓库根目录的 `.device.env`，权限 0600，Git 忽略。非空环境变量优先于文件，之后才用默认值。`--from-env` 仅更新受支持的设置，直接参数优先写入。只传直接参数时保留其余已存设置。路径按调用时的工作目录转为绝对路径。传空字符串可清空可选路径。用 `bash generate.sh --DEVICE setup --clear` 只删除设备配置，不影响 API 设置和运行结果。

| 参数 | 环境变量 | 含义 |
|---|---|---|
| `--backend` | `COMPUTE_BACKEND` | 默认 `colab`，也支持 `local` |
| `--runtime` | `COLAB_RUNTIME` | 默认 `cpu`。可选 `cpu-high-mem`、`t4`、`l4`、`g4`、`a100`、`h100`，受账号权限和实时配额限制 |
| `--fallback` | `COLAB_FALLBACK` | 默认 `none`。仅在明确拒绝分配时，按逗号分隔的顺序尝试备选机型，例如 `l4,cpu-high-mem`。机型不能重复 |
| `--sessions` | `COLAB_SESSIONS` | 正整数，默认 `1`。仅 Colab 的 `--evaluate` 支持按组成分片并行 |
| `--device` | `DEVICE` | 默认 `auto`。GPU 机型优先使用 CUDA，也可用 `cpu` 只借用宿主机。显式 `cuda` 要求主机型和全部备选机型均有 GPU。全库准备与搜索仅用 CPU |
| `--workers` | `MAX_WORKERS` | `auto` 或正整数。仅下调物理进程上限，受可用 CPU 数、内存和任务本身并发数约束 |
| `--python` | `LOCAL_PYTHON` | 本地科学解释器，默认仓库 `.venv/bin/python`，没有时使用当前 Python |
| `--resource-dir` | `RESOURCE_DIR` | 已安装的公开科学资源根目录，默认 `runtime/resources` |
| `--development-dir` | `DEVELOPMENT_DIR` | 开发包路径，默认科学资源目录下的 `development/` |
| `--cache-dir` | `SEARCH_CACHE_DIR` | 索引、可选排序和配方目录，默认 `.search-cache/`，可沿用已有缓存 |

`--DEVICE setup --test` 检查配置及显式指定的数据目录。如果设置了 `DEVELOPMENT_DIR`，该检查会要求四个文件齐全。只有 `development.json` 时，默认全库搜索的数据要求已满足，但完整目录检查会报缺少文件。Colab 只调 `colab usage` 查询账号与余额，不验证高内存配额或实例内的依赖。本地检查解释器、主要包和文件是否存在，显式 CUDA 另查可用性。要验权重和资源内容，运行 `--check-env`，在 Colab 后端这会开机。`--API setup --test` 会向模型服务发出真实请求。

## Colab 运行与回收

默认路由 `COMPUTE_BACKEND=colab` 覆盖 `--check-env`、`--smoke-test`、`--evaluate`、`--run`、`--resume`、`--prepare` 和 `--search`。本机需要 Python 3.11+、有提交记录的 Git 工作区、已登录的 `colab` CLI。帮助、`--verify`、安装、API 配置和单元测试留在本机。连接或计算失败时不会自动切换到本地计算。

```bash
colab sessions
bash generate.sh --verify
# 可单独检查环境。试跑本身已经包含相同的检查。
COMPUTE_BACKEND=colab bash generate.sh --check-env
bash generate.sh --smoke-test --run-dir runs/crystal-smoke
bash generate.sh --evaluate runs/crystal-smoke/input.json
# 仅对已建立的生成运行目录续跑
bash generate.sh --resume runs/crystal-smoke
```

默认只申请一个普通 CPU 实例。下面的第一条命令保存可选配置，不申请实例。第二条命令会按实际使用量消耗 Colab 配额。第三条命令恢复计算默认值，保留资源目录等路径设置。

```bash
bash generate.sh --DEVICE setup --backend colab --runtime a100 --fallback l4,cpu-high-mem --device auto --sessions 2
bash generate.sh --evaluate input.json
bash generate.sh --DEVICE setup --backend colab --runtime cpu --fallback none --device auto --sessions 1 --workers auto
```

每台实例独立选择机型。上例中 A100 明确被拒后，先核验释放，再尝试 L4，最后才尝试高内存 CPU。申请超时、登录失败、传输失败、计算错误或无法确认释放时停止，避免重复计算或产生额外费用。GPU 实例即使用 `DEVICE=cpu` 也按所申请的机型消耗配额。`--prepare` 和 `--search` 使用固定的 CPU 评分流程，`auto` 保持 CPU，显式 `cuda` 在申请前报错。需要同一硬件条件的实验应关闭回退。

多实例重评把元素计数相同的结构分在一起，并保留组内输入顺序。终态检查要求组成不变，严格去重也只比较相同组成，因此同一候选的所有潜在重复项都在同一实例上判定。实例数最多为组数，只有一组或遇到无序、非标准占据时沿用单实例。每台的物理进程上限仍由 `--workers` 控制。全部分片成功后才在 `evaluation_merged/` 写入原输入和按原编号合并的 `target_report.json`、`investment_report.json`。各分片的原始报告、结构和日志保存在对应的 `shards/<会话名>/evaluation_*/` 和 `runs/colab/<会话名>/`。生成、续跑、全库搜索与准备以及环境检查始终使用一个会话，避免分割配额、缓存或检查点状态。

脚本通过 CLI 分块上传工作区中已纳入 Git 的运行时代码、固定数据、必要脚本及所选外部输入。若本机有完整资源，先按原清单核验再上传其中 20 个文件。约 210 MiB 的相图优先由实例从公开源下载，失败时改由本机上传已核验的副本。无本机资源时由实例下载全部资源。可先用 `python3 scripts/setup_resources.py --link-from /path/to/resources` 复用已有目录，或设置 `RESOURCE_DIR`。实例使用 uv 创建 Python 3.12 环境，根据实际设备选择 CPU 版 PyTorch 或使用 `uv pip install --torch-backend auto` 安装适配驱动的版本，CUDA 路径先执行一次显存分配检查，再验证 21 个文件和 CHGNet 权重。每次释放后不保留实例环境。全量相图重评需要较多内存，有相应权限时可设 `COLAB_RUNTIME=cpu-high-mem` 申请高内存 CPU 实例。

- **数据与权限**　离线搜索指不调用语言模型，仍需联网传输和准备实例。只使用允许上传的输入。全库任务上传所需开发文件与 `SEARCH_CACHE_DIR` 中的索引、排序和配方，完成后同步缓存。恢复任务会重新上传指定运行目录和合同中的输入，请保留原路径并使用专用目录。不会打包仓库的 `.git`、`.venv`、`.device.env` 或 `.api.env`。LLM 选号、对应续跑以及显式 `--live` 需要将三个 API 设置单独传给临时实例，读入后删除临时文件。它们可能产生服务费用。
- **输出**　默认写入 `runs/topo-<随机编号>/`，生成和全库搜索也可指定新的 `--run-dir`。重评保留内部 `evaluation_*/` 目录及原有报告格式。每次任务的 `runs/colab/<会话名>/` 保存 CLI 日志、任务日志、`runtime.json` 与总耗时。成功下载后先校验压缩包，再发布运行目录。续跑时原目录留在日志目录的 `previous/`。
- **异常处理**　计算返回非零时也尝试回收日志和已有检查点。每次申请使用独立的临时 `--config`。退出时按名执行 `stop -s <会话名>`，并通过服务端 `sessions` 复查该名称和实例端点均已消失，其他作业可继续运行。若宿主机被强制关机、进程被强杀或网络中断，可能无法收回最新结果或确认释放。恢复连接后检查 `colab sessions`，临时配置丢失时，核对本次 `colab.log` 中的实例端点，确认归属后仅按该端点停止并复查。
- **本地轻量操作**　已有本地科学环境时可用 `COMPUTE_BACKEND=local LOCAL_PYTHON=/path/to/python bash generate.sh --check-env` 检查本机安装，也可这样查询 `--search --goal "$goal" --inspect`。当前服务器的重计算统一走 Colab。直接调用研究用的消融与分折脚本仍在调用端执行，只在算力实例中运行。

## 本地安装科学环境与资源

`bash generate.sh --setup` 创建或复用仓库内的 `.venv`，安装依赖，从三个无需密钥的公开源下载科学资源，并检查安装。资源包括公开 V5 评估代码 `matllmsearch_evaluator`、拓扑分类代码 `xbert_topology_screening`、上游参考库、MP 相图与模型权重。脚本按[资源清单](../runtime/resources/manifest.json)核对 21 个上游文件的完整性，跳过已匹配的文件。

`requirements.txt` 固定 Python 包 `chgnet==0.4.2`。[弛豫模块](../runtime/src/physics/relaxation.py)加载该包自带的 CHGNet 0.3.0（MPtrj）预训练权重，包内路径为 `pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar`。`--check-env` 依据资源清单核对权重文件。

- **解释器选择**　`generate.sh` 依次选用显式指定的 `PYTHON_BIN`、仓库内可执行的 `.venv/bin/python` 和 `python3`。建议使用 Python 3.11 或 3.12。首次创建环境时，若未显式指定版本且系统解释器不匹配，安装脚本可用 `uv` 选择 3.12。
- **PyTorch 安装**　Linux 新环境默认从 PyTorch 官方 CPU 源安装。需要 CUDA 12.8 时运行 `bash generate.sh --setup --cuda`。也可设置 `TORCH_INDEX_URL` 选择其他 PyTorch 轮子源，该变量优先于 `--cuda`。macOS 默认使用标准软件源。只安装依赖时运行 `bash scripts/setup_env.sh`，同样支持上述选项。
- **安装排错**　无 `uv` 时需已有 Python 3.11 或更高版本及 `venv`。Linux 缺少 `venv` 时，可安装对应版本的 `python3-venv` 或使用 `uv`。若安装失败后留下 Python 3.13 的 `.venv`，先将其移至备份目录，再用推荐版本重跑安装。
- **已有科学环境**　可用 `bash generate.sh --setup-resources` 单独补齐资源。运行时用 `LOCAL_PYTHON` 指定 Python 可执行文件的绝对路径，用 `RESOURCE_DIR` 指向已安装且通过校验的资源目录。用 `bash generate.sh --check-env` 检查依赖、设备与资源。
- **本地设备选择**　科学计算默认使用可用的 CUDA，macOS 或无 CUDA 时使用 CPU。可用 `DEVICE=cpu` 或 `DEVICE=cuda` 显式选择。GPU 模式需安装驱动及支持该设备的 PyTorch。

## 全库搜索与开放目标

无参数运行 `bash generate.sh` 只显示帮助。`bash generate.sh --verify` 离线核对千条 MP 盲评的 866 / 832 / 438 三项计数。默认全库搜索仅需另备 [`development.json`](../SEARCH.md)。显式准备或检查历史索引、使用历史排序及重新执行研究实验需要完整开发包。

```sh
export DEVELOPMENT_DIR="$HOME/crystal-data/development"
export SEARCH_CACHE_DIR="$PWD/.search-cache"
bash generate.sh --search --help
```

5,000 条参考结构中有 813 条留出记录。其余 4,187 条开发记录中有 2,320 条位于元素域内，索引覆盖这 2,320 条，其中 1,879 条可编辑。下面两档均无需语言模型，选一档运行。

```sh
# 默认目标为 150 个有效导出
bash generate.sh --search --target-exports 150 --run-dir runs/library-150
# 千条预算
bash generate.sh --search --target-exports 1000 --run-dir runs/library-1000
```

[全库六组消融](../SEARCH.md#全库千条受控消融)交叉比较混合编辑与单点替位、开启与关闭拓扑预筛，另设随机挑选和早期物理配置两组对照。文档列出首波验证、单独补跑和六组合并审计的命令。

按自然语言指定目标时，先用 `--inspect` 检查初始配方的缓存。命中后去掉该选项即可在无语言模型调用的条件下搜索。检查缓存不派工，但仍可能连接所选计算后端。若要启用双视角排序，先运行 `bash generate.sh --prepare --ranked`，再为 `--prepare --check` 和所有目标命令加上 `--ranked`。

```sh
goal='从含 Sb 的母体出发，终态必须含 Bi 且中心对称。'
bash generate.sh --search --goal "$goal" --inspect
bash generate.sh --search --goal "$goal" --run-dir runs/goal-offline
```

缺少有效配方时，未开启在线调用的目标搜索会停止。仅在接受在线费用后，配置 HTTPS 服务并使用 `--goal "$goal" --live`。强制重新编译时加 `--refresh`。生成和搜索命令中，只有在线目标规划、在线固定面板复核、语言模型选择编辑动作及其对应续跑会读取 `.api.env`。配置命令另见下文。

在运行目录的 `contract.json` 中核对 `user_goal` 原文、初始策略与冻结的 `final_goal`。上例中的 Sb 仅约束母体，Bi 和中心对称性才是终态要求。在 `finals.json` 查看逐条重判结果，在 `summary.json` 查看实际导出数和命中数。详见[搜索与终态条件](../SEARCH.md#核对搜索策略与终态条件)。

### 默认盲评与小面板

默认搜索与 `--mp-blind` 仅用开发包的 `development.json` 重建几何索引，搜索期间不访问历史标签和新颖性参考。`--goal` 默认支持六项规划工具及局部替位与扩胞的联合调度，`--decision-tools` 保留为显式选项。对仓库内 400 个预选母体开展小规模目标搜索时加 `--panel-pilot`，无需额外开发文件。该选项限制为两波，每波至多 40 次派工，全程至多 8 次模型请求。各模式的配方缓存独立，未指定 `--live` 时不会调用语言模型。详见[模式与工具参数](../SEARCH.md#纯-mp-盲评与决策工具)。

### 千条盲评数据与固定面板

仅核对公开基线时运行 `bash generate.sh --verify`，无需安装科学资源或配置凭据。用 `python3 -B -m unittest discover -s scripts -p 'test_blind_data.py'` 检查[候选数据](../data/baseline_v3.js)、[末态 CIF](../data/blind_cifs.js)、六条累计曲线、逐席选择和会话用量。

已安装项目 Python 依赖时，用 `python -B -m unittest discover -s scripts -p 'test_*.py'` 运行完整测试。测试使用本地样本，无需额外安装外部相图和权重。[三折与消融核验](../scripts/REPRODUCTION.md#只读核验随包结果)可直接读取公开数据。

[补充测量](../data/blind-data.js)由保存的 V5 结果、逐结构诊断和弛豫末态生成。`final_filling` 直接取自[候选记录](../evidence/experiments/candidate_audit.json)的 `final_filling.status`，网页导出的 CSV 也包含此字段。在具有 pymatgen 的科学环境中运行 `python3 -B scripts/export_report_views.py --output measurements.js` 可另存一份。省略 `--output` 将重写 `data/blind-data.js`。该命令按 6 Å 邻域内的周期镜像建立邻接图，统计连通性与每原子体积，不调用能量模型。连通性只描述这一截断半径下的图，不能直接判定化学键或周期维度。

若持有原始实验记录，可分别传入高能尾部连续会话复核、受控对照与宏观规划的运行目录，另选一个空目录保存导出结果。核对公开基线无需这些目录。

```bash
python3 scripts/export_blind_report.py --full "$FULL_RUN" --attribution "$CONTROL_RUNS" --astra "$PLANNER_RUN" --output "$EXPORT_DIR"
```

导出器从六组记录逐行重建曲线，核对输入、弛豫末态、原胞与惯用胞分类和 CIF。有 5 个严格命中的惯用胞非平庸概率与高置信候选筛选表相差小于 10⁻⁷，分类及 0.80 阈值判定均一致。展示值取原胞与惯用胞分类表。

固定双路由混合基线使用 `bash generate.sh --search --r4-panel 1000 --run-dir runs/panel-fixed`。目标也可设为 80 或 200。仅在接受模型费用后另选新目录，显式增加 `--live` 启用高能尾部连续会话复核。`--r4-panel` 与 `--goal`、`--panel-pilot` 互斥。两种配置都执行真实物理计算，结果会受硬件、缓存及在线选择影响。详见[复核范围与预算](../SEARCH.md#固定双路由与高能尾部复核)。

## 生成、输出与断点恢复

`--smoke-test` 使用确定性规则选择动作，实际生成并终评两个结构。`--run` 默认用语言模型选择编辑动作，需配置下文的 API。请把生成参数写在相应模式之后。

```sh
bash generate.sh --smoke-test --run-dir runs/crystal-smoke
bash generate.sh --run --run-dir runs/crystal-live
```

`--run-dir` 指定新运行目录，`OUTPUT_DIR` 设置默认父目录。本地模式的新实验默认写入 `runs/stage_a_YYYYmmdd_HHMMSS/input.json`。物理结算完成后，脚本打印坐标文件路径和评估计数。与[盲评输入](../input.json)一样，输出是按生成顺序排列的 JSON 数组，每项采用 `pymatgen.core.structure.Structure.as_dict()` 格式。

`--run` 和 `--search` 均不使用带隙分类器，`--no-gap-model` 仅用于兼容已有命令。续跑只接受记录为 MP 盲评且未用带隙模型的生成断点。以下示例采用确定性调度，不调用语言模型。若选用 Colab 后端，物理计算仍消耗算力配额。

```bash
bash generate.sh --run --selector utility --seed 101 --target-exports 500 --no-gap-model
```

可在新建 `--run` 时指定 `--selector llm|utility|random`。默认 `llm` 保持原有请求流程。另两种不读取模型凭据，仍会执行完整物理计算。三者使用相同的可见菜单及派工规则。`utility` 依次取菜单前项，默认菜单在各编辑类型内按效用排序后轮转。`random` 在同一菜单中均匀无放回抽取。一次可派多个动作，后续菜单随物理反馈变化。

`--seed 101` 对母体顺序做可复现的洗牌，随机选择动作还按种子、批次和决策编号独立抽样。省略时保持原母体顺序，随机选择动作用种子 0。该参数不控制远端模型采样。`--token-limit N` 可下调原有的 800 万 Token 上限，最少 16,384，包含待结算请求的预留。续跑自动沿用原有选择、种子和预算。

运行中断后，使用原运行目录，例如 `bash generate.sh --resume runs/crystal-live`。程序核对服务配置与输入的一致性，从最后一次已提交的外层批次继续。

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

```bash
bash generate.sh --API setup                 # 交互设置，回车保留已有值
bash generate.sh --API setup --effort low    # 更新已保存的推理档位
bash generate.sh --API setup --show          # 查看脱敏后的生效值与来源
bash generate.sh --API setup --from-env      # 从环境导入
bash generate.sh --API setup --test          # 发出一次可能计费的请求
```

`--API setup` 和 `--DEVICE setup` 都支持 `--help`、`--show`、`--from-env`、`--test`、`--clear`。命令行保留小写入口和 `--setup-api`、`--setup-device` 别名。`--show` 和 `--clear` 单独使用，后者仅删除对应配置文件。单独 `--test` 不写配置，和写入选项合用时先保存再测试。设备测试不开机。两个文件分别为 `.api.env` 和 `.device.env`，权限均为 `0600`，Git 忽略。

在线调用需要 `API_BASE_URL`（如 `https://host/v1`）、`MODEL`、`API_KEY`。可选 `REASONING_EFFORT` 支持 `default`、`none`、`minimal`、`low`、`medium`、`high`、`xhigh`，忽略大小写，保存为小写。非空环境变量覆盖文件，旧文件缺项或空值回落到 `default`。用 `--from-env` 时，未设置该变量也保存 `default`。显式 `--effort` 优先写入。密钥可在交互提示中输入，避免留在终端历史。

| 档位 | 发送的请求 |
|---|---|
| `default` | 省略整个 `reasoning` 字段，由服务端决定 |
| 其余六档，包括 `none` | 发送 `{"reasoning":{"effort":"low"}}` 一类的显式设置，具体支持范围由模型决定 |

本机和 Colab 的在线 `--run`、`--resume`、`--search --goal ... --live`、`--search --r4-panel 1000 --live` 及配置探测使用同一推理配置规则。离线选项不加载 API 配置。断点将服务地址、模型和推理设置一并校验。续跑此前固定为 `medium` 的在线任务时，使用原服务和模型并执行 `REASONING_EFFORT=medium bash generate.sh --resume DIR`。该命令只覆盖本次运行。

目标规划与固定面板复核均使用 Responses 函数调用，前者公开六项工具，后者只接受 `submit_wave_selection`。前者默认最多 12 次请求，固定面板复核的上限为 60 次请求和 90,000 个未缓存输入 token。实际调用取决于可用候选和服务返回的用量。

以下动作编号和请求预算适用于 `--run` 生成模式。配置命令中的 `--test` 会单独发起在线请求。

1. 服务须支持 Bearer 鉴权及 `POST <API_BASE_URL>/responses`。基础地址中省略 `/responses` 后缀。仅提供 `/chat/completions` 的服务无法直接接入。
2. 正式请求使用严格的 `text.format` / `json_schema`、`store=false` 和 `max_output_tokens=8192`。推理档位按上表处理。
3. 响应须为 HTTP 200 且 `status="completed"`。`output` 文本须给出合法、不重复的动作编号，返回的模型名须与配置匹配（允许日期后缀）。`usage` 中的 `input_tokens`、`output_tokens` 和 `total_tokens` 须为非负整数，前两项之和须等于第三项。
4. `bash generate.sh --API setup --test` 发起轻量探测，使用 `max_output_tokens=1024`，跳过 `usage` 加和检查。正式运行按上述完整协议验证响应。

## 物理边界、预算与并发

- **搜索范围**　62 元素域排除 Cr、Mn 及 Ce–Yb 中的 12 种镧系元素。物理预筛、每个匿名骨架最多 5 个结构的限制以及运行预算都会影响产量，小种子集可能达不到目标。若候选全部被物理预筛淘汰，程序以非零状态退出，运行目录的 `result.json` 记录实际生成数和停止原因。
- **生成预算**　`--run` 默认上限为 36,000 秒（10 小时）、900 次排序请求和 800 万 tokens。
- **物理计算资源**　本地搜索通过常驻进程池复用弛豫和拓扑模型。`--search` 最多使用 7 个物理进程，种子生成按运行设置请求 4 或 7 个。`MAX_WORKERS` 可下调上限。Colab 另按可用 CPU 与内存限制并发数，每 5 GiB 允许一个进程，至少一个。单进程初始化上限为 180 秒，单个物理任务上限为 150 秒。结算时的末态磁矩复核固定使用 CPU。全量 MP 相图重评建议预留至少 12 GB 可用内存，实际需求取决于参考库与结构规模。

## 复核候选

`bash generate.sh --evaluate input.json` 对指定坐标重新运行公开 V5 和项目拓扑评估。[V5 原始输出](../evidence/relaxation/results.json)保留上游评估器结果。[逐结构明细](../candidates_summary.csv)可按编号关联[末态 CIF](../data/blind_cifs.js)、[原胞与惯用胞分类](../evidence/topology/dual_cells.json)和[逐结构物理检查](../evidence/experiments/candidate_audit.json)。

[物理汇总](../evidence/experiments/physics.json)提供联合凸包、末态低磁矩与能量上移敏感性检查（+24.51 meV/atom）的逐层计数。[方法与计数口径](methods.md)说明筛选阈值、物理解释边界和复算范围。
