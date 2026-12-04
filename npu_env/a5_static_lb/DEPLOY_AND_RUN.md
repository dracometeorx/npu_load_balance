# 新 A5 服务器部署与 M1.2 / M1.3 测试运行指南

本文档用于在另一台 **Ascend A5 (`Ascend950PR_9579`)** 服务器上从 Docker 镜像开始完整复现与 `ascend-950pr` 一致的软件栈，并顺序执行待测的 **M1.2 (`GQA + Causal`)** 与 **M1.3 (`SWA ± Sink`)** 实机验证与性能剖析。

---

## 1. 目标环境基线（严格对齐以保证同口径对比）

| 组件 | 目标版本 / 路径 | 说明 |
| --- | --- | --- |
| **硬件** | `Ascend950PR_9579`（28 Cube / 56 Vector，128 GiB HBM） | 核频健康基准 `1650 MHz` |
| **OS / Python** | Ubuntu 24.04 x86-64（或 openEuler 24.03）/ **Python `3.11`** | 实测环境为 `Python 3.11.15` |
| **CANN** | **`9.1.0`**（`/usr/local/Ascend/cann-9.1.0`） | **保持 9.1.0 不升级** |
| **Driver / npu-smi** | `25.7.rc1`（或宿主机配套 A5 驱动） | 需支持 `Ascend950PR` |
| **PyTorch / torch-npu** | `torch==2.7.1+cpu` + **`torch-npu==2.7.1.post8`** | 容器内置栈（如需 post11 对比另建独立 venv） |
| **Triton / Triton-Ascend** | `triton==3.2.0` / **`triton-ascend==3.2.2`** | 已验证通过 `test_m11/12/13_cpu.py` |
| **Mojo 基线底座** | `XPU-Forces/mojo_opset` 分支 `hw/950-perf` (`ca28549eb`) | 原生 A5 `swa.py` 对照基线，不修改源码 |

---

## 2. 第一步：宿主机检查与 Docker Image 选择

先在**新服务器宿主机**上确认驱动与 NPU 卡状态，以及本地/私服已有的镜像：

```bash
npu-smi info
docker images | grep -E "triton|cann|ascend"
```

### 选镜像优先级（任选其一）

1. **方案 A（首选）：直接使用现成的 `Triton-Ascend Dev Container` 镜像**
   - 如果新服务器或内网镜像仓库已有与原容器同系列的 **`Triton-Ascend 3.2.2 + CANN 9.1.0 + torch-npu 2.7.1.post8 + Python 3.11`**（针对 `950 / A5`）镜像，直接 `docker pull` 该镜像即可（可免去手动装 `torch_npu` 与 `triton-ascend`）。
   - 上游命名规则参考 [triton-ascend/docker/OVERVIEW.md](https://github.com/triton-lang/triton-ascend/blob/main/docker/OVERVIEW.md)，格式通常类似：
     `3.2.2-cann9.1.0-torch_npu2.7.1.post8-<chip>-ubuntu24.04-py3.11`（注：公开 Quay 镜像目前主要覆盖 `910b` / `a3`，A5/`950` 镜像通常在内网/AscendHub 对应仓库中；若宿主机无现成 950 镜像请用方案 B）。

2. **方案 B（通用兜底）：从官方 / 内网 A5 `CANN 9.1.0` 基础镜像组装**
   - 选用携带 `CANN 9.1.0` + `Python 3.11`（Ubuntu 24.04 x86-64）的 `950` 基础镜像，启动容器后再补装 `torch`、`torch_npu==2.7.1.post8` 和 `triton-ascend==3.2.2`（见第 4 步）。

---

## 3. 第二步：启动 Docker 容器（`docker run`）

先在宿主机确认有哪些 `/dev/davinci*` 设备节点，然后挂载全部 Ascend 设备与宿主机驱动启动容器。

> 如需运行 CANN `msprof` / `Occupancy` PMU 硬件剖析，建议保留 `--privileged` 与 `--cap-add=SYS_PTRACE`、`--security-opt seccomp=unconfined`。

```bash
# 1. 在宿主机先看有哪些空闲卡与设备节点
npu-smi info
ls -l /dev/davinci*

# 2. 启动容器（若只需暴露指定物理卡如卡 0,1，可把下面全部 davinciN 替换为特定 --device=/dev/davinci0）
docker run -itd \
  --name a5_static_lb_dev \
  --net=host \
  --shm-size=64g \
  --privileged \
  --security-opt seccomp=unconfined \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  $(for d in /dev/davinci[0-9]*; do echo "--device=$d"; done) \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v "$HOME/workspaces:/workspaces" \
  <YOUR_DOCKER_IMAGE> \
  /bin/bash

docker exec -it a5_static_lb_dev bash
```

进入容器后，验证基础环境：

```bash
npu-smi info
ls -d /usr/local/Ascend/cann*
source /usr/local/Ascend/cann/set_env.sh
which msprof rsync git python3
python3 --version
```

若使用**方案 A**（内置 Triton-Ascend 镜像），顺手核对预装版本：

```bash
python3 -c "import torch, torch_npu, triton; print('torch:', torch.__version__, 'torch_npu:', torch_npu.__version__, 'triton:', triton.__version__)"
python3 -m pip show triton-ascend
```

---

## 4. 第三步：拉取仓库与搭建隔离 `.venv`

### 4.1 克隆私有实验仓库与 `mojo_opset` 基线

```bash
mkdir -p /workspaces && cd /workspaces

# 克隆本私有仓库（SSH，或改用 https://<TOKEN>@github.com/dracometeorx/npu_load_balance.git）
git clone git@github.com:dracometeorx/npu_load_balance.git
cd npu_load_balance

# 在项目根目录下拉取精确基线版本（XPU-Forces/mojo_opset @ hw/950-perf ca28549eb）
git clone -b hw/950-perf https://github.com/XPU-Forces/mojo_opset.git
git -C mojo_opset checkout ca28549eb6621bb869cac5a60fbc90e7ccdfdbca
```

### 4.2 创建独立 `.venv` 并安装依赖

如果镜像是**方案 B**（仅带 `CANN 9.1.0`，未预装 PyTorch / Triton-Ascend），先在系统 Python 或虚拟环境中安装硬件软件栈：

```bash
# 仅方案 B 需要：安装 PyTorch 2.7.1 + torch-npu 2.7.1.post8 + triton-ascend 3.2.2
pip3 install torch==2.7.1 torch_npu==2.7.1.post8
pip3 install triton-ascend==3.2.2 --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

接着创建项目隔离 `.venv`（通过 `--system-site-packages` 复用容器内 CANN / PyTorch / Triton-Ascend 包，**不污染容器全局栈**）：

```bash
cd /workspaces/npu_load_balance
python3 -m venv --system-site-packages .venv
source npu_env/activate.sh

# 安装轻量 Python 依赖（与 npu_env/validation/versions.json 对齐）
pip install einops==0.8.2 pydantic==2.14.3 pytest==8.3.2 numpy==1.26.4 scipy==1.13.1

# 以 editable + --no-deps 安装 mojo_opset
# 说明：mojo_opset 声明的内部包 byted-xpu-graph / byted-triton-x 无法从公网下载，
#      且 eager / Triton 实验路径不需要它们，因此 --no-deps 是预期行为。
pip install --no-deps --no-build-isolation -e ./mojo_opset
```

> **重要**：每次新开 shell 进入测试前都执行：
> ```bash
> cd /workspaces/npu_load_balance && source npu_env/activate.sh
> ```
> 它会自动 source `/usr/local/Ascend/cann/set_env.sh`、激活 `.venv`，并导出 `MOJO_ASCEND_ARCH=a5`、`MAX_JOBS=4`、`TORCHINDUCTOR_COMPILE_THREADS=4` 与本地编译缓存目录。

---

## 5. 第四步：CPU 单测与 NPU 冒烟验证（上机前必跑）

```bash
cd /workspaces/npu_load_balance
source npu_env/activate.sh

# 1. CPU 静态与 AST 校验（不需要 NPU 卡）
python npu_env/a5_static_lb/test_m11_cpu.py
python npu_env/a5_static_lb/test_m12_cpu.py
python npu_env/a5_static_lb/test_m13_cpu.py

# 2. 检查可用空闲健康卡（要求 OK、0% util、0 附着进程、HBM < 10%）
python npu_env/run_npu.py --device auto --check

# 3. 跑通基础 NPU + Triton 冒烟测试
python npu_env/run_npu.py --device auto -- python npu_env/smoke_test.py
```

*(提示：如果新机器上不想使用某张卡，可加环境变量 `NPU_PREFLIGHT_RETRY_AFTER='{"<ID>": 9999999999}'`；如果要手动指定某张确定空闲的卡，把 `--device auto` 改为 `--device <N>` 即可。脚本内部统一使用逻辑卡 `npu:0`。)*

---

## 6. 第五步：顺序执行 M1.2 与 M1.3 全套 NPU 评测

**安全与审计规则**：
- 严格**单卡顺序执行**（每次通过 `run_npu.py --device auto -- ...` 独立检查卡状态后再启动）；
- 默认强制核频审计 `1650 MHz`（`EXPECTED_HEALTHY_MHZ = 1650`）；
- `L=52000` 长序列基准务必保留 `--cooldown 0.5`（M1.3 默认已启用 `0.5s`）防止连续跑触发 DVFS 热降频。

### Part A：Milestone M1.2（`GQA + Causal`，共 6 步）

```bash
cd /workspaces/npu_load_balance
source npu_env/activate.sh

python npu_env/run_npu.py --device auto -- \
  python npu_env/a5_static_lb/bench_m12.py --tier short --mode check --out npu_env/a5_static_lb/results/m12_short_check

python npu_env/run_npu.py --device auto -- \
  python npu_env/a5_static_lb/bench_m12.py --tier short --mode bench --out npu_env/a5_static_lb/results/m12_short_bench

python npu_env/run_npu.py --device auto -- \
  python npu_env/a5_static_lb/bench_m12.py --tier short --mode profile --out npu_env/a5_static_lb/results/m12_short_profile

python npu_env/run_npu.py --device auto -- \
  python npu_env/a5_static_lb/bench_m12.py --tier long --mode check --out npu_env/a5_static_lb/results/m12_long_check

python npu_env/run_npu.py --device auto -- \
  python npu_env/a5_static_lb/bench_m12.py --tier long --mode bench --out npu_env/a5_static_lb/results/m12_long_bench

python npu_env/run_npu.py --device auto -- \
  python npu_env/a5_static_lb/bench_m12.py --tier long --mode profile --out npu_env/a5_static_lb/results/m12_long_profile
```

### Part B：Milestone M1.3（`SWA ± Sink`，含 S1 Split-Q 与 S2 窄列 `BN=16/32`，共 6 步）

```bash
python npu_env/run_npu.py --device auto -- \
  python npu_env/a5_static_lb/bench_m13.py --tier short --mode check --out npu_env/a5_static_lb/results/m13_short_check

python npu_env/run_npu.py --device auto -- \
  python npu_env/a5_static_lb/bench_m13.py --tier short --mode bench --out npu_env/a5_static_lb/results/m13_short_bench

python npu_env/run_npu.py --device auto -- \
  python npu_env/a5_static_lb/bench_m13.py --tier short --mode profile --out npu_env/a5_static_lb/results/m13_short_profile

python npu_env/run_npu.py --device auto -- \
  python npu_env/a5_static_lb/bench_m13.py --tier long --mode check --out npu_env/a5_static_lb/results/m13_long_check

python npu_env/run_npu.py --device auto -- \
  python npu_env/a5_static_lb/bench_m13.py --tier long --mode bench --cooldown 0.5 --out npu_env/a5_static_lb/results/m13_long_bench

python npu_env/run_npu.py --device auto -- \
  python npu_env/a5_static_lb/bench_m13.py --tier long --mode profile --out npu_env/a5_static_lb/results/m13_long_profile
```

*(可选：如需在新机器上顺带复跑一次 M1.1 独立基线校验，也可使用 `bench_m11.py --tier short|long --mode check|bench|profile`；不过 `bench_m12.py` 和 `bench_m13.py` 本身已经会在每轮同卡同输入下与 `swa_m11` 成对比较。)*

---

## 7. 第六步：回传测试结果用于分析

由于 `.gitignore` 默认忽略大体积原始 `results/`（尤其是 `msprof` 原始 trace 二进制）：
- 如需把**汇总 CSV / JSON** 提交回私有 GitHub 仓库再拉回本地分析，可将汇总文件复制进 `npu_env/a5_static_lb/analysis/` 或打包下载：
  ```bash
  # 打包所有汇总结果（排除体积较大的 raw_prof 原始 profiling 目录），便于 scp 下载
  tar --exclude='*raw_prof*' -czf m12_m13_summaries.tar.gz \
    npu_env/a5_static_lb/results/m12_* \
    npu_env/a5_static_lb/results/m13_*
  ```
- 若磁盘允许，也可连同 `raw_prof` 一起打包回传，方便后续由 `analyst` 做逐核 `Occupancy` 和流水线归因分析。
