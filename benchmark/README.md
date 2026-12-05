# NLFFF 外推 Benchmark

统一框架：**数据加载 → 方法 runner → 指标计算 → 结果表格**，公平比较传统与 ML 外推方法。

## 结构

```
benchmark/
  field.py          # MagneticField 统一容器（坐标序 [x,y,z,3]）
  data.py           # 数据接口：Low&Lou .npz / 即时生成解析场 → MagneticField
  metrics.py        # 指标（复用 rtmag.utils.eval）+ 自由磁能误差 + 计时
  runners/
    base.py         # ExtrapolationRunner 抽象基类（统一计时）
    potential.py    # 势场基准（封装 NF2 get_potential_field）✅
    lfff.py         # 线性无力场 Chiu & Hilton（移植 NLFFF_opti）✅
    nlfff_opt.py    # NLFFF 优化法 Wheatland（移植 NLFFF_opti）✅
    rtmag.py        # RTMAG PINO（自包含构建 UNO + 预训练推理）✅
    nf2.py          # NF2 神经隐式场（逐样本训练，封装 nf2.extrapolate.run）✅
  methods/          # 传统算法的纯函数实现（移植自 NLFFF_opti 脚本）
    lfff.py / nlfff_opt.py
  run_benchmark.py  # 单/少样本 driver
  gen_testset.py    # 生成留出测试集（间隙区 5x5 网格 Low&Lou）
  run_sweep.py      # 测试集大扫描（多样本多方法，增量写CSV/断点续跑）
  summarize.py      # 扫描结果 -> mean±std 表 + 指标柱状图
  visualize.py      # B 分量切面 + 三维磁力线对比图
```

## 测试集大扫描与作图

```bash
# 1. 生成留出测试集（25 个，l∈[0.26,0.34] psi∈[0.21,0.29]π，避开训练区）
python -m benchmark.gen_testset --out /data1/yiwen/rtmag/test_lowlou_grid/

# 2. 大扫描（服务器，全方法；增量写盘、可断点续跑）
RTMAG_MODEL_PATH=.../best_model.pt PF2NLFFF_ROOT=.../PF2nlfff \
PYTHONPATH=_rtmag_env:. WANDB_MODE=offline \
python -u -m benchmark.run_sweep --data /data1/yiwen/rtmag/test_lowlou_grid/ --out sweep_results.csv

# 3. 汇总（可在扫描进行中随时跑，吃部分结果）
python -m benchmark.summarize --csv sweep_results.csv --outdir figs/

# 4. 可视化（单样本，gt 与各方法切面/磁力线对比）
python -m benchmark.visualize --sample <sample.npz> --methods potential,lfff,nlfff_opt --outdir figs/
```

## 环境

需 `nf2` conda 环境（已装 nf2 + rtmag + pandas）：

```bash
conda activate nf2
```

**macOS 注意**：torch/OpenMP 多副本会导致 DataLoader worker 崩溃，需设：

```bash
export KMP_DUPLICATE_LIB_OK=TRUE
```

（Linux 服务器通常不需要。）

## 用法

```bash
# 本地用即时生成的解析场验证骨架（无需服务器数据）
KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python -m benchmark.run_benchmark --analytic

# 真实 Low & Lou 测试集（仅势场）
PYTHONPATH=. python -m benchmark.run_benchmark --data /data1/yiwen/rtmag/test_lowlou/ --methods potential

# 指定方法 / 限样本数
PYTHONPATH=. python -m benchmark.run_benchmark --analytic --methods potential --limit 5
```

### RTMAG（需 neuraloperator<1.0）

RTMAG 的预训练 UNO 必须用 `neuraloperator<1.0`（新版 `SoftGating` 强制 in==out
features，无法构建该权重）。服务器离线，已把 neuralop 0.3.0 + einops + torch_harmonics
离线装在项目内 `_rtmag_env/`，运行时用 `PYTHONPATH` 让其优先于环境里的 2.0.0：

```bash
# 服务器 aiiacourse（conda env 231503031）
RTMAG_MODEL_PATH=/home/AIIAcourse/course/231503031/rtmag/examples/pretrained/lowlou/best_model.pt \
PYTHONPATH=_rtmag_env:. \
/home/AIIAcourse/.conda/envs/231503031/bin/python -m benchmark.run_benchmark \
    --data /data1/yiwen/rtmag/test_lowlou/ --methods potential,rtmag
```

- `RTMAG_MODEL_PATH`：预训练权重路径（同目录需有 `args.npy`）。
- 权重不随仓库分发（67MB）；服务器上位于 `rtmag/examples/pretrained/lowlou/`。
- runner 自包含（直接用 neuralop 构建 UNO），不依赖 rtmag 的 numba 模块。

## 传统方法说明（lfff / nlfff_opt）

移植自 `../NLFFF_opti` 的脚本（原代码硬编码读写 FITS，无法 import），改写为
`benchmark/methods/` 下的纯函数，仅 numpy/scipy，服务器可直接跑。

- **lfff**：Green 函数法（Chiu & Hilton 1977）。O(N⁴) 双循环，64³ 约 2 分钟。
  对 LowLou 等强非线性场（估计 alpha·L ≫ 1）解会振荡、拟合差——这是该方法的
  已知局限，属预期结果，非 bug。
- **nlfff_opt**：Wheatland (2000) 优化法。势场初值 + 观测底边界 → 梯度流迭代。
  `iterations` 默认 200（原脚本 10000）；64³ 单样本较慢（数十分钟）。

## NF2 方法说明（需训练 + NF2 源码补丁）

NF2 是神经隐式场，**逐样本 GPU 训练**（无预训练权重），封装 `nf2.extrapolate.run`：
边界存 numpy → `NumpyDataModule` 训练（边界+无力+无散度损失）→ `CartesianOutput` 取 cube。

**前提：NF2 fork 的 loader 补丁**。该 NF2 fork 处于数据模块 API 迁移中途，
`SlicesDataModule`（`NumpyDataModule` 父类）仍是旧设计、与新版 `BaseDataModule` 不兼容，
实例化即报错。已在 NF2 仓库修复（`nf2/loader/base.py`，照 `FITSDataModule` 范式重写）。
服务器上该补丁已应用于 `~/course/231503031/nf2/NF2`。

运行（服务器，GPU）：
```bash
WANDB_MODE=offline PYTHONPATH=. python -c "
from benchmark.data import load_lowlou_npz
from benchmark.runners.nf2 import NF2Runner
gt = load_lowlou_npz('/data1/yiwen/rtmag/test_lowlou/case1.npz')
pred, t = NF2Runner(epochs=1, iterations=20000).run(gt.bottom_boundary, gt.nz)
"
```
迭代步数越多越好；2000 步仅冒烟测试（欠拟合），20000+ 步才有意义。

## PF2nlfff 方法说明（PRO-GAN，需部署 + 预精修）

封装 `../PF2nlfff` 的 `PROGAN`：势场初值 → 快速物理松弛 → netG 神经网络物理精修
（自带预训练 `netG.pth`）。默认 `variant='nn'`（完整 PRO-GAN）。

部署坑（已处理）：
- 其 `setup.py` 损坏（extras_require 格式错）无法 pip 安装 → 经 `PF2NLFFF_ROOT`
  环境变量把仓库根加入 `sys.path`。
- 依赖 `torchvision`（多数环境无）→ runner 在其缺失时挂载 `benchmark/_compat` 的最小
  shim（仅 `center_crop`，PROGAN 的 3D 路径未用到）。另需 `pyevtk`（纯 python，离线可装）。
- 64³ 势场步默认 `max_memory=48` 会一次性分配 ~24GB 致 CUDA OOM → runner 传
  `PF_config max_memory=4`（int，分块）。

运行（服务器，GPU）：
```bash
PF2NLFFF_ROOT=/home/AIIAcourse/course/231503031/PF2nlfff \
PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -c "
from benchmark.data import load_lowlou_npz
from benchmark.runners.pf2nlfff import PF2nlfffRunner
gt = load_lowlou_npz('/data1/yiwen/rtmag/test_lowlou/case1.npz')
pred, t = PF2nlfffRunner(variant='nn', nn_epoch=1000).run(gt.bottom_boundary, gt.nz)
"
```
注：`variant='fast'/'pf'` 会触发 PROGAN 上游 bug（nn_data=None 仍 .detach()），暂用 `nn`。

## 指标说明

| 指标 | 含义 | 方向 |
|---|---|---|
| C_vec / C_cs | 矢量 / 余弦相似度 | →1 |
| E_n' / E_m' | 归一化矢量误差的补 | →1 |
| eps | 总磁能比 (pred/gt) | →1 |
| CW_sin | 电流加权 sinθ（无力度） | →0 |
| L_f / L_d | 无力项 / 散度残差 | →0 |
| l2_err | 相对 L2 误差 | →0 |
| free_energy_rel_err | 自由磁能相对误差（需 gt） | →0 |
| time_s | 耗时 | — |

## 测试

```bash
KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python -m pytest tests/test_metrics.py -v
```
