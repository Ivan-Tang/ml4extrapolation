#!/bin/bash
# PI-DeepONet 物理强度扫描: CNF²(=branch-trunk+force-free autograd)已存在但w_ff=0.01太弱
# (CW_sin 0.847不比纯回归force-free). 扫w_ff画C_vec-CW_sin权衡曲线, 4卡并行各跑一个w_ff.
# 科学问题: amortized神经场加强force-free能否拿force-free场(逼近rtmag), C_vec让步多少.
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=/home/AIIAcourse/course/231503031/ml4extrapolation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts(){ date +%H:%M:%S; }
DD=/data1/yiwen

# === 建干净训练集(排除 val/test/heldout 防 leakage) ===
$PY - <<'PYEOF'
import os, glob
ex = set()
for d in ["isee_val", "isee_test", "isee_heldout"]:
    ex |= {os.path.basename(f) for f in glob.glob(f"/data1/yiwen/{d}/*.npz")}
os.makedirs("/data1/yiwen/isee_train", exist_ok=True)
for f in glob.glob("/data1/yiwen/isee_cubes/*.npz"):
    if os.path.basename(f) not in ex:
        l = f"/data1/yiwen/isee_train/{os.path.basename(f)}"
        if not os.path.exists(l):
            os.symlink(f, l)
print("isee_train:", len(glob.glob("/data1/yiwen/isee_train/*.npz")), "排除:", len(ex))
PYEOF

# === 4 卡并行: 每卡一个 w_ff ===
declare -A WFF=( [0]=0.01 [1]=0.1 [2]=0.5 [3]=2.0 )
for g in 0 1 2 3; do
  w=${WFF[$g]}
  echo "[$(ts)] GPU$g 启动 w_ff=$w"
  # 配置对齐历史强CNF²(C_vec0.95): b_norm=1.0/n_sup=100000/ema=0.999(默认200/3000/无会崩到0.37)
  CUDA_VISIBLE_DEVICES=$g $PY -m benchmark.train_cnf \
      --data $DD/isee_train --val_cube $DD/isee_heldout \
      --steps 20000 --batch 2 --b_norm 1.0 --n_sup 100000 --ema 0.999 \
      --w_ff $w --w_div 0.01 \
      --out $DD/cnf_wff${w}.pt > $DD/cnf_wff${w}.log 2>&1 &
done
wait
echo "[$(ts)] CNF_WFF_DONE 全部完成"
