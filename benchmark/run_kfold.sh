#!/bin/bash
# k-fold CV 核心：等当前训练完 → 5折DDP训练(4卡满) → 快方法+cnf 5折 eval(52 exc_noaa test)
set -u
cd ~/course/231503031/ml4extrapolation
PY=/home/AIIAcourse/.conda/envs/231503031/bin/python
export PYTHONPATH=.
RTMAG=/home/AIIAcourse/course/231503031/rtmag/examples/pretrained/isee/best_model.pt
DATA=/data1/yiwen/isee_cubes   # 149 训练池(非 exc_noaa)
TEST=/data1/yiwen/isee_test    # 52 exc_noaa(固定 test)

echo "[kfold $(date +%H:%M)] 等 cnf_ddp30k(3576959) 释放4卡..."
while kill -0 3576959 2>/dev/null; do sleep 30; done
echo "[kfold $(date +%H:%M)] 4卡空，开始5折训练"

# === 5折 DDP 训练(每折4卡满，串行) ===
for f in 0 1 2 3 4; do
  echo "[kfold $(date +%H:%M)] === fold $f/5 训练 (DDP 4卡, 有效batch8 lr4e-4) ==="
  CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=. $PY -m torch.distributed.run \
    --nproc_per_node=4 --master_port=2960$f \
    benchmark/train_cnf.py --data $DATA --fold $f --nfolds 5 \
    --out cnf_kfold$f.pt --b_norm 1.0 --batch 2 --n_sup 100000 --n_phys 60000 \
    --ema 0.999 --lr 4e-4 --steps 20000 --save_every 1000 --seed 0 \
    2>&1 | grep -E "fold |完成" | tail -2
done
echo "[kfold $(date +%H:%M)] === 5折训练完成 ==="

# === 快方法 eval(52 test，无需训练) ===
echo "[kfold $(date +%H:%M)] === potential/lfff/rtmag eval (52 test) ==="
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=_rtmag_env:. $PY -u -m benchmark.final_benchmark \
  --test_dir $TEST --methods potential,lfff,rtmag --rtmag_model $RTMAG \
  --out fb_fast.csv 2>&1 | grep -E "±|n_AR" | tail -4

# === cnf 5折 eval(每折 best 在 52 test) ===
for f in 0 1 2 3 4; do
  echo "[kfold $(date +%H:%M)] cnf fold $f eval"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. $PY -u -m benchmark.final_benchmark \
    --test_dir $TEST --methods cnf --cnf_ckpt cnf_kfold${f}_best.pt \
    --out fb_cnf$f.csv 2>&1 | grep -E "±|n_AR" | tail -2
done

# === 汇总：cnf 跨5折 mean±std(排除val bias)，其他 52-AR mean±std ===
$PY -c "
import pandas as pd, glob, numpy as np
fast=pd.read_csv('fb_fast.csv')
print('=== k-fold 总对比 (test = 52 exc_noaa) ===')
for m in ['potential','lfff','rtmag']:
    s=fast[fast.method==m]
    if len(s): print('%-10s C_vec %.3f±%.3f  C_cs %.3f±%.3f  l2 %.3f'%(m,s.C_vec.mean(),s.C_vec.std(),s.C_cs.mean(),s.C_cs.std(),s.l2_err.mean()))
fm=[pd.read_csv(f) for f in sorted(glob.glob('fb_cnf*.csv'))]
cv=[d.C_vec.mean() for d in fm]; cc=[d.C_cs.mean() for d in fm]; l2=[d.l2_err.mean() for d in fm]
print('cnf(5折)   C_vec %.3f±%.3f  C_cs %.3f±%.3f  l2 %.3f±%.3f  <- 跨折std=val选取bias'%(np.mean(cv),np.std(cv),np.mean(cc),np.std(cc),np.mean(l2),np.std(l2)))
"
echo "[kfold $(date +%H:%M)] === 核心完成(慢方法 nf2/pf2nlfff 单独跑) ==="
