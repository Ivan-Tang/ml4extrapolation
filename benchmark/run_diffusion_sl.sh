#!/bin/bash
# Diffusion signed-log + EMA 快速验证(15000步). 用脚本文件方式(setsid bash 本脚本)。
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=.
ts(){ date +%H:%M:%S; }

echo "[$(ts)] === signed-log+EMA 训练(4卡 DDP, 15000步) ==="
$ENV/bin/torchrun --nproc_per_node=4 --master_port=29572 benchmark/diffusion3d.py \
    --mode train --data /data1/yiwen/diff_data --steps 15000 --bs 8 --lr 2e-4 --p_uncond 0.1 \
    --out diff_sl.pt 2>&1 | grep -E "训练样本|step .*loss|saved|Error|Traceback" | tail -30

echo "[$(ts)] === 多 guidance 采样评估(N=8) ==="
for g in 1.0 3.0 5.0; do
  echo "--- guidance=$g ---"
  CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.diffusion3d --mode eval --ckpt diff_sl.pt \
    --eval_cubes /data1/yiwen/td_test/td_twist_0.7.npz,/data1/yiwen/ll_test/ll_m1_psi0.7.npz \
    --n_samples 8 --guidance $g 2>&1 | grep -E "生成std|C_vec"
done
echo "[$(ts)] SL_DONE"
