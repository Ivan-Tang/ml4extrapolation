#!/bin/bash
# Diffusion Phase0.5: 加 classifier-free guidance 修复条件坍缩。复用 diff_data。
# 用法: setsid bash benchmark/run_diffusion_cfg.sh > log 2>&1 &
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=.
D=/data1/yiwen/diff_data
ts(){ date +%H:%M:%S; }

echo "[$(ts)] === CFG 训练(4卡 DDP, p_uncond=0.1, 30000步) ==="
$ENV/bin/torchrun --nproc_per_node=4 --master_port=29560 benchmark/diffusion3d.py \
    --mode train --data $D --steps 30000 --bs 8 --lr 2e-4 --p_uncond 0.1 \
    --out diff_cfg.pt 2>&1 | grep -E "训练样本|step .*loss|saved" | tail -30

echo "[$(ts)] === 多 guidance 采样评估(N=8) ==="
for g in 1.0 3.0 5.0 7.0; do
  echo "--- guidance=$g ---"
  CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.diffusion3d --mode eval --ckpt diff_cfg.pt \
    --eval_cubes /data1/yiwen/td_test/td_twist_0.7.npz,/data1/yiwen/ll_test/ll_m1_psi0.7.npz \
    --n_samples 8 --guidance $g 2>&1 | grep -E "C_vec|不确定"
done
echo "[$(ts)] === CFG PHASE0.5 完成 ==="
