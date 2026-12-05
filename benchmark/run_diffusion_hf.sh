#!/bin/bash
# Diffusion 重启A: diffusers + 单卡(绕torchrun spawn) + num_workers=0(绕DataLoader spawn).
# 脚本文件方式(无ssh引号嵌套). setsid bash 本脚本 detach.
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=/home/AIIAcourse/course/231503031/ml4extrapolation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts(){ date +%H:%M:%S; }

echo "[$(ts)] === diffusers版单卡训练(DDPMScheduler+EMA, 15000步) ==="
CUDA_VISIBLE_DEVICES=1 $PY -m benchmark.diffusion3d_hf --mode train \
    --data /data1/yiwen/diff_data --steps 15000 --bs 8 --lr 2e-4 --p_uncond 0.1 --out diff_hf.pt

echo "[$(ts)] === DDIM采样评估(50步, 多guidance) ==="
for g in 1.0 3.0 5.0; do
  echo "--- guidance=$g ---"
  CUDA_VISIBLE_DEVICES=1 $PY -m benchmark.diffusion3d_hf --mode eval --ckpt diff_hf.pt \
    --eval_cubes /data1/yiwen/td_test/td_twist_0.7.npz,/data1/yiwen/ll_test/ll_m1_psi0.7.npz \
    --n_samples 8 --guidance $g --ddim_steps 50 2>&1 | grep -E "生成std|C_vec"
done
echo "[$(ts)] HF_DONE"
