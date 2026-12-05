#!/bin/bash
# Diffusion v2 全量: v-pred+位置感知+去replace. GPU2(与diff_hf3更多数据原架构对照).
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=/home/AIIAcourse/course/231503031/ml4extrapolation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts(){ date +%H:%M:%S; }

echo "[$(ts)] === v2 训练(v-pred+位置感知+去replace, 20000步) ==="
CUDA_VISIBLE_DEVICES=2 $PY -m benchmark.diffusion3d_v2 --mode train \
    --data /data1/yiwen/diff_data --steps 20000 --bs 8 --lr 1e-4 --p_uncond 0.1 \
    --out /data1/yiwen/diff_v2.pt

echo "[$(ts)] === v2 逐层 eval(guidance 5, ddim 250) ==="
CUDA_VISIBLE_DEVICES=2 $PY -m benchmark.diffusion3d_v2 --mode eval --ckpt /data1/yiwen/diff_v2.pt \
    --eval_cubes /data1/yiwen/td_test/td_twist_0.7.npz,/data1/yiwen/ll_test/ll_m1_psi0.7.npz \
    --n_samples 8 --guidance 5.0 --ddim_steps 250 2>&1 | grep -E "C_vec|逐层"
echo "[$(ts)] V2_DONE"
