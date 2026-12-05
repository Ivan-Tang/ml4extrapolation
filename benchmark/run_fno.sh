#!/bin/bash
# 方向4: 3D FNO 全量训练(diff_data 3080, 10000步) + 全测试集 eval(4 twist + 4 LL).
# 与 diffusion v2 同训练分布、同测试 → 干净架构对比(FNO全局算子 vs UNet denoiser).
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=/home/AIIAcourse/course/231503031/ml4extrapolation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts(){ date +%H:%M:%S; }

TD=/data1/yiwen/td_test
LL=/data1/yiwen/ll_test
CUBES=$TD/td_twist_0.3.npz,$TD/td_twist_0.7.npz,$TD/td_twist_1.2.npz,$TD/td_twist_1.8.npz,$LL/ll_m1_psi0.3.npz,$LL/ll_m1_psi0.5.npz,$LL/ll_m1_psi0.7.npz,$LL/ll_m1_psi1.0.npz

echo "[$(ts)] === FNO 训练(10000步) ==="
CUDA_VISIBLE_DEVICES=3 $PY -m benchmark.fno3d --mode train --data /data1/yiwen/diff_data \
    --steps 10000 --bs 16 --lr 1e-3 --out /data1/yiwen/fno.pt

echo "[$(ts)] === FNO eval 全测试集(无 replace, 看裸外推) ==="
CUDA_VISIBLE_DEVICES=3 $PY -m benchmark.fno3d --mode eval --ckpt /data1/yiwen/fno.pt \
    --eval_cubes $CUBES 2>&1 | grep -E "C_vec|逐层"
echo "[$(ts)] FNO_DONE"
