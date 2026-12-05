#!/bin/bash
# Overnight: diffusion Phase0 可行性。生成合成数据 -> 4卡DDP训练3D条件DDPM -> 采样评估。
# 用法: setsid bash benchmark/run_overnight_diffusion.sh > log 2>&1 &
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=.
D=/data1/yiwen/diff_data
ts(){ date +%H:%M:%S; }

echo "[$(ts)] === 阶段A: 生成合成数据(TD 600 + LL 80) ==="
mkdir -p $D
$PY -m benchmark.gen_diffusion_data --type td --n 600 --out $D --seed 0 2>&1 | tail -2 &
PYTHONPATH=_rtmag_env:. $PY -m benchmark.gen_diffusion_data --type ll --n 80 --out $D --seed 0 2>&1 | tail -2 &
wait
echo "[$(ts)] 数据总数: $(ls $D/*.npz 2>/dev/null | wc -l)"

echo "[$(ts)] === 阶段B: 4卡 DDP 训练 ==="
$ENV/bin/torchrun --nproc_per_node=4 --master_port=29555 benchmark/diffusion3d.py \
    --mode train --data $D --steps 40000 --bs 8 --lr 2e-4 --out diff_ckpt.pt 2>&1 | grep -E "训练样本|step|saved" | tail -40

echo "[$(ts)] === 阶段C: 采样评估(held-out TD/LL, N=16) ==="
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.diffusion3d --mode eval --ckpt diff_ckpt.pt \
    --eval_cubes /data1/yiwen/td_test/td_twist_0.7.npz,/data1/yiwen/ll_test/ll_m1_psi0.7.npz \
    --n_samples 16 2>&1 | grep -E "C_vec|不确定" | tail -10
echo "[$(ts)] === DIFFUSION PHASE0 完成 ==="
