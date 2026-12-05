#!/bin/bash
# Diffusion 改进验证: 更多数据(对症"体内塌空=小数据塌均值"). 生成更多合成→重训→逐层eval.
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=/home/AIIAcourse/course/231503031/ml4extrapolation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts(){ date +%H:%M:%S; }

echo "[$(ts)] === 生成更多 TD 合成(追加 diff_data, seed1/2/3 各 800) ==="
for s in 1 2 3; do $PY -m benchmark.gen_diffusion_data --type td --n 800 --out /data1/yiwen/diff_data --seed $s 2>&1 | tail -1; done
echo "[$(ts)] diff_data 总数: $(ls /data1/yiwen/diff_data/*.npz | wc -l)"

echo "[$(ts)] === 重训(更多数据, 20000步) ==="
CUDA_VISIBLE_DEVICES=3 $PY -m benchmark.diffusion3d_hf --mode train \
    --data /data1/yiwen/diff_data --steps 20000 --bs 8 --lr 1e-4 --p_uncond 0.1 \
    --out /data1/yiwen/diff_hf3.pt

echo "[$(ts)] === 逐层 eval(guidance 5, ddim 250) ==="
CUDA_VISIBLE_DEVICES=3 $PY -m benchmark.diffusion3d_hf --mode eval --ckpt /data1/yiwen/diff_hf3.pt \
    --eval_cubes /data1/yiwen/td_test/td_twist_0.7.npz,/data1/yiwen/ll_test/ll_m1_psi0.7.npz \
    --n_samples 8 --guidance 5.0 --ddim_steps 250 2>&1 | grep -E "C_vec|逐层"
echo "[$(ts)] IMPROVE_DONE"
