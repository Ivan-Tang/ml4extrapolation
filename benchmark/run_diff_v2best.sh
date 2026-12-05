#!/bin/bash
# v2 最佳点精扫: v-pred+replace, guidance{0,0.5,1.0}, 250步8样本. 确认最优 + 逐层.
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=/home/AIIAcourse/course/231503031/ml4extrapolation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts(){ date +%H:%M:%S; }
CUBES=/data1/yiwen/td_test/td_twist_0.7.npz,/data1/yiwen/ll_test/ll_m1_psi0.7.npz

for g in 0.0 0.5 1.0; do
  echo "[$(ts)] ===== g$g replace 250步 ====="
  CUDA_VISIBLE_DEVICES=2 $PY -m benchmark.diffusion3d_v2 --mode eval --ckpt /data1/yiwen/diff_v2.pt \
      --eval_cubes $CUBES --n_samples 8 --guidance $g --ddim_steps 250 --replace 2>&1 | grep -E "C_vec|逐层"
done
echo "[$(ts)] V2BEST_DONE"
