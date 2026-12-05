#!/bin/bash
# Diffusion 诊断: DDIM 步数扫描(50/250/1000) + 逐层 std/C_vec. 用现有 diff_hf2.pt.
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=/home/AIIAcourse/course/231503031/ml4extrapolation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

for ddim in 50 250 1000; do
  echo "===== ddim_steps=$ddim, guidance=5 ====="
  CUDA_VISIBLE_DEVICES=2 $PY -m benchmark.diffusion3d_hf --mode eval --ckpt /data1/yiwen/diff_hf2.pt \
    --eval_cubes /data1/yiwen/td_test/td_twist_0.7.npz,/data1/yiwen/ll_test/ll_m1_psi0.7.npz \
    --n_samples 8 --guidance 5.0 --ddim_steps $ddim 2>&1 | grep -E "C_vec|逐层"
done
echo "DIAG_DONE"
