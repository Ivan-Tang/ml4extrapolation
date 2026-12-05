#!/bin/bash
# v2 隔离对照: 用现成 diff_v2.pt(v-pred训练), 扫 replace×guidance. 零重训.
# 诊断: v-pred治好体内塌空(std 0.08→0.6)但C_vec负(方向错). 隔离去-replace + 高guidance放大错向.
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=/home/AIIAcourse/course/231503031/ml4extrapolation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts(){ date +%H:%M:%S; }
CUBES=/data1/yiwen/td_test/td_twist_0.7.npz,/data1/yiwen/ll_test/ll_m1_psi0.7.npz

for g in 1.0 1.5 3.0; do
  for rep in "--replace" ""; do
    tag="g$g rep[${rep:-off}]"
    echo "[$(ts)] ===== $tag ====="
    CUDA_VISIBLE_DEVICES=2 $PY -m benchmark.diffusion3d_v2 --mode eval --ckpt /data1/yiwen/diff_v2.pt \
        --eval_cubes $CUBES --n_samples 4 --guidance $g --ddim_steps 100 $rep 2>&1 | grep -E "C_vec|逐层"
  done
done
echo "[$(ts)] V2EVAL_DONE"
