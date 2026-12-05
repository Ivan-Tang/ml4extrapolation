#!/bin/bash
# U-FNO(spectral全局低频+UNet局部高频): ISEE训练(4卡DDP) + 纯合成→ISEE真OOD, 对比FNO.
# 验证高频补充能否提升: ①ISEE in-dist C_vec/CW_sin(FNO 0.956/CW0.843) ②纯合成→ISEE真OOD(FNO 0.53).
# 用法: bash run_ufno_ddp.sh [steps]
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=/home/AIIAcourse/course/231503031/ml4extrapolation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts(){ date +%H:%M:%S; }
STEPS=${1:-10000}
DD=/data1/yiwen
EXCL=$DD/isee_val,$DD/isee_test,$DD/isee_heldout
HELD=$(ls $DD/isee_heldout/*.npz | paste -sd,)
TEST=$(ls $DD/isee_test/*.npz | paste -sd,)
TDLL=$DD/td_test/td_twist_0.7.npz,$DD/ll_test/ll_m1_psi0.7.npz

# === 实验A: U-FNO ISEE训练(对比 FNO 0.956) ===
echo "[$(ts)] === U-FNO ISEE训练 4卡DDP $STEPS步 ==="
CUDA_VISIBLE_DEVICES=0,1,2,3 $ENV/bin/torchrun --nproc_per_node=4 --master_port=29505 \
    -m benchmark.fno3d --mode train --arch ufno --n_ufourier 2 \
    --data $DD/isee_cubes --exclude $EXCL --steps $STEPS --bs 4 --lr 1e-3 --out $DD/ufno_isee.pt

echo "[$(ts)] === eval heldout + CW_sin ==="
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.fno3d --mode eval --ckpt $DD/ufno_isee.pt \
    --eval_cubes $HELD --phys 2>&1 | grep -E "C_vec"
echo "[$(ts)] === eval isee_test(52, 对齐rtmag/FNO) ==="
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.fno3d --mode eval --ckpt $DD/ufno_isee.pt \
    --eval_cubes $TEST 2>&1 | grep -aoE "C_vec=[0-9.]+" | awk -F= '{s+=$2;n++} END{printf "U-FNO isee_test(52) 均值 C_vec=%.3f\n",s/n}'
echo "[$(ts)] UFNO_ISEE_DONE"
