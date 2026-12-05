#!/bin/bash
# U-FNO D1混合: ISEE(128³)主 + 合成flux rope(64³)第二源, 1/3交替(双loader确定性). 冲三域全能.
# 当前U-FNO纯ISEE训练: ISEE 0.967但TD/LL OOD只0.62/0.76. 混合后期望三域都强.
# 用法: bash run_ufno_d1.sh [steps]
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=/home/AIIAcourse/course/231503031/ml4extrapolation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts(){ date +%H:%M:%S; }
STEPS=${1:-12000}
DD=/data1/yiwen
HELD=$(ls $DD/isee_heldout/*.npz | paste -sd,)
TEST=$(ls $DD/isee_test/*.npz | paste -sd,)
TD=$DD/td_test; LL=$DD/ll_test
TDLL=$TD/td_twist_0.3.npz,$TD/td_twist_0.7.npz,$TD/td_twist_1.2.npz,$TD/td_twist_1.8.npz,$LL/ll_m1_psi0.3.npz,$LL/ll_m1_psi0.5.npz,$LL/ll_m1_psi0.7.npz,$LL/ll_m1_psi1.0.npz

echo "[$(ts)] === U-FNO D1混合训练 4卡DDP $STEPS步 ==="
CUDA_VISIBLE_DEVICES=0,1,2,3 $ENV/bin/torchrun --nproc_per_node=4 --master_port=29507 \
    -m benchmark.fno3d --mode train --arch ufno --n_ufourier 2 \
    --data $DD/isee_train --data2 $DD/diff_data --mix_every 3 \
    --steps $STEPS --bs 4 --lr 1e-3 --out $DD/ufno_d1.pt

echo "[$(ts)] === eval ISEE heldout+CW ==="
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.fno3d --mode eval --ckpt $DD/ufno_d1.pt \
    --eval_cubes $HELD --phys 2>&1 | grep -E "C_vec"
echo "[$(ts)] === eval isee_test(52) ==="
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.fno3d --mode eval --ckpt $DD/ufno_d1.pt \
    --eval_cubes $TEST 2>&1 | grep -aoE "C_vec=[0-9.]+" | awk -F= '{s+=$2;n++} END{printf "isee_test(52) C_vec=%.3f\n",s/n}'
echo "[$(ts)] === eval TD/LL(三域全能验证) ==="
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.fno3d --mode eval --ckpt $DD/ufno_d1.pt \
    --eval_cubes $TDLL 2>&1 | grep -E "C_vec"
echo "[$(ts)] UFNO_D1_DONE"
