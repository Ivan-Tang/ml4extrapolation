#!/bin/bash
# 多高度 oracle: U-FNO 输入除 z0 边界外,额外喂体内真值层(默认 z16/z32),测多高度信息能否
# 突破边界欠定。oracle=用测试真值的体内层(上界实验)。对比 U-FNO-D1(单边界 TD0.998/LL0.998/ISEE0.954)。
# 用法: bash run_ufno_oracle.sh [heights] [steps]  (默认 "0,16,32" 12000)
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=/home/AIIAcourse/course/231503031/ml4extrapolation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts(){ date +%H:%M:%S; }
HEIGHTS=${1:-0,16,32}; STEPS=${2:-12000}
DD=/data1/yiwen
TAG=$(echo $HEIGHTS | tr ',' '_')
HELD=$(ls $DD/isee_heldout/*.npz | paste -sd,)
TEST=$(ls $DD/isee_test/*.npz | paste -sd,)
TD=$DD/td_test; LL=$DD/ll_test
TDLL=$TD/td_twist_0.3.npz,$TD/td_twist_0.7.npz,$TD/td_twist_1.2.npz,$TD/td_twist_1.8.npz,$LL/ll_m1_psi0.3.npz,$LL/ll_m1_psi0.5.npz,$LL/ll_m1_psi0.7.npz,$LL/ll_m1_psi1.0.npz
OUT=$DD/ufno_oracle_$TAG.pt

echo "[$(ts)] === 多高度 oracle 训练 heights=$HEIGHTS 4卡DDP $STEPS步 ==="
CUDA_VISIBLE_DEVICES=0,1,2,3 $ENV/bin/torchrun --nproc_per_node=4 --master_port=29511 \
    -m benchmark.fno3d --mode train --arch ufno --n_ufourier 2 --oracle_heights $HEIGHTS \
    --data $DD/isee_train --data2 $DD/diff_data --mix_every 3 \
    --steps $STEPS --bs 4 --lr 1e-3 --out $OUT

echo "[$(ts)] === eval 三域(对比单边界 U-FNO-D1: TD0.998/LL0.998/ISEE0.954) ==="
echo "--- ISEE heldout+CW ---"
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.fno3d --mode eval --ckpt $OUT \
    --eval_cubes $HELD --phys 2>&1 | grep -E "C_vec"
echo "--- isee_test(52) ---"
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.fno3d --mode eval --ckpt $OUT \
    --eval_cubes $TEST 2>&1 | grep -aoE "C_vec=[0-9.]+" | awk -F= '{s+=$2;n++} END{printf "isee_test C_vec=%.3f\n",s/n}'
echo "--- TD/LL ---"
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.fno3d --mode eval --ckpt $OUT \
    --eval_cubes $TDLL 2>&1 | grep -E "C_vec"
echo "[$(ts)] ORACLE_${TAG}_DONE"
