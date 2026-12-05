#!/bin/bash
# 方向4: FNO 用真实 ISEE 训练(4卡 DDP) → 测 heldout(真AR)+ TD/LL(看trade-off).
# 判定 FNO 架构作 NLFFF emulator 是否真比现有强(对比 rtmag-isee 0.963).
# 用法: bash run_fno_ddp.sh [steps]  (默认 10000; 传 200 即 smoke)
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
TDLL=$DD/td_test/td_twist_0.7.npz,$DD/ll_test/ll_m1_psi0.7.npz

echo "[$(ts)] === FNO ISEE训练 4卡DDP $STEPS步 ==="
CUDA_VISIBLE_DEVICES=0,1,2,3 $ENV/bin/torchrun --nproc_per_node=4 --master_port=29503 \
    -m benchmark.fno3d --mode train --data $DD/isee_cubes --exclude $EXCL \
    --steps $STEPS --bs 4 --lr 1e-3 --out $DD/fno_isee.pt

echo "[$(ts)] === eval heldout(真AR OOD) ==="
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.fno3d --mode eval --ckpt $DD/fno_isee.pt \
    --eval_cubes $HELD 2>&1 | grep -E "C_vec|逐层"
echo "[$(ts)] === eval TD/LL(看是否丢解析泛化) ==="
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.fno3d --mode eval --ckpt $DD/fno_isee.pt \
    --eval_cubes $TDLL 2>&1 | grep -E "C_vec|逐层"
echo "[$(ts)] FNO_ISEE_DONE"
