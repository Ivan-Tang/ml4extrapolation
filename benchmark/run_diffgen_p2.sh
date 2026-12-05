#!/bin/bash
# Diffusion生成 Phase2 下游金标准: 用diffusion生成数据增广U-FNO, 与解析合成D1同设置对比.
# 隔离"数据来源"影响: data=isee_train, data2=diffusion生成(vs D1的解析合成diff_data), 余全同.
# 用法: bash run_diffgen_p2.sh [方案a/b] [生成数N]
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=/home/AIIAcourse/course/231503031/ml4extrapolation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts(){ date +%H:%M:%S; }
DD=/data1/yiwen
TGT=${1:-a}; NGEN=${2:-600}
HELD=$(ls $DD/isee_heldout/*.npz | paste -sd,)
TEST=$(ls $DD/isee_test/*.npz | paste -sd,)
TD=$DD/td_test; LL=$DD/ll_test
TDLL=$TD/td_twist_0.3.npz,$TD/td_twist_0.7.npz,$TD/td_twist_1.2.npz,$TD/td_twist_1.8.npz,$LL/ll_m1_psi0.3.npz,$LL/ll_m1_psi0.5.npz,$LL/ll_m1_psi0.7.npz,$LL/ll_m1_psi1.0.npz

echo "[$(ts)] === 用方案$TGT 生成 $NGEN 增广样本 ==="
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.diffusion_gen --mode sample --ckpt $DD/gen_$TGT.pt \
    --n $NGEN --ddim_steps 100 --out_dir $DD/gen_aug_$TGT

echo "[$(ts)] === U-FNO 训练: isee_train + diffusion生成(方案$TGT) 4卡DDP 12000步 ==="
CUDA_VISIBLE_DEVICES=0,1,2,3 $ENV/bin/torchrun --nproc_per_node=4 --master_port=29509 \
    -m benchmark.fno3d --mode train --arch ufno --n_ufourier 2 \
    --data $DD/isee_train --data2 $DD/gen_aug_$TGT --mix_every 3 \
    --steps 12000 --bs 4 --lr 1e-3 --out $DD/ufno_dgen_$TGT.pt

echo "[$(ts)] === eval 三域(对比 U-FNO-D1: TD0.998/LL0.998/ISEE0.954) ==="
echo "--- ISEE heldout ---"
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.fno3d --mode eval --ckpt $DD/ufno_dgen_$TGT.pt \
    --eval_cubes $HELD --phys 2>&1 | grep -E "C_vec"
echo "--- isee_test(52) ---"
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.fno3d --mode eval --ckpt $DD/ufno_dgen_$TGT.pt \
    --eval_cubes $TEST 2>&1 | grep -aoE "C_vec=[0-9.]+" | awk -F= '{s+=$2;n++} END{printf "isee_test C_vec=%.3f\n",s/n}'
echo "--- TD/LL ---"
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.fno3d --mode eval --ckpt $DD/ufno_dgen_$TGT.pt \
    --eval_cubes $TDLL 2>&1 | grep -E "C_vec"
echo "[$(ts)] P2_DONE"
