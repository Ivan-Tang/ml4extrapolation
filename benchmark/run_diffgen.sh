#!/bin/bash
# Diffusion 生成日冕磁场数据 Phase1: 两方案并行(A生成矢势/B生成+投影), 各15000步.
# 训练→采样64→物理体检(rel_div/CW_sin/能谱 vs 真实ISEE). 数据 ISEE+TD/LL合成.
set -u
cd ~/course/231503031/ml4extrapolation
ENV=/home/AIIAcourse/.conda/envs/231503031
PY=$ENV/bin/python
export PYTHONPATH=/home/AIIAcourse/course/231503031/ml4extrapolation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts(){ date +%H:%M:%S; }
DD=/data1/yiwen

run_one(){
  g=$1; tgt=$2
  echo "[$(ts)] GPU$g 方案$tgt === 训练 15000 步 ==="
  CUDA_VISIBLE_DEVICES=$g $PY -m benchmark.diffusion_gen --mode train --target $tgt \
    --isee $DD/isee_train --synth $DD/diff_data --steps 15000 --bs 8 --lr 1e-4 --out $DD/gen_$tgt.pt
  echo "[$(ts)] GPU$g 方案$tgt === 采样 64 ==="
  CUDA_VISIBLE_DEVICES=$g $PY -m benchmark.diffusion_gen --mode sample --ckpt $DD/gen_$tgt.pt \
    --n 64 --ddim_steps 100 --out_dir $DD/gensmp_$tgt
  echo "[$(ts)] GPU$g 方案$tgt === 物理体检 ==="
  CUDA_VISIBLE_DEVICES=$g $PY -m benchmark.diffusion_gen --mode check --gen_dir $DD/gensmp_$tgt \
    --real_isee $DD/isee_train 2>&1 | grep -aE "生成|真实"
  echo "[$(ts)] 方案$tgt DONE"
}

run_one 1 a > $DD/diffgen_a.log 2>&1 &
run_one 2 b > $DD/diffgen_b.log 2>&1 &
wait
echo "[$(ts)] ALL_DONE"
