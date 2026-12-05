#!/bin/bash
# Overnight 探索：①多高度 oracle 扫描 + ③flux-rope 数据增广。4 卡全用。
# 用法：在 ml4extrapolation 下 setsid bash benchmark/run_overnight_explore.sh > log 2>&1 &
set -u
cd ~/course/231503031/ml4extrapolation
PY=/home/AIIAcourse/.conda/envs/231503031/bin/python
export PYTHONPATH=.
D=/data1/yiwen
TD=$D/td_test/td_twist_0.7.npz
ts(){ date +%H:%M:%S; }

echo "[$(ts)] === 阶段A: 生成合成 flux-rope 训练集 ==="
mkdir -p $D/synth_fluxrope
$PY -m benchmark.gen_synth_trainset --type td --out $D/synth_fluxrope --res 64 2>&1 | tail -2
PYTHONPATH=_rtmag_env:. $PY -m benchmark.gen_synth_trainset --type ll --out $D/synth_fluxrope --res 64 2>&1 | tail -2
echo "[$(ts)] synth 数量: $(ls $D/synth_fluxrope/*.npz | wc -l)"
# D1 混合目录(软链 isee + synth)
mkdir -p $D/synth_mix; rm -f $D/synth_mix/*.npz
ln -sf $D/isee_cubes/*.npz $D/synth_mix/ 2>/dev/null
ln -sf $D/synth_fluxrope/*.npz $D/synth_mix/ 2>/dev/null
echo "[$(ts)] D1(isee+synth) 数量: $(ls $D/synth_mix/*.npz | wc -l)"

echo "[$(ts)] === 阶段B(并行): GPU0-2 训练③ D0/D1/D2, GPU3 跑①oracle扫描 ==="
TRAIN="--b_norm 1.0 --steps 10000 --batch 2 --dim 256 --n_layers 6 --feat_dim 64 --rel_loss 1 --eps0 0.03 --w_ff 0.01 --w_div 0.01 --w_bc 10 --seed 0"
# ③ 三个数据配置(单卡同设置, 内部可比)
CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.train_cnf --data $D/isee_cubes    $TRAIN --out cnf_D0.pt > $D/ov_D0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY -m benchmark.train_cnf --data $D/synth_mix      $TRAIN --out cnf_D1.pt > $D/ov_D1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY -m benchmark.train_cnf --data $D/synth_fluxrope $TRAIN --out cnf_D2.pt > $D/ov_D2.log 2>&1 &

# ① 多高度 oracle 扫描(GPU3 串行 6 配置; w_div 调强防纯发散)
OR="--cube $TD --iters 8000 --w_mhs 1e-4 --w_div 1e-1"
( for cfg in "S0:--sup 0" "S1:--sup 0,4" "S2:--sup 0,8" "S3:--sup 0,16" "S4:--sup 0,8,16" "S5:--rand_frac 0.05"; do
    nm=${cfg%%:*}; arg=${cfg#*:}
    echo "[$(ts)] oracle $nm $arg"
    CUDA_VISIBLE_DEVICES=3 $PY -m benchmark.multiheight_oracle $OR $arg --out $D/oracle_$nm.json >> $D/ov_oracle.log 2>&1
  done; echo "[$(ts)] oracle 扫描完成" ) &

wait
echo "[$(ts)] === 阶段C: 评估 ③ D0/D1/D2 在 TD/LL test ==="
for tag in D0 D1 D2; do
  echo "--- cnf_$tag on TD ---"
  CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.final_benchmark --test_dir $D/td_test --methods cnf --cnf_ckpt cnf_$tag.pt --out fb_td_cnf_$tag.csv 2>&1 | grep "±" | tail -1
  echo "--- cnf_$tag on LL ---"
  CUDA_VISIBLE_DEVICES=0 $PY -m benchmark.final_benchmark --test_dir $D/ll_test --methods cnf --cnf_ckpt cnf_$tag.pt --out fb_ll_cnf_$tag.csv 2>&1 | grep "±" | tail -1
done

echo "[$(ts)] === 阶段D: 汇总 ① oracle 结果 ==="
$PY -c "
import json, glob
print('config        C_vec   l2')
for f in sorted(glob.glob('$D/oracle_S*.json')):
    d=json.load(open(f)); print('%-12s %.3f  %.3f'%(d['sup'], d['C_vec'], d['l2']))
"
echo "[$(ts)] === OVERNIGHT 全部完成 ==="
