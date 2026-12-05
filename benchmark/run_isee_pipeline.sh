#!/bin/bash
# ISEE 真实数据 CNF² 全自动管线：等下载 -> prep -> 训练 -> 留出评估。
# 即使下载中途因隧道断而提前结束，也会用已下到的 cube 继续。
set -u
cd ~/course/231503031/ml4extrapolation
PY=/home/AIIAcourse/.conda/envs/231503031/bin/python
export PYTHONPATH=.
DL_PID=3549670
RTMAG_ISEE=/home/AIIAcourse/course/231503031/rtmag/examples/pretrained/isee/best_model.pt

echo "[chain $(date +%H:%M)] 等下载进程 $DL_PID 结束 ..."
while kill -0 $DL_PID 2>/dev/null; do sleep 120; done
echo "[chain $(date +%H:%M)] 下载结束。已下 .nc: $(ls /data1/yiwen/isee/*/*.nc 2>/dev/null | wc -l)"

echo "[chain $(date +%H:%M)] === prep ==="
$PY -u -m benchmark.prep_isee --src /data1/yiwen/isee --out /data1/yiwen/isee_cubes --bin 4

echo "[chain $(date +%H:%M)] 移走留出 AR (11158/12673) ..."
mkdir -p /data1/yiwen/isee_heldout
for ar in 11158 12673; do
  [ -f /data1/yiwen/isee_cubes/$ar.npz ] && mv -v /data1/yiwen/isee_cubes/$ar.npz /data1/yiwen/isee_heldout/
done
echo "[chain $(date +%H:%M)] 训练 cube: $(ls /data1/yiwen/isee_cubes/*.npz 2>/dev/null | wc -l)  留出: $(ls /data1/yiwen/isee_heldout/*.npz 2>/dev/null | wc -l)"

# 选显存占用最少的卡
GPU=$($PY -c "import subprocess; o=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits']).decode(); g=sorted((int(l.split(',')[1]),int(l.split(',')[0])) for l in o.strip().split(chr(10))); print(g[0][1])")
echo "[chain $(date +%H:%M)] 选用 GPU $GPU"

echo "[chain $(date +%H:%M)] === 训练 CNF²-isee (30000 步) ==="
CUDA_VISIBLE_DEVICES=$GPU $PY -u -m benchmark.train_cnf \
  --data /data1/yiwen/isee_cubes --out cnf_isee.pt \
  --b_norm 1.0 --batch 2 --steps 30000 --save_every 5000
echo "[chain $(date +%H:%M)] 训练完成: cnf_isee.pt"

echo "[chain $(date +%H:%M)] === 留出评估 ==="
CUDA_VISIBLE_DEVICES=$GPU $PY -u -m benchmark.eval_isee \
  --heldout /data1/yiwen/isee_heldout --cnf_isee cnf_isee.pt \
  --cnf_synth cnf_full.pt --rtmag_model $RTMAG_ISEE \
  --refine_steps 2000 --out eval_isee.csv

echo "[chain $(date +%H:%M)] === 全部完成 ==="
