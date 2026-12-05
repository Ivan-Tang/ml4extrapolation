#!/bin/bash
# 正式实验 1 全自动：等prep → 整理train/test/val → 训正式CNF(大采样+EMA) → final_benchmark
set -u
cd ~/course/231503031/ml4extrapolation
PY=/home/AIIAcourse/.conda/envs/231503031/bin/python
export PYTHONPATH=.
RTMAG=/home/AIIAcourse/course/231503031/rtmag/examples/pretrained/isee/best_model.pt
ARGS=/home/AIIAcourse/course/231503031/rtmag/examples/pretrained/isee/args.npy
PREP_PID=3572186

echo "[pipe $(date +%H:%M)] 等 prep (PID $PREP_PID) ..."
while kill -0 $PREP_PID 2>/dev/null; do sleep 30; done
echo "[pipe $(date +%H:%M)] prep完成, isee_cubes: $(ls /data1/yiwen/isee_cubes/*.npz 2>/dev/null|wc -l)"

echo "[pipe $(date +%H:%M)] 补prep（补下的13个新AR，断点续）..."
$PY -u -m benchmark.prep_isee --src /data1/yiwen/isee --out /data1/yiwen/isee_cubes --bin 4 2>&1 | tail -2
echo "[pipe $(date +%H:%M)] 补prep后 isee_cubes: $(ls /data1/yiwen/isee_cubes/*.npz 2>/dev/null|wc -l)"

echo "[pipe $(date +%H:%M)] 整理 train/test/val（exc_noaa->test，8个子集->val）..."
$PY -c "
import os,shutil,numpy as np
exc=set(np.load('$ARGS',allow_pickle=True).item()['data']['exc_noaa'])
cubes='/data1/yiwen/isee_cubes'; test='/data1/yiwen/isee_test'; val='/data1/yiwen/isee_val'
os.makedirs(test,exist_ok=True); os.makedirs(val,exist_ok=True)
for d in (test,val):
    for f in os.listdir(d): os.remove(d+'/'+f)
testars=[]
for f in sorted(os.listdir(cubes)):
    if not f.endswith('.npz'): continue
    ar=f[:-4]
    if ar in exc:
        shutil.move(cubes+'/'+f, test+'/'+f); testars.append(ar)
step=max(1,len(testars)//8)
for ar in testars[::step][:8]:
    shutil.copy(test+'/'+ar+'.npz', val+'/'+ar+'.npz')
print('  train(isee_cubes):',len([f for f in os.listdir(cubes) if f.endswith('npz')]),
      ' test:',len(testars),' val:',len(os.listdir(val)))
"

GPU=$($PY -c "import subprocess;o=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits']).decode();g=sorted((int(l.split(',')[1]),int(l.split(',')[0])) for l in o.strip().split(chr(10)));print(g[0][1])")
echo "[pipe $(date +%H:%M)] === 训练正式CNF (GPU $GPU, 大采样100k/60k + EMA0.999) ==="
CUDA_VISIBLE_DEVICES=$GPU $PY -u -m benchmark.train_cnf --data /data1/yiwen/isee_cubes \
  --out cnf_final.pt --b_norm 1.0 --batch 2 --n_sup 100000 --n_phys 60000 \
  --ema 0.999 --steps 10000 --save_every 500 --val_cube /data1/yiwen/isee_val --seed 0
echo "[pipe $(date +%H:%M)] 训练完成: cnf_final.pt / cnf_final_best.pt"

echo "[pipe $(date +%H:%M)] === 最终 benchmark (52 exc_noaa test) ==="
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=_rtmag_env:. $PY -u -m benchmark.final_benchmark \
  --test_dir /data1/yiwen/isee_test --methods potential,cnf,rtmag \
  --cnf_ckpt cnf_final_best.pt --rtmag_model $RTMAG --out final_benchmark.csv
echo "[pipe $(date +%H:%M)] === 全部完成 ==="
