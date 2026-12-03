#!/bin/bash
# Rough recoil bound: GPU first order with A-bar, B-bar x 1.033 (sirius job), then CPU downstream (r07-test code, which
# applies PMHD_AB_SCALE in cross_corr_and_source_fncs) on neso, then Delta z*.
J=$1; D=/home/tejaswi/Work/pmf-gpu/data/gpu_ab1033
while ssh siriusa "squeue -h -j $J" 2>/dev/null | grep -q $J; do sleep 60; done
ssh siriusa "tail -30 /home/teja/Work/pmf-gpu/logs/bind_$J.out" | grep -v "^W1203"
rsync -a siriusa:/home/teja/Work/pmf-gpu/data/gpu_ab1033/ $D/
ls $D/Tfs/B_2506pG | wc -l
ssh neso "cd /home/tejaswi/Work/pmf-gpu && sed 's#linear-gpu-port/src#linear-gpu/src#g' linear-gpu-port/gpu_val/downstream_local.sh > $D/downstream_r07test.sh && chmod +x $D/downstream_r07test.sh && PMHD_AB_SCALE=1.033 nice -n 5 $D/downstream_r07test.sh $D 10 9 24 > $D/downstream.log 2>&1"
tail -2 $D/downstream.log
cd /home/tejaswi/Work/pmf-gpu && PYTHONPATH=linear-gpu-port/src /home/tejaswi/anaconda3/envs/cogwheel-newlal-fixed/bin/python linear-gpu-port/gpu_val/dzstar.py data/gpu/visib_nofield.npz data/gpu_b10/visib/visib_B_2506pG_e-0.1.npy $D/visib/visib_B_2506pG_e-0.1.npy 2>&1 | grep -v Warn
/home/tejaswi/anaconda3/envs/cogwheel-newlal-fixed/bin/python -c "
import numpy as np; z=np.arange(1900,600,-1)
for n in ['data/gpu_b10','data/gpu_ab1033']:
    x=np.load(n+'/xe2/xe2_B_2506pG_e-0.1.npy'); print(n, 'min %.6e at z=%d'%(x.min(), z[x.argmin()]))
"
