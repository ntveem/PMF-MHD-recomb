#!/bin/bash
# width-correction table, 2 z at a time (neso commit limit)
cd /home/tejaswi/Work/pmf-gpu/linear-gpu; D=/home/tejaswi/Work/pmf-gpu/data/r07/dnum
for z in $(seq 1900 -100 600); do [ -f $D/dnum_z$z.npz ] || echo $z; done | xargs -P 2 -I ZZ sh -c "PYTHONPATH=src OMP_NUM_THREADS=2 nice -n 5 /home/tejaswi/anaconda3/envs/cogwheel-newlal-fixed/bin/python r07/cbar_width_all.py ZZ $D > $D/log_ZZ.txt 2>&1"
ls $D/dnum_z*.npz | wc -l
