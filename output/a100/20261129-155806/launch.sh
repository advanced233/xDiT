source <WORK>/env-cu126.sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MAX_JOBS=4 PYTHONNOUSERSITE=1
python <WORK>/scripts/phase1_tail.py <WORK>/results/phase1_tail_20261129-155806/launch.json > <WORK>/results/phase1_tail_20261129-155806/workflow.log 2>&1
rc=$?
echo "$rc" > <WORK>/results/phase1_tail_20261129-155806/workflow.exit
