#!/bin/bash
# Start training for one or more methods, in the background, inside your GPU session.
#
#   bash scripts/run.sh vicreg sigreg none                 # baselines, 10 epochs
#   bash scripts/run.sh eigfloor_f1_c40                    # our criterion: floor 1, weight 40
#   EPOCHS=3 bash scripts/run.sh eigfloor_f1_c4 eigfloor_f10_c4 eigfloor_f40_c4    # short sweep runs
#
# Methods: vicreg | sigreg | none | eigfloor_f<floor>_c<weight>
# All use the course config and seed 0; epochs = 10 unless EPOCHS=... is given.
# Runs keep going if the browser tab closes. If the session ends, run the same command
# in a new session and each run continues after its last finished epoch.
# Run folder: $SCRATCH/fall26/runs/<method>_e<epochs>    Log: logs/<method>_e<epochs>.out

EPOCHS=${EPOCHS:-10}
SEED=0
CONFIG=configs/train_activematter_fall26.yaml

export WANDB_MODE=offline
mkdir -p logs

for m in "$@"; do
  if   [ "$m" = vicreg ]; then extra=""                                  # 2*MSE + 40*spread + 2*covariance
  elif [ "$m" = sigreg ]; then extra="+model.loss=gaussian_matching"     # 2*MSE + 1*SIGReg
  elif [ "$m" = none ];   then extra="+model.loss=none"                  # 2*MSE only
  elif [[ "$m" =~ ^eigfloor_f([0-9.]+)_c([0-9.]+)$ ]]; then              # 2*MSE + weight*eigenvalue floor
       extra="+model.loss=eig_floor +train.eig_floor=${BASH_REMATCH[1]} +train.eig_coeff=${BASH_REMATCH[2]}"
  else echo "unknown method '$m' (choose: vicreg sigreg none eigfloor_f<floor>_c<weight>)"; exit 1
  fi
  name=${m}_e${EPOCHS}
  run_dir=$SCRATCH/fall26/runs/$name
  mkdir -p "$run_dir"
  WANDB_DIR=$run_dir nohup python -m physics_jepa.train_jepa $CONFIG \
      train.num_epochs=$EPOCHS +train.run_dir=$run_dir +seed=$SEED $extra \
      >> logs/$name.out 2>&1 &
  echo "started $name (log: logs/$name.out)"
done
