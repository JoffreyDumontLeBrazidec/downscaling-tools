#!/bin/bash
#SBATCH --job-name=boxread
#SBATCH --account=DestE_340_26
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --array=0-29
#SBATCH --output=/leonardo_work/DestE_340_26/users/jdumontl/sandbox/20261130-box-read-1gpu/logs/%x-%A_%a.out
# One array task = one date (index into the 30 seed-locked 2023 dates), 10 members, leads +12..+72. --time set by submit_box_read.sh.
exec /leonardo_work/DestE_340_26/users/jdumontl/sandbox/20261130-box-read-1gpu/kit/predict_task.sh
