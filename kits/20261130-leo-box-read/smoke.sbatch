#!/bin/bash
#SBATCH --job-name=boxread_smoke
#SBATCH --account=DestE_340_26
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=/leonardo_work/DestE_340_26/users/jdumontl/sandbox/20261130-box-read-1gpu/logs/%x-%j.out
# Smoke: one date, 2 members, leads +24/+72. Env in: CKPT RUN_LABEL (sbatch --export=ALL,CKPT=...,RUN_LABEL=...).
export DATE=${DATE:-20230829} MEMBERS=${MEMBERS:-1,2} STEPS=${STEPS:-24,72}
exec /leonardo_work/DestE_340_26/users/jdumontl/sandbox/20261130-box-read-1gpu/kit/predict_task.sh
