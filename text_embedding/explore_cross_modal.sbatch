#!/bin/bash

#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --time=1:00:00
#SBATCH --mem=64GB
#SBATCH --job-name=cross_modal
#SBATCH --output=/scratch/yw8866/rec-tmall/text_embedding/explore_cross_modal.out

module purge

singularity exec --nv \
    --overlay /scratch/yw8866/sasrec_env/overlay-25GB-500K.ext3:ro \
    /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
    /bin/bash -c "

source /ext3/env.sh
conda activate py310
export HF_HOME=/scratch/yw8866/hf_cache

python /scratch/yw8866/rec-tmall/text_embedding/explore_cross_modal.py --n 100000
"