#!/bin/bash

#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --time=6:00:00
#SBATCH --mem=64GB
#SBATCH --gres=gpu:h100:1
#SBATCH --job-name=text_emb
#SBATCH --output=/scratch/yw8866/rec-tmall/text_embedding/text_emb.out

module purge

singularity exec --nv \
    --overlay /scratch/yw8866/sasrec_env/overlay-25GB-500K.ext3:ro \
    /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
    /bin/bash -c "

source /ext3/env.sh
conda activate py310
export HF_HOME=/scratch/yw8866/hf_cache

# Remove --test flag for full run
python /scratch/yw8866/rec-tmall/text_embedding/build_text_embeddings.py
"