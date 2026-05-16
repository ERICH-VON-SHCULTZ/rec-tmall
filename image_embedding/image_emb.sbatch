#!/bin/bash

#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --time=12:00:00
#SBATCH --mem=80GB
#SBATCH --gres=gpu:h100:1
#SBATCH --job-name=image_emb
#SBATCH --output=./image_emb.out



module purge

# --overlay 1: conda env
# --overlay 2,3: image squashFS files (both expose /image_data/ inside container)
singularity exec --nv \
    --overlay /scratch/yw8866/sasrec_env/overlay-25GB-500K.ext3:ro \
    --overlay /scratch/yw8866/rec-tmall/image_sqf/image_data.sqf:ro \
    --overlay /scratch/yw8866/rec-tmall/image_sqf/new_images.sqf:ro \
    /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
    /bin/bash -c "

source /ext3/env.sh
conda activate py310
export HF_HOME=/scratch/yw8866/hf_cache


python /scratch/yw8866/rec-tmall/image_embedding/build_embeddings.py

"