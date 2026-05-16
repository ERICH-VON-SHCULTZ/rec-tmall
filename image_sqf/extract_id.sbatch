#!/bin/bash

#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 4
#SBATCH --time=2:00:00
#SBATCH --mem=32GB
#SBATCH --job-name=extract_id
#SBATCH --output=./extract_id.out


module purge

singularity exec --overlay /scratch/yw8866/genrec_env/overlay-15GB-500K.ext3:ro \
        /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
        /bin/bash -c "

source /ext3/env.sh

conda activate py310

python /scratch/yw8866/rec-tmall/image_sqf/extract_sqf_ids.py

"
