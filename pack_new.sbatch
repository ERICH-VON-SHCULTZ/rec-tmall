#!/bin/bash
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --time=4:00:00
#SBATCH --mem=16GB
#SBATCH --job-name=pack_new_images
#SBATCH --output=/scratch/yw8866/rec-tmall/pack_new.out

set -e

NEW_IMAGES=/scratch/yw8866/rec-tmall/image_data   # folders 0485, 0486, ...
NEW_SQF=/scratch/yw8866/rec-tmall/new_images.sqf

echo "$(date) Packing new images into squashFS ..."
echo "  Source : $NEW_IMAGES"
echo "  Output : $NEW_SQF"

echo "$(date) Folder count : $(ls "$NEW_IMAGES" | wc -l)"
echo "$(date) Total images : $(find "$NEW_IMAGES" -name '*.jpg' | wc -l)"

mksquashfs "/scratch/yw8866/rec-tmall/image_data" "/scratch/yw8866/rec-tmall/new_images.sqf" -keep-as-directory -no-xattrs -processors 8

echo "$(date) Done."
ls -lh "$NEW_SQF" 