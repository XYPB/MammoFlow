#!/bin/bash

# set -x

real_ds=$1
gen_ds=$2
cut_flag=$3

echo ""
echo ""

echo "\n\n\n#######################################################"
echo "Computing FID and FrD scores between $real_ds and $gen_ds..."

if [ "$cut_flag" == "cut" ]; then
    echo "Preprocess $gen_ds"
    python cut_mammo.py $gen_ds
    gen_ds=${gen_ds}_cut
fi

if [ "$cut_flag" == "cut_enhance" ]; then
    echo "Preprocess $gen_ds"
    python cut_mammo.py $gen_ds enhance
    gen_ds=${gen_ds}_cut_enhance
fi

echo "Computing FID score..."

python -m pytorch_fid $gen_ds $real_ds

echo "Computing FrD score..."

cd ../frd-score/frd_v1/

python compute_frd.py --image_folder1 $gen_ds --image_folder2 $real_ds

echo "#######################################################\n\n\n"

echo ""
echo ""