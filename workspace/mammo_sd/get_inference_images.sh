#!/bin/bash
set -x

mkdir -p $1
# scp -r yd344@bouchet.ycrc.yale.edu:/home/yd344/project/mammo_sd/$1/inference* $1
scp yd344@bouchet.ycrc.yale.edu:/home/yd344/project/mammo_sd/$1/inference_images.tar.gz $1
# cd $1
# tar -xzf inference_images.tar.gz