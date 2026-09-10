#!/bin/bash
set -x

cd $1
tar --exclude='inference_process' -czf inference_images.tar.gz inference*/