#!/usr/bin/env bash
python src/main.py \
  --train_hdf5 datasets/lift/ph/low_dim_v15.hdf5 \
  --eval_hdf5 datasets/lift/mh/low_dim_v15.hdf5 \
  --activity_mode window \
  --n_clusters 8 \
  --window_size 5 \
  --stride 3 \
  --output_dir results/window_k8 \
  --device auto
