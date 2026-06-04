#!/usr/bin/env bash
python src/main.py \
  --train_hdf5 datasets/lift/ph/low_dim_v15.hdf5 \
  --eval_hdf5 datasets/lift/mh/low_dim_v15.hdf5 \
  --activity_mode action \
  --n_clusters 8 \
  --max_events 15 \
  --output_dir results/action_k8 \
  --device auto
