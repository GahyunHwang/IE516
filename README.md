# Robot Manipulation as a Process

This project converts robot manipulation trajectories into event logs and applies prefix-based next activity prediction.

## Data

Experiments use robomimic Lift low-dimensional datasets.

Expected paths:

```text
datasets/lift/ph/low_dim_v15.hdf5
datasets/lift/mh/low_dim_v15.hdf5
```

The dataset files are not included in this repository.

## Method

1. Load action trajectories from robomimic HDF5 files.
2. Convert continuous actions into discrete activity labels.
3. Build an event log where each demonstration is one case.
4. Generate prefix-to-next-activity samples.
5. Train a GRU model for next activity prediction.

Two activity construction modes are available.

- `action`: cluster each action frame.
- `window`: cluster short action windows using mean, standard deviation, and start-to-end delta.

## Run

Window-level activity construction:

```bash
python src/main.py \
  --train_hdf5 datasets/lift/ph/low_dim_v15.hdf5 \
  --eval_hdf5 datasets/lift/mh/low_dim_v15.hdf5 \
  --activity_mode window \
  --n_clusters 8 \
  --window_size 5 \
  --stride 3 \
  --output_dir results/window_k8 \
  --device auto
```

Action-level activity construction:

```bash
python src/main.py \
  --train_hdf5 datasets/lift/ph/low_dim_v15.hdf5 \
  --eval_hdf5 datasets/lift/mh/low_dim_v15.hdf5 \
  --activity_mode action \
  --n_clusters 8 \
  --max_events 15 \
  --output_dir results/action_k8 \
  --device auto
```

## Preliminary results

| Method | PH Accuracy | PH Macro F1 | MH Accuracy | MH Macro F1 |
|---|---:|---:|---:|---:|
| Action-level GRU | 0.739 | 0.725 | 0.566 | 0.522 |
| Window-level GRU, K=8 | 0.823 | 0.664 | 0.625 | 0.535 |

Window-level activity construction improved external evaluation accuracy on MH. The action-level model achieved higher macro F1 on PH, which suggests a trade-off between within-domain balanced prediction and external predictability.
