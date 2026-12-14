# FetusNet

FetusNet is a research codebase for landmark detection in fetal 3D ultrasound face volumes. A 3D residual U-Net predicts one heatmap per landmark (19 landmarks by default), and the position of each landmark is read from its heatmap and scored in millimetres.

Developed at Universitat Pompeu Fabra (UPF).

## Repository layout

```text
fetusnet.py          # Single entry point, every mode runs from here
config/              # default.yaml (defaults), help.yaml (descriptions), parser.py (CLI overrides), wandb.py
dataset/             # MyDataset.py (loaders, heatmap targets), preprocess.py, standardization.py
dataset/statistics/  # prepare.py (raw scan, optional), split.py (cross-fold split)
net/                 # model, loss, phases (train and infer loops), evaluation, plot
scripts/             # figure and analysis scripts, launched through script_* modes
doc/                 # requirements.txt, cluster.sh, info/ (gt.txt standard planes, header template)
assets/              # figures
preprocess.sh, train.sh, test.sh, script_atlas.sh   # example launch commands
```

## Installation

Install a PyTorch build that matches your CUDA version, then the remaining dependencies. For example,

```
conda create -y -n fetusnet python=3.8.20
```

requires 

```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip3 install -r doc/requirements.txt

```

## How commands work

Every mode is launched with `python fetusnet.py --mode=<mode>`. Defaults live in `config/default.yaml`. Any key can be overridden from the command line with a dotted path:

```bash
python fetusnet.py --mode=train --training.epochs=100 --training.batch_size=2
```

- Values are parsed as Python literals, so quote lists so the shell passes one argument: `--training.loss="['softmaxce', 'eucEMD']"`.
- `--mode` accepts the name or the number given in `config/default.yaml`.
- Run `python fetusnet.py --help` to print every option with its description and current value.
- Paths are built by string concatenation (`ds.sys` + `ds.root`, `ds.sys` + `prepro.save_dir`), so keep a trailing slash on `ds.sys`.

| Mode | Purpose |
|---|---|
| `prepare` | Optional. Scan the raw dataset folders and build the info dataframes. |
| `presplit` | Create grouped cross-fold dataframes with the `set` column. |
| `preprocess` | Filter, resample and align raw volumes and landmarks. |
| `test_loaders` | Iterate over the train and validation loaders as a sanity check. |
| `train` | Train, then evaluate the selected checkpoint (`best` or `last`). |
| `test` | Evaluate a saved experiment on the test subset. |
| `script_generate` | Generate Gaussian heatmap targets for `test_patients`. |
| `script_concept`, `script_weeks`, `script_spatial_prior`, `script_mean_template` | Figure and analysis scripts. |
| `interactive_plot`, `interactive_game` | Interactive 3D views for `test_patients`. |

## Data and dataframe

Everything is driven by one dataframe CSV at `<ds.sys>/<ds.root>/<ds.dataframe>.csv`. Processed files are read from `<ds.sys>/<ds.root>/` using the `mscan` and `mcsv` columns. Landmark CSV files need the columns `label`, `x`, `y`, `z` with coordinates in millimetres.

You do not need `prepare`. You can build your own dataframe and go directly to preprocessing. The required columns, the `set` convention (0 train, 1 validation, 2 test), the preprocessing parameters and the use with an abnormal or other data group are described in the [preprocessing guide](doc/preprocessing.md).

## Workflow

### 1. Split (optional)

`presplit` marks scans of `split.test_ds` (matched on the `ds` column) and of `test_patients` (matched on `npid`) as `set=2`. The remaining patients are divided into `split.n` folds with `GroupKFold` on `npid`, giving `set=0` and `set=1`. One file per fold is written next to the input: `<ds.dataframe>_fold0.csv`, `<ds.dataframe>_fold1.csv`, and so on.

```bash
python fetusnet.py --mode=presplit --ds.sys="/path/to/root/" --ds.root="DATA/" --ds.dataframe="sinfo" --split.n=4
```

### 2. Preprocess

Run `bash preprocess.sh` after editing the few parameters you need. This is the command it contains:

```bash
python fetusnet.py \
  --mode=preprocess \
  --ds.sys="/media/yusuf/HDD 4TB/" \
  --ds.dataframe="sinMaternitat__fold0" \
  --prepro.save_dir="DATA_gtAffine_tmp" \
  --prepro.index_order="F" \
  --prepro.desired_size=[128,128,128] \
  --prepro.mode="resample_gtAffine"
```

See the [preprocessing guide](doc/preprocessing.md) for the modes, the filter and how to check the log.

### 3. Check the loaders

```bash
python fetusnet.py --mode=test_loaders --ds.sys="/path/to/root/" --ds.root="DATA_gtAffine_tmp/" --ds.dataframe="sinfo_fold0"
```

### 4. Train

The command used in `train.sh`:

```bash
python fetusnet.py \
  --mode=train \
  --ds.sys="/media/yusuf/HDD 4TB/" \
  --ds.root="DATA_gtAffine_PIPPIrepro/" \
  --ds.dataframe="sinfo_3DFetus" \
  --device="cuda" \
  --validation.detector="argmax" \
  --validation.batch_size=2 \
  --wandb.log=true
```

Defaults from `config/default.yaml`: `resunet3d`, 50 epochs, batch size 2, Adam with learning rate 1e-4, losses `softmaxce` and `eucEMD` with lambdas `[1, 0.2]`, 32 base features. Losses available are `sse`, `softmaxce` and `eucEMD`; `training.mnl=True` weighs several losses with learned noise parameters. After the last epoch the model chosen by `validation.use_model` (`last` or `best`) is evaluated on the test subset.

Each run creates `runs/YYYY-MM-DD/<prefix>/` (a counter suffix is added if the name exists) with `params.yaml`, `last.pt`, `best.pt`, `losses_<timestamp>.csv`, `test_scores.csv` and `test_scores_mean.csv`. Score files are never overwritten, an existing file gets a numeric suffix. Use `--resume=True --checkpoint=<experiment dir>` to continue from `last.pt`.

### 5. Test a saved experiment

The command used in `test.sh`:

```bash
python fetusnet.py \
  --mode=test \
  --ds.sys="/media/yusuf/HDD 4TB/" \
  --ds.root="DATA_unchanged_fixed128/" \
  --ds.dataframe="sinfo_3DFetus" \
  --device="cuda" \
  --checkpoint="runs/2026-12-10/unchanged_fixed128" \
  --validation.detector="argmax" \
  --validation.batch_size=2
```

How the test set is chosen:

- Scans of `test_patients` (matched on `npid`) are set to `set=2`, and those are evaluated first.
- If none are found, all `set=2` scans are evaluated, and if there are none, the validation subset is used.
- Test loaders always use batch size 1.
- `--validation.use_model` picks `best.pt` or `last.pt` inside the checkpoint directory.
- The landmark list and its order must equal the one in the checkpoint's `params.yaml`, otherwise the run stops with an error.
- Accuracy is reported in millimetres, including the expected local accuracy curve (`validation.radius_eval`, `validation.radius_num`).

## Things that commonly go wrong

- `validation.filter_3dFetusTest` is `true` by default. It needs a boolean `test_3DFetus` column and it overwrites `set` (to 1 for flagged scans, 0 for the rest). With a custom dataframe pass `--validation.filter_3dFetusTest=False`, otherwise you get a `KeyError` and `set=2` is lost.
- `Main dataframe not found`: check that `<ds.sys><ds.root><ds.dataframe>.csv` exists.
- Scans whose `mscan` file does not exist under `ds.sys + ds.root` are dropped silently, and the log prints the sizes before and after cleaning.
- `Landmark list differs from the one used for training`: set `--lmks` in the trained order.
- `Landmark '<name>' not found`: the landmark CSV has no row with that `label`.

## Weights & Biases

`--wandb.log=True --wandb.wandbpro="<project>"`, after `wandb login`.

## Citation

If you use this in academic work, please wait until a DOI is available before citing.

## License

See [`LICENSE`](LICENSE).
