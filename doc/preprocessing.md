# Preprocessing guide

> Note: the custom dataframe section below was drafted with AI assistance from the code in this repo. Please check column names against your own data.

## 1. Build your own dataframe (replaces prepare)

You can skip the `prepare` mode. If you already have a dataframe, save it as `<ds.sys>/<ds.root>/<ds.dataframe>.csv` and go straight to preprocessing.

Columns needed by `preprocess`:

| Column | Meaning |
|---|---|
| `fscan` | Full path to the raw `.nrrd` volume. |
| `_fcsv` | Full path to the raw landmark `.csv` (columns `label`, `x`, `y`, `z` in mm). |
| `osid` | Original scan id. Used to look up the standard plane in `doc/info/gt.txt` in `resample_gtAffine` mode. |
| `mscan` | Output volume path relative to `save_dir`, e.g. `volumes/<nsid>.nrrd`. |
| `mcsv` | Output landmark CSV path, e.g. `landmarks/csv/<nsid>.csv`. |
| `mlmk` | Output FCSV path, e.g. `landmarks/fcsv/<nsid>.fcsv`. |

Extra columns needed later by the loaders for `train`, `test` and `test_loaders`:

| Column | Meaning |
|---|---|
| `set` | Split: 0 = train, 1 = validation, 2 = test. This is the important one. |
| `nsid` | Scan id. |
| `npid` | Patient id. You can repeat `nsid` if every patient has one scan. |
| `week` | Required by the loader. Any value works if you do not have gestational age. |
| `visibles` | Visible landmarks. If you do not have it, put all landmark names as a list of strings so nothing is filtered out, e.g. `['prn','enL','enR','pg','n','sn','sl','li','ls','acL','acR','cphL','cphR','chR','chL','aR','aL','exL','exR']`. A list saved to CSV is read back as text, and the check is a membership test, so this works. |
| `test_3DFetus` | Boolean. Only needed if `validation.filter_3dFetusTest` is true, see below. |

The `validation.filter_3dFetusTest` option is `true` in `config/default.yaml`. Every mode reads the `test_3DFetus` column and overwrites `set` from it. With a custom dataframe add `--validation.filter_3dFetusTest=False`, so your own `set` values (including `set=2`) are kept.

## 2. Run preprocessing with bash

The parameters are simplified. In most cases you only change these:

| Parameter | What to set |
|---|---|
| `--ds.sys` | Root path of your data, with a trailing slash. |
| `--ds.dataframe` | Name of your dataframe CSV, without `.csv`. |
| `--prepro.save_dir` | Output folder, relative to `ds.sys`. Use a new one for each variant. |
| `--prepro.mode` | `resample_gtAffine`, `do_nothing`, `resizeFix` or `3DFetus128`. |
| `--prepro.desired_size` | Output size, e.g. `[128,128,128]`. |

Edit these in `preprocess.sh`, then run:

```bash
bash preprocess.sh
```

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

Leave the other options at the defaults from `config/default.yaml`. Do not leave a trailing backslash on the last line of the script. The output folder is created with a single `mkdir` per level, so its parent must exist. Scans whose output file already exists are skipped, so you can rerun safely.

| `prepro.mode` | What it does |
|---|---|
| `resample_gtAffine` | B-spline resample to 1 mm spacing at `desired_size`, then align to the ground-truth standard plane from `doc/info/gt.txt`, looked up by `osid`. |
| `do_nothing` | Writes the volume and landmarks unchanged. |
| `resizeFix` | Stride downsampling, then zero padding to a fixed size. |
| `3DFetus128` | SonoNet plane detection, then standardization. Needs the checkpoint at `prepro.checkpoint_path`. |

## 3. Heads up: the filter

By default (`prepro.filter: True`) a 3D mean filter (`prepro.filter_size: 3`, `prepro.filter_mode: reflect`) is applied to every raw volume before the other steps. Smoother output volumes are expected and are not an error. Some descriptions in `config/help.yaml` say the filter is unused, but the preprocessing loop checks `prepro.filter`. Pass `--prepro.filter=False` to switch it off.

Always check the log and the printed numbers:

- Check the logger on subset sizes: the `Training - validation - test subset sizes` lines after preprocessing.
- The progress bar prints `Images processed ==> ct/i`. If `ct` is lower than the number of rows, some scans were skipped (for example a failed size check or a missing plane entry).
- `preprocessing_summary.log` in the output folder stores `ct`, `ct_not_found` and the parameters used.
- The cleaning step counts files under `ds.sys + ds.root`, not under `prepro.save_dir`, so the counts after cleaning only match when both point to the same folder.
- Confirm the printed mode and save directory are the ones you intended.
- Open one output volume and its landmarks to check alignment.

## 4. Optional: abnormal or other data groups

You do not need a separate pipeline. Two options:

1. Use a custom dataframe with your abnormal scans and set `set=2` for them, so they are used only for testing.
2. Optionally give the group its own dataset name in a `ds` column (and your own prefix in `npid`). `presplit` then lets you pass it in `--split.test_ds="['<name>']"`. This is only for organization.

Then preprocess to its own `save_dir` and test a trained checkpoint on it:

```bash
python fetusnet.py --mode=test \
  --ds.sys="/media/.../" \
  --ds.root="<abnormal_save_dir>/" \
  --ds.dataframe="<abnormal_dataframe>" \
  --checkpoint="runs/<date>/<prefix>" \
  --validation.use_model="best" \
  --validation.filter_3dFetusTest=False \
  --test_patients=[]
```

With `--test_patients=[]` all `set=2` scans are evaluated. The landmark list must match the checkpoint. If the scans have no entry in `doc/info/gt.txt`, `resample_gtAffine` cannot align them. Add the entries or use `do_nothing`.
