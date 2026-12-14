python fetusnet.py \
  --mode=test \
  --ds.sys="/media/yusuf/HDD 4TB/" \
  --ds.root="DATA_unchanged_fixed128/" \
  --ds.dataframe="sinfo_3DFetus" \
  --device="cuda" \
  --checkpoint="runs/2026-12-10/unchanged_fixed128" \
  --validation.detector="argmax" \
  --validation.batch_size=2