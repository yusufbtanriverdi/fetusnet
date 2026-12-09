python fetusnet.py \
  --mode=test \
  --ds.sys="/media/yusuf/HDD 4TB/" \
  --ds.root="DATA_3DFetus_128postpro_fil/" \
  --ds.dataframe="sinfo_3DFetus" \
  --device="cuda" \
  --checkpoint="runs/2026-05-19/kendall6/" \
  --validation.detector="argmax" \
  --validation.batch_size=2