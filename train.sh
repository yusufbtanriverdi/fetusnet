python fetusnet.py \
  --mode=train \
  --ds.sys="/media/yusuf/HDD 4TB/" \
  --ds.root="DATA_3DFetus_128postpro_fil/" \
  --ds.dataframe="sinfo_3DFetus" \
  --device="cuda" \
  --validation.detector="com" \
  --validation.batch_size=2 \
  --use_wandb