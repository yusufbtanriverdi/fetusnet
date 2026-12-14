python fetusnet.py \
  --mode=train \
  --ds.sys="/media/yusuf/HDD 4TB/" \
  --ds.root="DATA_gtAffine_PIPPIrepro/" \
  --ds.dataframe="sinfo_3DFetus" \
  --device="cuda" \
  --validation.detector="argmax" \
  --validation.batch_size=2 \
  --wandb.log=true \