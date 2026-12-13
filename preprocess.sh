python fetusnet.py \
    --mode=preprocess \
    --ds.sys="/media/yusuf/HDD 4TB/" \
    --ds.dataframe="sinMaternitat__fold0" \
    --prepro.save_dir="DATA_gtAffine_tmp" \
    --prepro.index_order="F" \
    --prepro.desired_size=[128,128,128] \
    --prepro.mode="resample_gtAffine" \