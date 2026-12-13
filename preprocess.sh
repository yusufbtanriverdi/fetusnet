python fetusnet.py \
    --mode=preprocess \
    --ds.sys="/media/yusuf/HDD 4TB/" \
    --ds.dataframe="sinMaternitat__fold0" \
    --prepro.save_dir="DATA_gtAffine_pad256" \
    --prepro.index_order="F" \
    --prepro.desired_size=[256,256,256] \
    --prepro.mode="'pad_gtAffine'" \