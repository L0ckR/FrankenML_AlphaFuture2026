#!/usr/bin/env python3
"""Frozen mixed text/table benchmark from the public Kaggle clothing reviews."""
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'.local_setup/external_benchmark'
PUBLISHER = 'https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews'
MIRROR = 'https://raw.githubusercontent.com/AFAgarap/ecommerce-reviews-analysis/master/Womens%20Clothing%20E-Commerce%20Reviews.csv'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    raw = BASE/'raw/clothing_reviews.csv'
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        with urllib.request.urlopen(MIRROR, timeout=40) as response:
            raw.write_bytes(response.read())
    frame = pd.read_csv(raw)
    if frame.shape != (23486, 11):
        raise ValueError('Unexpected source schema/row count; stop instead of silently changing the benchmark')
    original_rows = len(frame)
    frame = frame[frame['Review Text'].notna() & frame['Review Text'].str.strip().ne('')].copy()
    mapping = {'Unnamed: 0':'row_id', 'Clothing ID':'clothing_id', 'Age':'age',
               'Title':'title', 'Review Text':'review_text', 'Recommended IND':'recommended',
               'Division Name':'division', 'Department Name':'department', 'Class Name':'product_class'}
    frame = frame[list(mapping)].rename(columns=mapping).reset_index(drop=True)
    normalized = frame.review_text.str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()
    groups = pd.util.hash_pandas_object(normalized, index=False).to_numpy()
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=20261021)
    train_idx, test_idx = next(splitter.split(frame, frame.recommended, groups))
    assert not set(groups[train_idx]) & set(groups[test_idx])
    case = BASE/'cases/clothing_text'
    data = case/'data'
    data.mkdir(parents=True, exist_ok=False)
    train = frame.iloc[train_idx].copy()
    test = frame.iloc[test_idx].drop(columns='recommended').copy()
    train.to_csv(data/'train.csv', index=False)
    test.to_csv(data/'test.csv', index=False)
    sample = test[['row_id']].copy(); sample['recommended'] = .5
    sample.to_csv(data/'sample_submission.csv', index=False)
    records = []
    for column in frame:
        role = 'id' if column == 'row_id' else 'target' if column == 'recommended' else 'feature'
        dtype = 'numeric' if column in {'age','row_id','recommended'} else 'text' if column in {'title','review_text'} else 'category'
        records.append({'feature':column,'role':role,'dtype':dtype,
                        'description':'Free-form customer review language' if dtype=='text' else column,
                        'positive_class':'1' if role=='target' else ''})
    pd.DataFrame(records).to_csv(data/'data_dictionary.csv', index=False)
    (case/'task.md').write_text(
        '# Clothing recommendation from mixed text and tabular inputs\n\n'
        'Binary classification. Primary metric: ROC AUC. Target: `recommended`. '
        'Predict probabilities for positive class 1. Positive class: 1.\n'
        'The table includes free-form `title` and `review_text`, reviewer age and product categories. '
        'Use the supplied training observations to predict whether another review recommends the product. '
        'The rating and post-publication feedback count are deliberately unavailable.\n'
        'Inputs: `data/train.csv`, `data/test.csv`, `data/data_dictionary.csv`, `data/sample_submission.csv`.\n'
        'Write `submission.csv` with exactly columns `row_id,recommended`, preserving test row order; '
        'the recommended column must contain probabilities in [0, 1].\n', encoding='utf-8')
    labels = BASE/'evaluator/clothing_text.npz'; labels.parent.mkdir(exist_ok=True)
    np.savez_compressed(labels, y_true=frame.iloc[test_idx].recommended.to_numpy(),
                        row_ids=test.row_id.astype(str).to_numpy(dtype=str))
    metadata = {'name':'clothing_text','title':'Kaggle clothing reviews: text and structured inputs',
                'task_type':'classification','metric':'roc_auc','target':'recommended','id_columns':['row_id'],
                'output_kind':'binary_probability','positive_class':1,'class_labels':[0,1],
                'text_columns':['title','review_text'],'data_dir':'data',
                'split':{'kind':'stratified_group_holdout','seed':20261021,'fold':0,'n_splits':5,
                         'group_definition':'lowercased whitespace-normalized review body','text_group_overlap':0},
                'source_urls':[PUBLISHER,MIRROR], 'source_sha256':{'clothing_reviews.csv':sha(raw)},
                'source_license':'CC0, as stated by Kaggle dataset publisher',
                'n_original_rows':original_rows,'n_rows':len(frame),'n_train':len(train),'n_test':len(test),
                'n_features':len(test.columns)-1,
                'transforms':['Exclude missing/empty review bodies before splitting',
                              'Drop Rating to avoid an almost direct proxy of the recommendation',
                              'Drop Positive Feedback Count, which is measured after review publication',
                              'Rename columns; keep title/review text and structured product/reviewer features'],
                'limitations':['Random reviews, not unseen-product or chronological generalization',
                               'Public GitHub distribution; exact byte equivalence to inaccessible Kaggle download was not verified',
                               'Reference models are local baselines, not a reproduced leaderboard or SOTA result'],
                'data_sha256':{p.name:sha(p) for p in data.iterdir()},'task_sha256':sha(case/'task.md'),
                'evaluator_sha256':sha(labels),'outer_labels_visible_to_agent':False,
                'split_fixed_before_agent_run':True,'no_seed_or_parameter_selection':True}
    (case/'metadata.json').write_text(json.dumps(metadata, indent=2))
    source = ROOT/'experiments/external_benchmark_20261021/sources/text.json'
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(json.dumps(metadata, indent=2))
    print(json.dumps({'case':str(case),'train':len(train),'test':len(test),'features':metadata['n_features']}))


if __name__ == '__main__':
    main()
