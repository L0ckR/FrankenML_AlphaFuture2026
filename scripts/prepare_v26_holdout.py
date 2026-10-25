#!/usr/bin/env python3
"""Fixed source-only preparation for SGEMM and 20 Newsgroups; no model fitting."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import zipfile

import numpy as np
import pandas as pd
from sklearn.datasets._twenty_newsgroups import (
    strip_newsgroup_header, strip_newsgroup_footer, strip_newsgroup_quoting)

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261028
NAMES = ('sgemm_runtime', 'twenty_newsgroups_text')
NEWS_SHA = '8f1b2514ca22a5ade8fbb9cfa5727df95fa587f4c87b786e15c759fa66d95610'
PARAMETERS = ['MWG', 'NWG', 'KWG', 'MDIMC', 'NDIMC', 'MDIMA', 'NDIMB', 'KWI',
              'VWM', 'VWN', 'STRM', 'STRN', 'SA', 'SB']
TIMES = ['Run1 (ms)', 'Run2 (ms)', 'Run3 (ms)', 'Run4 (ms)']
CLASSES = ['alt.atheism', 'comp.graphics', 'comp.os.ms-windows.misc',
           'comp.sys.ibm.pc.hardware', 'comp.sys.mac.hardware', 'comp.windows.x',
           'misc.forsale', 'rec.autos', 'rec.motorcycles', 'rec.sport.baseball',
           'rec.sport.hockey', 'sci.crypt', 'sci.electronics', 'sci.med', 'sci.space',
           'soc.religion.christian', 'talk.politics.guns', 'talk.politics.mideast',
           'talk.politics.misc', 'talk.religion.misc']


def helper():
    path = ROOT / 'scripts/prepare_v25_holdout.py'
    spec = importlib.util.spec_from_file_location('_v26_fixed_data_serializer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hash_order(groups, purpose):
    return sorted(set(groups), key=lambda group: hashlib.sha256(
        f'{purpose}:{SEED}:{group}'.encode()).digest())


def sgemm_partition(X, *, maximum_groups=40000):
    h = helper()
    groups = h.exact_numeric_groups(X)
    selected = set(hash_order(groups, 'source_sample')[:maximum_groups])
    retained = np.flatnonzero(np.isin(groups, list(selected)))
    test_groups = set(hash_order(selected, 'outer_split')[:int(np.ceil(.2 * len(selected)))])
    test = retained[np.isin(groups[retained], list(test_groups))]
    train = retained[~np.isin(groups[retained], list(test_groups))]
    if set(groups[train]) & set(groups[test]):
        raise AssertionError('Feature-identical configurations cross the outer boundary')
    return train, test, groups


def clean_message(text):
    # Exact installed sklearn order, fixed before downloading the corpus.
    return strip_newsgroup_quoting(strip_newsgroup_footer(strip_newsgroup_header(text)))


def read_news(payload):
    rows = {'train': [], 'test': []}
    with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as archive:
        # Read compressed entries in physical order; sort the small decoded rows
        # afterwards. Random gzip seeks would repeatedly decompress the corpus.
        for member in archive:
            if not member.isfile():
                continue
            parts = member.name.split('/')
            if len(parts) != 3 or parts[0] not in {'20news-bydate-train', '20news-bydate-test'} \
                    or parts[1] not in CLASSES or not parts[2].isdigit():
                raise ValueError('Unexpected official archive path; do not infer a new dataset schema')
            if member.size > 2_000_000:
                raise ValueError('Unexpected oversized message')
            side = parts[0].removeprefix('20news-bydate-')
            text = archive.extractfile(member).read().decode('latin1')
            rows[side].append((member.name, clean_message(text), parts[1]))
    return {key: pd.DataFrame([(text, label) for _,text,label in sorted(value)],
        columns=['message', 'topic']) for key, value in rows.items()}


def sgemm(base, evaluator):
    h = helper(); source = base / 'raw/sgemm.zip'
    with zipfile.ZipFile(source) as archive:
        frame = pd.read_csv(io.BytesIO(archive.read('sgemm_product.csv')))
    if frame.shape != (241600, 18) or list(frame.columns) != PARAMETERS + TIMES:
        raise ValueError('Unexpected UCI440 source schema; no adaptive fallback')
    X = frame[PARAMETERS].copy()
    train, test, groups = sgemm_partition(X)
    y = frame[TIMES].mean(axis=1).to_numpy(dtype=float)
    if not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError('Original measured runtimes must be finite positive values')
    X['configuration_group'] = groups
    metadata = {'name': NAMES[0], 'title': 'SGEMM runtime regression on kernel parameters',
        'task_type': 'regression', 'metric': 'rmse', 'target': 'runtime_ms',
        'output_column': 'runtime_ms', 'output_kind': 'regression',
        'group_column': 'configuration_group', 'text_columns': [],
        'statement': 'Predict mean execution time in milliseconds from the 14 supplied kernel configuration parameters. '
                     'The four repeated runtime measurements define the target and are not predictors. '
                     'The evaluation metric is RMSE in raw milliseconds.',
        'source': {'provider': 'UCI Machine Learning Repository, dataset440',
            'page': 'https://archive.ics.uci.edu/dataset/440/sgemm+gpu+kernel+performance',
            'url': 'https://archive.ics.uci.edu/static/public/440/sgemm+gpu+kernel+performance.zip',
            'citation': 'Paredes and Ballester-Ripoll (2017), DOI10.24432/C5MK70', 'license': 'CC BY4.0',
            'source_sha256': {source.name: h.sha(source)}},
        'split': {'kind': 'x_only_sha256_sample_then_configuration_group_holdout', 'seed': SEED,
                  'seed_retries': 0, 'labels_used_for_split': False, 'source_rows': len(frame),
                  'maximum_sampled_groups': 40000, 'test_group_fraction': .2, 'group_overlap': 0,
                  'sampling_rule': 'First40000 unique predictor groups by SHA256(source_sample:seed:group). '
                                   'Firstceil(0.2*groups) by SHA256(outer_split:seed:group) become test.'},
        'transforms': ['Exact 14 source predictors, no fitted feature engineering',
                       'Target is the arithmetic mean of four source timing measurements',
                       'Whole exact-predictor groups are sampled/split without labels'],
        'limitations': ['One GPU/hardware context; held-out configurations, not transfer to new hardware',
                        'Fixed40000-group subset for the local budget; no full-corpus or global SOTA claim',
                        'Public historical corpus may be present in LLM pretraining']}
    description = {name: ('category' if name in {'STRM','STRN','SA','SB'} else 'numeric', 'feature',
                         'Original kernel configuration parameter, available before execution') for name in PARAMETERS}
    description['configuration_group'] = ('string', 'group', 'Exact predictor identity; validation only')
    result = h.save_case(base, evaluator, NAMES[0], X, y, train, test, metadata, description)
    result['metadata']['preparation_script_sha256'] = h.sha(__file__)
    return result


def news(base, evaluator):
    h = helper(); source = base / 'raw/20news-bydate.tar.gz'
    if h.sha(source) != NEWS_SHA:
        raise ValueError('20 Newsgroups source differs from the official sklearn archive identity')
    frames = read_news(source.read_bytes())
    train_source, test_source = frames['train'], frames['test']
    if (len(train_source),len(test_source)) != (11314,7532):
        raise ValueError('Unexpected by-date source partitions')
    keep, train_groups, test_groups = h.question_partition(train_source.message, test_source.message)
    frame = pd.concat([train_source.iloc[keep],test_source],ignore_index=True)
    y = frame.pop('topic').to_numpy(dtype=str)
    frame['message_group'] = np.concatenate([train_groups[keep],test_groups])
    train, test = np.arange(len(keep)),np.arange(len(keep),len(frame))
    metadata = {'name':NAMES[1], 'title':'Twenty Newsgroups topic classification from cleaned raw text',
        'task_type':'classification','metric':'macro_f1','target':'topic','output_column':'topic',
        'output_kind':'class_labels','class_labels':CLASSES,'group_column':'message_group','text_columns':['message'],
        'statement':'Classify the message into one of the 20 training topic labels. '
                    'message is raw text with metadata headers, signatures and quoted passages removed. '
                    'Predict the original string topic label. Paths, dates, authors and original message identifiers are not predictors.',
        'source':{'provider':'20 Newsgroups by-date corpus, Jason Rennie distribution',
            'page':'https://people.csail.mit.edu/jrennie/20Newsgroups/',
            'url':'https://people.csail.mit.edu/jrennie/20Newsgroups/20news-bydate.tar.gz',
            'identical_official_sklearn_mirror':'https://ndownloader.figshare.com/files/5975967',
            'documentation':'https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset',
            'source_sha256':{source.name:h.sha(source)},
            'license_note':'Public research corpus distributed by its maintainers; no additional redistribution license asserted.'},
        'split':{'kind':'official_bydate_with_predictor_only_duplicate_purge','seed':SEED,'seed_retries':0,
            'labels_used_for_split':False,'source_train_rows':len(train_source),'source_test_rows':len(test_source),
            'training_rows_purged_for_test_text_overlap':len(train_source)-len(keep),'outer_text_group_overlap':0},
        'transforms':['Latin1 decoding of official archive messages',
            'Installed sklearn strip_newsgroup_header, strip_newsgroup_footer, strip_newsgroup_quoting in that order',
            'Keep official test partition including empty cleaned messages; discard overlapping normalized-text groups only from train',
            'No semantic cleanup, tokenization, fitted features, author/date/filename predictors'],
        'limitations':['A text-only table, not a mixed text/numeric benchmark',
            'Heuristic quote/footer removal can leave empty messages or residual corpus artifacts',
            'Normalized duplicate groups do not guarantee removal of paraphrases or related threads',
            'One historical by-date split; not claimed absent from LLM pretraining']}
    result = h.save_case(base,evaluator,NAMES[1],frame,y,train,test,metadata,
        {'message':('text','feature','Message body after fixed metadata/quote/signature removal'),
         'message_group':('string','group','Normalized-message duplicate identity; validation only')})
    result['metadata']['preparation_script_sha256'] = h.sha(__file__)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--evaluator-root',type=Path,required=True)
    args=parser.parse_args();h=helper()
    selection= json.loads((args.base/'source_selection.json').read_text())
    downloads=json.loads((args.base/'download_receipt.json').read_text())
    if selection['new_cases'] != list(NAMES) or selection['seed'] != SEED:
        raise ValueError('Source preregistration changed')
    for row in downloads['downloads']:
        if h.sha(row['path']) != row['sha256']:raise ValueError('Downloaded source identity changed')
    amendment=args.base/'schema_amendment.json'
    if selection['preparer_sha256'] != h.sha(__file__):
        correction=json.loads(amendment.read_text())
        if correction['corrected_preparer_sha256'] != h.sha(__file__) or correction['source_selection_sha256'] != h.sha(args.base/'source_selection.json'):
            raise ValueError('Unsealed data preparation change')
    start_path=args.base/('preparation_started_'+h.sha(__file__)[:12]+'.json')
    h.write_new(start_path,{'created_utc':datetime.now(timezone.utc).isoformat(),
        'preparer_sha256':h.sha(__file__),'serializer_sha256':h.sha(ROOT/'scripts/prepare_v25_holdout.py'),
        'source_selection_sha256':h.sha(args.base/'source_selection.json'),
        'download_receipt_sha256':h.sha(args.base/'download_receipt.json'),'models_run':False,'outer_labels_read_after_seal':False})
    cases={name:prepare(args.base,args.evaluator_root) for name,prepare in zip(NAMES,(sgemm,news))}
    h.write_new(args.base/'data_manifest.json',{'schema_version':1,'seed':SEED,'cases':cases,
        'models_run_during_preparation':False,'provider_calls':0,'preparation_script_sha256':h.sha(__file__),
        'source_selection_sha256':h.sha(args.base/'source_selection.json'),
        'preparation_started':str(start_path.resolve()),'schema_amendment_sha256':h.sha(amendment) if amendment.exists() else None,
        'outer_labels_reopened_after_sealing':False,'selection_based_on_agent_performance':False})
    print(json.dumps({'manifest':str(args.base/'data_manifest.json'),
        'sha256':h.sha(args.base/'data_manifest.json'),
        'rows':{name:{k:row['metadata'][k] for k in ('train_rows','test_rows')} for name,row in cases.items()},
        'fits':0,'api_calls':0}))


if __name__=='__main__':main()
