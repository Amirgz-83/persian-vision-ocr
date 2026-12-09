"""Regression tests for split integrity and allocation failures."""
import pandas as pd
import pytest
from src.splitting import calculate_quotas, create_splits, validate_splits


@pytest.mark.parametrize('counts,target,message', [({}, 0, 'Invalid sampling'), ({'plain': 1}, -1, 'Invalid sampling'), ({'plain': 1}, 2, 'Target exceeds')])
def test_invalid_quota(counts, target, message):
    with pytest.raises(ValueError, match=message):
        calculate_quotas(counts, target)


def test_largest_remainder_tie():
    assert calculate_quotas({'z': 1, 'a': 1}, 1) == {'z': 0, 'a': 1}


def sample():
    return pd.DataFrame({'image_id': [1, 2], 'ground_truth': ['متن اول', 'متن دوم'], 'background_group': ['plain', 'plain']})


@pytest.mark.parametrize('sizes,message', [(None, 'Requested splits exceed'), ({'reserve': 1}, 'Reserve is assigned'), ({'pilot': -1}, 'Invalid split size'), ({'pilot': 3}, 'Requested splits exceed')])
def test_invalid_split_sizes(sizes, message):
    with pytest.raises(ValueError, match=message):
        create_splits(sample(), split_sizes=sizes)


@pytest.mark.parametrize('case,message', [('missing_column', 'Required columns'), ('duplicate', 'Duplicate image IDs'), ('null', 'Missing required values'), ('blank', 'Empty text group')])
def test_invalid_records(case, message):
    df = sample()
    if case == 'missing_column':
        df = df.drop(columns='ground_truth')
    elif case == 'duplicate':
        df.loc[1, 'image_id'] = 1
    elif case == 'null':
        df.loc[1, 'ground_truth'] = None
    else:
        df.loc[1, 'ground_truth'] = '  '

    with pytest.raises(ValueError, match=message):
        create_splits(df, split_sizes={'pilot': 1})


def test_indivisible_group_fails_without_leakage():
    df = sample()
    df['ground_truth'] = 'متن یکسان'
    with pytest.raises(RuntimeError, match='Unable to fill pilot: plain'):
        create_splits(df, split_sizes={'pilot': 1})


@pytest.mark.parametrize('splits,ids,message', [(['unknown','reserve'], [1,2], 'Unexpected split name'), (['reserve','reserve'], [1,2], 'Invalid size'), (['pilot','reserve'], [1,1], 'Image overlap')])
def test_manifest_validation(splits, ids, message):
    df = pd.DataFrame({'split': splits, 'image_id': ids, 'text_group': ['a','b']})
    with pytest.raises(ValueError, match=message):
        validate_splits(df, {'pilot': 1})
