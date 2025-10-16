# labels.py

import numpy as np

from collections import Counter

import pandas as pd 


def get_iou_label(iou_list):
    """

    """
    
    arr = np.array(iou_list)
    if np.all(arr == 0):
        return 0
    max_iou = arr.max()
    
    cnt = np.sum(arr >= 0.7)
    # [0]
    # [0 - 0.3]
    if max_iou <= 0.3:
        return 1
    # [0.3, 0.7]

    elif max_iou <= 0.7 and cnt <= 1:
        return 2

    else:
        return 3
    

def label_examples(example_list, print_flag=False):
    """

    """

    durations = np.array([ex['durations'] for ex in example_list], dtype=float)
    span_lens = np.array([ex['solution'][1] - ex['solution'][0] for ex in example_list], dtype=float)
    span_ratios = span_lens / durations


    stats = {}
    for name, arr in [('durations', durations), ('span_len', span_lens), ('span_ratio', span_ratios)]:
        stats[name] = {
            'mean': float(arr.mean()),
            'std': float(arr.std(ddof=0)),
            'min': float(arr.min()),
            'max': float(arr.max()),
        }


    keys = {}
    for name in ['durations', 'span_len', 'span_ratio']:
        m = stats[name]['mean']
        m1 = m / 2
        s = stats[name]['std']
        keys[name] = [
            f"< {m1:.2f}" ,
            f"{m1:.2f} - {m:.2f}",
            f"{m:.2f} - {m + s:.2f}",
            f">= {m + s:.2f}"
        ]

    # IOU keys
    iou_keys = [
        'iou_max = 0',
        'iou_max <= 0.3',
        'iou_max <= 0.7',
        'iou_max multiple >=_0.7',
        
    ]
    keys['init_iou_list'] = iou_keys



    def get_quartile_label(x, arr_mean, arr_std, arr_min, arr_max):
        if x < arr_mean / 2:
            return 0
        elif x < arr_mean:
            return 1
        elif x < arr_mean + arr_std:
            return 2
        else:
            return 3


    # added duration_labe, span_len_label, span_ratio_label and init_iou_list_label
    
    for i, ex in enumerate(example_list):
        d = durations[i]
        sl = span_lens[i]
        sr = span_ratios[i]


        iou_list = ex['init_iou_list']
        
        ex['init_iou_list_label'] = get_iou_label(iou_list)

    stats_counter = {
        k : {kk: round(vv / len(example_list), 3) for kk, vv in Counter([x[k] for x in example_list]).items()}
        for k in ['duration_label', 'span_len_label', 'span_ratio_label', 'init_iou_list_label']
    }
    if print_flag:
        print('\nstats')
        print(stats)
        
        print('\nkeys')
        print(keys)
        
        print('\nstate counter')
        for k in stats_counter:
            print('\nkey=%s----' % k)
            print({kk: stats_counter[k][kk] for kk in sorted(stats_counter[k])})
    
    # compute_stats(example_list, print_flag=print_flag)
    
    #####
    # print_sub_indices for long video + hard example
    # print_subset_indices(example_list)
    
    return stats, keys, example_list

def print_subset_indices(example_list):
    """

    """

    subsets = {label: [] for label in range(4)}

    subsets_internvid_vtime = {label: [] for label in range(4)}
    

    for idx, example in enumerate(example_list):
        label = example.get('init_iou_list_label')
        duration = example.get('durations')
        if label in subsets_internvid_vtime and duration > 100 and example['source'] in ['internvid_vtime']:
            subsets_internvid_vtime[label].append(idx)

        if label in subsets and duration > 100 and example['source'] not in ['internvid_vtime']:
            subsets[label].append(idx)


    # 
    for label in range(4):
        indices = subsets[label][:30]  
        print(f"Label {label} (durations>100) indices (up to 30) non internvid_vtime: total({len(subsets[label])})")
        print(indices)
        print('-' * 50)
        
        indices = subsets_internvid_vtime[label][:30] 
        print(f"Label {label} (durations>100) indices (up to 30) internvid_vtime: total({len(subsets_internvid_vtime[label])})")
        print(indices)
        print('-' * 50)
        
# Example function to compute statistics on data_list
def compute_stats(data_list, print_flag=False):
    """
    Compute mean, min, and max of durations, span_len, and span_ratio
    grouped by init_iou_list_label.

    Args:
        data_list (List[Dict]): List of dictionaries, each containing keys:
            - durations (float)
            - span_len (float)
            - span_ratio (float)
            - init_iou_list_label (hashable)

    Returns:
        pandas.DataFrame: Multi-index DataFrame with statistics for each label.
    """
    # Convert list of dicts to DataFrame
    # ex['solution'][1] - ex['solution'][0]
    
    if print_flag:
        print('\ndata list')
        print(len(data_list))
        print(data_list[:3])
        
    df = pd.DataFrame([{k: x[k] for k in ['durations', 'solution', 'init_iou_list_label']} for x in data_list])

    if print_flag:
        print('\ndf')
        print(df.shape)
        print(df.head(5))
        
    df['span_len'] = df['solution'].apply(lambda sol: sol[1] - sol[0])
    df['span_ratio'] = df['span_len'] / df['durations']
    
    # Ensure required columns exist
    required_cols = ['durations', 'span_len', 'span_ratio', 'init_iou_list_label']
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required keys in data_list: {missing}")

    # Group by the label
    grouped = df.groupby('init_iou_list_label')

    # Aggregate statistics
    stats = grouped.agg({
        'durations': ['mean', 'min', 'max'],
        'span_len': ['mean', 'min', 'max'],
        'span_ratio': ['mean', 'min', 'max']
    })

    # Rename columns for clarity
    stats.columns = ['_'.join(col).strip() for col in stats.columns.values]
    stats = stats.reset_index()

    if print_flag:
        print('\nstas')
        print(stats)
        print(stats.to_dict())
        
    return stats

if __name__ == "__main__":
    # test
    example_list = [
        {'durations': 10, 'solution': [2, 5], 'init_iou_list': [0.0, 0.0]},
        {'durations': 20, 'solution': [0, 10], 'init_iou_list': [0.2, 0.3, 0.8]},
        {'durations': 15, 'solution': [5, 8], 'init_iou_list': [0.9]},
        # ……
    ]
    stats, keys, updated = label_examples(example_list)
    print("Stats:", stats)
    
    print('\nkeys')
    print(keys)
    
    for ex in updated:
        print(ex)
