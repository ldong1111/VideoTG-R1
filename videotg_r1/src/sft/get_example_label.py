# labels.py

import numpy as np

from collections import Counter

import pandas as pd 


def get_iou_label(iou_list):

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


    iou_keys = [
        'iou_max = 0',
        'iou_max <= 0.3',
        'iou_max <= 0.7',
        'iou_max multiple >=_0.7',
        
    ]
    keys['init_iou_list'] = iou_keys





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


    return stats, keys, example_list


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
