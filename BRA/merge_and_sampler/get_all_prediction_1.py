#!/usr/bin/env python3
# -*- coding: utf-8 -*-



import os
import json
import argparse
from collections import defaultdict, Counter

import numpy as np 
from typing import List, Dict, Any, Tuple


def parse_filename(filename: str):
    """
    Parse filenames of the form:
      full_eval_dataset_{dataset_name_string}_this_fold_index_{this_fold_index}_ALL.json

    Returns:
      dataset_names: List[str]  (split on commas)
      fold_index: int
    """
    # Ensure filename starts with expected prefix
    prefix = "full_eval_dataset_"
    if not filename.startswith(prefix) or not filename.endswith("_ALL.json"):
        return None, None

    # Strip prefix and suffix
    core = filename[len(prefix) : -len("_ALL.json")]
    # core is now "{dataset_name_string}_this_fold_index_{fold_index}"
    parts = core.rsplit("_this_fold_index_", maxsplit=1)
    if len(parts) != 2:
        return None, None

    dataset_name_string, fold_str = parts
    try:
        fold_index = int(fold_str)
    except ValueError:
        return None, None

    dataset_names = dataset_name_string.split(",")
    return dataset_names, fold_index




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
    # > 0.7
    else:
        return 3


          


def main(input_root_path: str, save_root_path: str):
    # Ensure save_root_path exists
    os.makedirs(save_root_path, exist_ok=True)

    # Dictionary: dataset_name -> list of entries to merge
    dataset_to_entries: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    # List all files in input_root_path
    for fname in os.listdir(input_root_path):
        # 只记录json?
        if not fname.startswith("full_eval_dataset") or not fname.endswith("_ALL.json"):
            continue

        dataset_names, fold_index = parse_filename(fname)
        if dataset_names is None:
            continue

        fp = os.path.join(input_root_path, fname)
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, list):
                    print(f"Warning: {fname} does not contain a list of dicts.")
                    continue
        except Exception as e:
            print(f"Error reading {fname}: {e}")
            continue

        # If multiple datasets in one file, split by entry['source']
        if len(dataset_names) > 1:
            # Build temporary buckets for this file: source -> list of dicts
            temp_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for entry in data:
                # different source
                src = entry.get("source").replace('hirest_step_bias', 'hirest_step')
                if src is None:
                    continue
                temp_buckets[src].append(entry)

            # For each dataset in this multi-dataset file
            for ds in dataset_names:
                if ds in temp_buckets:
                    dataset_to_entries[ds].extend(temp_buckets[ds])
                else:
                    print(f"Warning: dataset '{ds}' not found among sources in {fname}.")
        else:
            # Single dataset file: append all entries under dataset_names[0]
            ds = dataset_names[0]
            dataset_to_entries[ds].extend(data)

    # Now, for each dataset_name, write merged JSON and compute stats
    for ds, entries in dataset_to_entries.items():
        
        # 还没inference完?
        # if ds == 'tacos': 
        #     continue
        out_fname = f"{ds}_ALL.json"
        out_fp = os.path.join(save_root_path, out_fname)
        try:
            with open(out_fp, "w", encoding="utf-8") as out_f:
                json.dump(entries, out_f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error writing {out_fp}: {e}")
            continue
        

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge and split full_eval_dataset JSONs by dataset")
    parser.add_argument(
        "--input_root_path",
        type=str,
        default='/eval_results/',
        help="Path containing 'full_eval_dataset_..._ALL.json' files to process",
    )
    parser.add_argument(
        "--save_root_path",
        type=str,
        default='gt_alignment_and_multiple_gt_all_predictions/',
        help="Directory where merged per-dataset JSONs will be saved",
    )
    args = parser.parse_args()
    main(args.input_root_path, args.save_root_path)
