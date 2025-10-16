#!/usr/bin/env python3
"""
sampler.py

This script performs sampling on datasets based on specified metrics. For each dataset in the
input list, it reads a JSON file of examples, applies multiple sampling methods, and saves:
  1. The list of sampled QIDs.
  2. The list of sampled example dicts.

Usage:
    python sampler.py <dataset_list_string> <source_root_path> <save_root_path>

Arguments:
    dataset_list_string: Comma-separated list of dataset names (e.g., "dataset1,dataset2").
    source_root_path: Path to the directory containing the `<dataset>_ALL.json` files.
    save_root_path: Root path where sampled indices and examples will be saved.

Outputs (for each dataset and each sampling method):
    <save_root_path>/sampled_index/<dataset>_<method>.json     # List of sampled qids
    <save_root_path>/sampled_example/<dataset>_<method>.json   # List of sampled example dicts
"""

import os
import sys
import json
import math
import random

import numpy as np 
def ensure_dir(path):
    """Create directory if it doesn't exist."""
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def load_json(path):
    """Load a JSON file and return the parsed object."""
    with open(path, 'r',) as f:
        return json.load(f)

def save_json(obj, path):
    """Save an object as JSON to the specified path."""
    with open(path, 'w', ) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def exp_score(multi_pred):
    """
    Compute the ranking score for multiple_gt_pred using:
        exp(-1.386 * multiple_gt_pred)
    """
    return math.exp(-1.386 * multi_pred)

def sample_by_method(data, dataset_name, method, sample_count, alpha=0.5):
    """
    Given a list of example dicts `data`, apply one of the six sampling methods, and return
    a list of sampled example dicts. If the "exact-match" subset has >= sample_count, sample
    uniformly from it. Otherwise, rank the entire `data` by the appropriate metric and take
    the top `sample_count`.

    method must be one of:
        'gt_eq_1'
        'multi_eq_0'
        'gt1_multi0'
        'gt_ge_0.5_multi_le_0.3'
        'gt_ge_0.5'
        'multi_le_0.3'
    """
    # Define the "exact-match" condition and ranking function for each method
    
    if method == 'random':
        
        output = random.sample(data, sample_count)
        
        return output
    
    
    if method == 'gt_eq_1':
        condition = lambda ex: ex.get('gt_alignment_pred', 0) == 1.0
        rank_fn = lambda ex: ex.get('gt_alignment_pred', 0)
    elif method == 'multi_eq_0':
        condition = lambda ex: ex.get('multiple_gt_pred', 0) == 0.0
        rank_fn = lambda ex: exp_score(ex.get('multiple_gt_pred', 0))
    elif method == 'gt1_multi0':
        condition = lambda ex: (
            ex.get('gt_alignment_pred', 0) == 1.0
            and ex.get('multiple_gt_pred', 0) == 0.0
        )
        rank_fn = lambda ex: alpha * ex.get('gt_alignment_pred', 0) + \
                             (1 - alpha) * exp_score(ex.get('multiple_gt_pred', 0))
    elif method == 'gt_ge_0.5_multi_le_0.3':
        condition = lambda ex: (
            ex.get('gt_alignment_pred', 0) >= 0.5
            and ex.get('multiple_gt_pred', 0) <= 0.3
        )
        rank_fn = lambda ex: alpha * ex.get('gt_alignment_pred', 0) + \
                             (1 - alpha) * exp_score(ex.get('multiple_gt_pred', 0))
    elif method == 'gt_ge_0.5':
        condition = lambda ex: ex.get('gt_alignment_pred', 0) >= 0.5
        rank_fn = lambda ex: ex.get('gt_alignment_pred', 0)
    elif method == 'multi_le_0.3':
        condition = lambda ex: ex.get('multiple_gt_pred', 0) <= 0.3
        rank_fn = lambda ex: exp_score(ex.get('multiple_gt_pred', 0))
    elif method == 'multi_le_0.5':
        # new, multi_le_0.5
        condition = lambda ex: ex.get('multiple_gt_pred', 0) <= 0.5
        rank_fn = lambda ex: exp_score(ex.get('multiple_gt_pred', 0))
    elif method == 'multi_le_0.1':
        # new, multi_le_0.1
        condition = lambda ex: ex.get('multiple_gt_pred', 0) <= 0.1
        rank_fn = lambda ex: exp_score(ex.get('multiple_gt_pred', 0))
    else:
        raise ValueError(f"Unsupported method: {method}")

    # 1) Filter the "exact-match" subset
    subset = [ex for ex in data if condition(ex)]
    
    
    if len(subset) >= sample_count:
        # Sample uniformly from subset
        
        output = random.sample(subset, sample_count)
    else:
        # 2) Need to rank entire data by rank_fn, take top sample_count
        sorted_data = sorted(data, key=rank_fn, reverse=True)
        output = sorted_data[:sample_count]
        
    print('\ndataset: %s, method: %s, subset/required num: %d/%d=%.3f, Original gt_alignment_score: %.3f, multi_gt_pred_score: %.3f || Sampled ave gt_alignment_score: %.3f, multi_gt_pred_score: %.3f' % (
        dataset_name,
        method,
        len(subset),
        len(data),
        len(subset) / len(data),
        np.mean([x['gt_alignment_pred'] for x in data]),
        np.mean([x['multiple_gt_pred'] for x in data]),
        
        np.mean([x['gt_alignment_pred'] for x in output]),
        np.mean([x['multiple_gt_pred'] for x in output]),
    ))
    
    return output 

def main(sample_ratio=0.1):
    # if len(sys.argv) != 4:
    #     print("Usage: python sampler.py <dataset_list_string> <source_root_path> <save_root_path>")
    #     sys.exit(1)

    # dataset_list_string = sys.argv[1]
    # source_root = sys.argv[2]
    # save_root = sys.argv[3]

    dataset_list_string = 'qvhighlights,didemo,tacos,queryd,hirest_grounding,hirest_step,cosmo_cap,internvid_vtime'

    source_root = '../gt_alignment_and_multiple_gt_all_predictions'
    save_root = '../gt_align_and_multi_gt_sampled_qid_and_samples'
    
    # Split dataset_list_string into individual dataset names
    dataset_list = [name.strip() for name in dataset_list_string.split(',') if name.strip()]

    # Define sampling methods as a list (no keys 'a','b',etc.)
    methods = [
        'gt_eq_1',
        'multi_eq_0',
        # 'gt1_multi0',
        'gt_ge_0.5_multi_le_0.3',
        'gt_ge_0.5',
        # 'multi_le_0.3',
        # 'multi_le_0.5',
        'random',
        'multi_le_0.3',
        'multi_le_0.5',
        'multi_le_0.1',

    ]

    # Prepare output directories
    index_out_dir = os.path.join(save_root, 'sampled_index')
    example_out_dir = os.path.join(save_root, 'sampled_example')
    ensure_dir(index_out_dir)
    ensure_dir(example_out_dir)

    for dataset_name in dataset_list:
        # 1) Load the dataset JSON
        json_path = os.path.join(source_root, f"{dataset_name}_ALL.json")
        if not os.path.isfile(json_path):
            print(f"[Warning] File not found: {json_path}. Skipping dataset '{dataset_name}'.")
            continue

        data = load_json(json_path)
        total_count = len(data)
        sample_count = int(total_count * sample_ratio)  # 10% of the dataset
        if sample_count <= 0:
            print(f"[Info] Dataset '{dataset_name}' has fewer than 10 examples; sample_count=0. Skipping sampling.")
            continue

        # For reproducibility, you may set a random seed here if desired:
        # random.seed(42)

        # 2) For each sampling method, sample and save outputs
        for method in methods:
            sampled = sample_by_method(data, dataset_name, method, sample_count, alpha=0.5)

            # Extract QID list
            sampled_qids = [ex.get('qid') for ex in sampled]
            
            # Save QIDs
            index_out_path = os.path.join(index_out_dir, f"sample_ratio_{sample_ratio}_{dataset_name}_{method}.json")
            save_json(sampled_qids, index_out_path)

            # Save sampled examples
            example_out_path = os.path.join(example_out_dir, f"sample_ratio_{sample_ratio}_{dataset_name}_{method}.json")
            save_json(sampled, example_out_path)

            print(f"[Saved] Dataset '{dataset_name}', sample_ratio: {sample_ratio}, Method '{method}':")
            print(f"  - {len(sampled_qids)} qids -> {index_out_path}")
            print(f"  - {len(sampled)} examples -> {example_out_path}")


if __name__ == "__main__":
    
    for sample_ratio in [0.1]:
        main(sample_ratio)

