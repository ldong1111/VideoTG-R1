# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import os
import re
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional

from datasets import load_dataset, load_from_disk, Dataset, DatasetDict
from transformers import Qwen2VLForConditionalGeneration

# from math_verify import parse, verify
from src.open_r1.trainer import Qwen2VLGRPOTrainer_Video as Qwen2VLGRPOTrainer
from src.open_r1.trainer import Qwen2VLGRPOVLLMTrainer_Video as Qwen2VLGRPOVLLMTrainer
from trl import GRPOConfig, GRPOTrainer, ModelConfig, ScriptArguments, TrlParser, get_peft_config
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
import torch
import json
import random

# import dataset loader
from src.open_r1.get_multi_source_dataset_for_train import dataset_sampler


from src.open_r1.dist_utils import init_dist


# 
from src.open_r1.get_sub_video_clip_and_new_gt_start_end import get_new_video_start_end_and_new_gt_start_end


# 
# from transformers.trainer_pt_utils import get_global_step
import torch.distributed as dist

import math

@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'iou', 'format'.
    """

    reward_funcs: list[str] = field(
        default_factory=lambda: ["iou"],
        metadata={"help": "List of reward functions. Possible values: 'iou', 'format'"},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image"},
    )

    train_data_path: str = field(
        default="/share/wy/Video/Charades/charades_annotation/train.json",
        metadata={"help": "Path to the training data JSON file."},
    )
    eval_data_path: str = field(
        default="/share/wy/Video/Charades/charades_annotation/val.json",
        metadata={"help": "Path to the evaluation data JSON file."},
    )

    video_folder: str = field(
        default="/share/wy/Video/Charades/Charades_v1",  # Replace with your actual video folder path
        metadata={"help": "Path to the folder containing video files."},
    )
    preprocessed_data_path: Optional[str] = field( # Add preprocessed_data_path argument
        default="",
        metadata={"help": "Path to the preprocessed dataset directory. If provided, load preprocessed data instead of raw videos."},
    )

    # dataset_name_list='qvhighlights,didemo,tacos,queryd,hirest_grounding,hirest_step,cosmo_cap,internvid_vtime', sample_method='random', sample_ratio=0.1

    dataset_name_list: str = field(
        default='qvhighlights,didemo,tacos,queryd,hirest_grounding,hirest_step,cosmo_cap,internvid_vtime', 
    )
    sample_method: str = field(
        default="random", 
    )
    sample_ratio: float = field(
        default=0.1, 
    )
    
    max_frames: int = field(
        default=384, 
    )
    
    '''
    train_dataset.disturb_ratio = 0.5
    train_dataset.min_sub_video_duration = 50
    train_dataset.min_sub_video_ratio = 0.25
    
    disturb_ratio=0.5, min_sub_video_duration=50, min_sub_video_ratio=0.3, max_sub_video_ratio=1, disturb_video_type='iou<=0.3'
    '''
    
    disturb_ratio: float = field(
        default=0.5, 
    )
    
    min_sub_video_duration: float = field(
        default=50, 
    )

    min_sub_video_ratio: float = field(
        default=50, 
    )
    
    fine_to_coarse_warmup_ratio: float = field(
        default=50, 
    )

    disturb_video_type: str = field(
        default='iou<=0.3', 
    )
    
    # sub_video_ratio_warmup_stride
    sub_video_ratio_warmup_stride: float = field(
        default=0.2, 
    )
    
def parse_timestamp_output(output_string):
    """Parses timestamp output, similar to the example code."""
    # 1. Find all <answer>...</answer> blocks.
    answer_matches = re.findall(r"<answer>(.*?)</answer>", output_string, re.DOTALL)

    if not answer_matches:
        return None  # No <answer> tags found.

    # 2. Use the content of the *last* <answer> block.
    last_answer_content = answer_matches[-1]
    # print('last_answer_content:', last_answer_content)

    matches = re.findall(r"(\d+\.?\d*) (to|and) (\d+\.?\d*)", last_answer_content, re.IGNORECASE)
    if not matches:
        return None
    last_match = matches[-1]
    start_time = float(last_match[0])
    end_time = float(last_match[2])
    return start_time, end_time

def iou_timestamp_reward(completions, solution, durations, **kwargs): # Modified reward function name and arguments
    """Reward function that calculates IoU between predicted and ground truth timestamps."""
    # print(completions, solution, durations)
    # contents = [completion[0]["content"] for completion in completions]
    rewards = []
    # print(completions, solution, durations, **kwargs)
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol, duration in zip(completions, solution, durations): # Added video_durations
        reward = 0.0
        parsed_times = parse_timestamp_output(content)
        start_time, end_time = 0, 0
        gt_start, gt_end = sol
        # s, e = gt_start / duration, gt_end / duration
        s, e = gt_start, gt_end
        if parsed_times:
            start_time, end_time = parsed_times
            from_number = start_time
            to_number = end_time

            intersection = max(0, min(to_number, e) - max(from_number, s))
            union = max(to_number, e) - min(from_number, s)
            if union > 0:
                iou = intersection / union   # 0.1 0.3
            else:
                # debug 0519
                iou = 0
                
            reward = iou

        print('gt second:', gt_start, gt_end)
        print('pred second:', start_time, end_time)
        print(f"------------- {current_time} IoU reward: {reward} -------------\n")

        rewards.append(reward)


    return rewards


def format_reward(completions, **kwargs):
    """Reward function that checks if the completion has a specific format."""
    pattern = re.compile(r'<think>.*?</think>\s*<answer>.*?</answer>', re.DOTALL)
    matches = [re.fullmatch(pattern, content.strip()) for content in completions]
    # print('matches:', matches)
    return [1.0 if match else 0.0 for match in matches]


reward_funcs_registry = {
    "iou": iou_timestamp_reward, # Modified registry to use iou_timestamp_reward
    "format": format_reward,
}

def parse_times_from_filename(filename: str, print_flag=False) -> tuple[float, float]:

    base = os.path.splitext(filename)[0]

    parts = base.split('_')
    if len(parts) < 2:
        raise ValueError(f"{filename}")
    
    # 假设最后两个字段就是时间戳
    start_str = parts[-2]
    end_str   = parts[-1]
    
    def _time_str_to_seconds(t: str) -> float:

        segs = t.split(':')
        if len(segs) != 4:
            raise ValueError(f"{t}")
        
        hours = int(segs[0])
        mins  = int(segs[1])
        secs  = int(segs[2])
        ms    = int(segs[3])  
        
        total_seconds = hours * 3600 + mins * 60 + secs + (ms / 1000.0)
        return total_seconds
    
    start_sec = _time_str_to_seconds(start_str)
    end_sec   = _time_str_to_seconds(end_str)
    
    if print_flag:
        print('\nParse vid_start_end')
        print(
            {
                'file_name': filename,
                'start,end': [start_sec, end_sec],
            }
        )
    return start_sec, end_sec

def load_json_dataset(dataset_name_list, sample_method, sample_ratio, max_frames, min_sub_video_ratio, num_epochs, warmup_ratio, sub_video_ratio_warmup_stride): # Modified to accept preprocessed_data_path
    def create_dataset_from_json(dataset_name_list='qvhighlights,didemo,tacos,queryd,hirest_grounding,hirest_step,cosmo_cap,internvid_vtime', sample_method='random', sample_ratio=0.1, max_frames=512, num_epochs=2, warmup_ratio=0.3, min_sub_video_ratio=0.3, sub_video_ratio_warmup_stride=0.2):

        
        print('\ndataset name list: %s' % (
            dataset_name_list,
        ))
        print('\nsample_method: %s, sample_ratio: %.3f' % (
            sample_method,
            sample_ratio
        ))
        
        print('\nmax_frames: %d' % (
            max_frames
        ))
        examples = dataset_sampler(dataset_name_list, sample_method, sample_ratio)

        print('\nexamples')
        print(len(examples))
        print(examples[:5])
        
        dataset = Dataset.from_list(examples)

        example = dataset[[0]]

        # return example
        data_to_return = {k: v for k, v in example.items()} # Create a copy to avoid modifying original dataset

        

        if dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
        else:
            world_size = 1
        
        # 2)  total_step = len(dataset) * num_epochs
        total_steps = int(len(dataset) * num_epochs / world_size)
        
        warmup_steps = int(total_steps * warmup_ratio) 
        
        print('\nnum_epochs: %d, warmup_ratio: %.3f, sub_video_ratio_warmup_stride: %.2f' % (
            num_epochs,
            warmup_ratio,
            sub_video_ratio_warmup_stride,
        ))
        print('\nworld_size: %d' % (world_size))
        print('\ntotal_steps: %d' % (
            total_steps,
        ))

        #  start_ratio
        dataset._step_counter = 0.0
        dataset._world_size = world_size
        dataset._total_steps = total_steps
        dataset._warmup_steps = warmup_steps
        dataset._start_ratio = min_sub_video_ratio 

        dataset._step_stride = sub_video_ratio_warmup_stride
        # print(data_to_return
        # import pdb;pdb.set_trace()

        messages = [{"role": "user", "content": [{"type": "video", "video": example["preprocessed_path"][0], "total_pixels": 3584 * 28 * 28, "min_pixels": 16 * 28 *28, "max_frames": max_frames, 'video_start': 1, 'video_end': 2, 'print_flag': True},]}]
        # breakpoint()
        # import pdb;pdb.set_trace()
        # image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
        image_inputs, video_inputs, video_kwargs = process_vision_info([messages], return_video_kwargs=True)
        def __getitem__(self, idx): # Define getitem within the scope where dataset is available
            # idx = idx[0]

            example = dataset[idx]
            

            this_solution = example['solution'][0]
            if this_solution[1] <= this_solution[0]:
                print('\nmeeting bad data, gt_start >= gt_end----------------------')
                print(example)
                
                # idx is a list...
                print(idx)
                idx = [idx[0]  + 1]
                return self.__getitem__(idx)
                
            # print(idx)
            # print(f'example:{example}')
            # return example
            # breakpoint()
            data_to_return = {k: v for k, v in example.items()} # Create a copy to avoid modifying original dataset

            dataset._step_counter += 1.0 
            
            # ----  ratio ----
            if dataset._step_counter <= dataset._warmup_steps:
                # start_ratio → 1
                p = dataset._step_counter / dataset._warmup_steps
                linear_ratio = dataset._start_ratio + (1.0 - dataset._start_ratio) * p
                

                # 
                start = dataset._start_ratio
                stride = dataset._step_stride

                # 
                idx = math.floor((linear_ratio - start) / stride)
                assert idx >= 0
                
                #  1.0
                ratio = min(start + idx * stride, 1.0)
                    
            else:
                ratio = 1.0


            dataset.min_sub_video_ratio = ratio

            min_sub_video_ratio = dataset.min_sub_video_ratio
            
            if dataset.print_flag:
                key_list = [
                    '_step_counter',
                    '_warmup_steps',
                    '_start_ratio'
                ]
                print('\nupdate min_sub_video_ratio----')
                print(
                    {
                        k: getattr(dataset, k) for k in key_list
                    }
                )
                
                print('\nratio')
                print(ratio)
                

                
            if example["preprocessed_path"] != "": # Check if preprocessed path exists
                try:
                    print_flag = dataset.print_flag
                    
                    init_iou_list_label = data_to_return['init_iou_list_label'][0]
                    
                    if print_flag:
                        print('\ndata_to_return')
                        print(data_to_return)
                        
                        # disturb_ratio, min_sub_video_duration, min_sub_video_ratio, max_sub_video_ratio, disturb_video_type
                        print(
                            {
                                'dataset.disturb_video_type': dataset.disturb_video_type,
                                'datasets.min_sub_video_ratio': min_sub_video_ratio,
                                'dataset.min_sub_video_duration': dataset.min_sub_video_duration,
                                'dataset.disturb_ratio': dataset.disturb_ratio,
                                
                            }
                        )
                    
                    print('\nmin_sub_video_ratio: %.3f' % (
                        min_sub_video_ratio,
                    ))
                    if dataset.disturb_video_type == 'iou<=0.3' and init_iou_list_label in [0, 1]:
                        this_disturb_flag = True
                    elif dataset.disturb_video_type == 'all':
                        this_disturb_flag = True
                    else:
                        # raise NotImplementedError
                        this_disturb_flag = False
                        
                    if print_flag:
                        print('\nthis_disturb_flag: %d' % (
                            this_disturb_flag,
                        ))
                    duration = data_to_return['durations'][0]

                    if min_sub_video_ratio < 1 and this_disturb_flag and duration > dataset.min_sub_video_duration:
                        '''
                        use disturb, hard  long video
                        
                        '''
                        this_disturb_flag = True
                        
                        p = random.random() < dataset.disturb_ratio

                        # debug print
                        if dataset.print_flag:
                            p = 1
                            
                        
                    else:
                        # easy, short_video
                        # using disturb
                        p = 0
                    
                    if print_flag:
                        print('\np: %.1f' % p)
                        
                    if not p: 
                        video_name = example['preprocessed_path'][0].split('/')[-1]
                        if ':' not in  video_name:
                            print("preprocessed_path:", example["preprocessed_path"])
                            messages = [{"role": "user", "content": [{"type": "video", "video": example["preprocessed_path"][0], "total_pixels": 3584 * 28 * 28, "min_pixels": 16 * 28 * 28, "max_frames": max_frames},]}]
                        else:
                            # for internvid vtime..
                            video_start, video_end = parse_times_from_filename(video_name,)
                            print("preprocessed_path: %s, video_start-end: %.1f - %.1f" % (
                                example["preprocessed_path"],
                                video_start,
                                video_end,
                                ) )
                            messages = [{"role": "user", "content": [{"type": "video", "video": example["preprocessed_path"][0], "total_pixels": 3584 * 28 * 28, "min_pixels": 16 * 28 * 28, "max_frames": max_frames, 'video_start': video_start, 'video_end': video_end},]}]
                    else:
                        video_name = example['preprocessed_path'][0].split('/')[-1]
                        if ':' not in  video_name:
                            video_start, video_end = None, None
                        else:
                            # for internvid vtime..
                            video_start, video_end = parse_times_from_filename(video_name,)
                        
                        # start, end, duration, min_interval_len, sub_interval_ratio, video_start, video_end, print_flag=False
                        '''
                        'source': anno['source'],
                        'problem': anno['query'],
                        'solution': anno['span'],
                        'video_path': anno['video_path'],  # not used
                        'preprocessed_path': anno['video_path'],
                        'durations': anno['duration'],
                        '''
                        new_video_start, new_video_end, new_gt_start, new_gt_end = get_new_video_start_end_and_new_gt_start_end(
                            start=data_to_return['solution'][0][0],
                            end=data_to_return['solution'][0][1],
                            duration=data_to_return['durations'][0],
                            min_interval_len=dataset.min_sub_video_duration,
                            sub_interval_ratio=min_sub_video_ratio,
                            video_start=video_start,
                            video_end=video_end,
                            print_flag=dataset.print_flag
                        )
                        
                        # update gt_interval
                        # list of span, list len = 1
                        data_to_return['solution'] = [
                            [new_gt_start, new_gt_end]
                        ]
                        if print_flag:
                            print('\nupdate data_to_return solution--')
                            print(data_to_return)
                            
                        messages = [{"role": "user", "content": [{"type": "video", "video": example["preprocessed_path"][0], "total_pixels": 3584 * 28 * 28, "min_pixels": 16 * 28 * 28, "max_frames": max_frames, 'video_start': new_video_start, 'video_end': new_video_end},]}]
                        
                        print("preprocessed_path: %s, old gt: %.1f-%.1f, new_video_start-end: %.1f - %.1f, new_gt: %.1f - %.1f" % (
                                example["preprocessed_path"][0],
                                example['solution'][0][0],
                                example['solution'][0][1],
                                
                                new_video_start,
                                new_video_end,
                                
                                data_to_return['solution'][0][0],
                                data_to_return['solution'][0][1],
                                ) )
                    image_inputs, video_inputs, video_kwargs = process_vision_info([messages], return_video_kwargs=True)
                    fps_inputs = video_kwargs['fps']
                    # # data_to_return["image_inputs"] = [torch.load(os.path.join(example["preprocessed_path"][0], "image_inputs.pt"))]
                    data_to_return["video_inputs"] = [video_inputs]
                    # with open(os.path.join(example["preprocessed_path"][0], "video_kwargs.json"), 'r') as f:
                    data_to_return["video_kwargs"] = [video_kwargs]
                    data_to_return["use_preprocessed"] = [True] # Flag to indicate preprocessed data is used
                except Exception as e:
                    print(f"Warning: Error loading preprocessed data from {example['preprocessed_path'][0]}, falling back to video_path. Error: {e}")
                    data_to_return["use_preprocessed"] = [False] # Fallback to video_path if loading fails
                    print(idx)
                    idx = idx + 1
                    return self.__getitem__(idx)
            else:
                # idx = idx + 1

                data_to_return["use_preprocessed"] = [False] #  No preprocessed data to use or path invalid

            return data_to_return

        dataset.__getitem__ = __getitem__.__get__(dataset, Dataset) # Bind getitem to the dataset

        return dataset

    train_dataset = create_dataset_from_json(dataset_name_list, sample_method, sample_ratio, max_frames, num_epochs,   warmup_ratio, min_sub_video_ratio, sub_video_ratio_warmup_stride)
    
    # train_dataset = create_dataset_from_json(train_data_path, "train")
    # eval_dataset = create_dataset_from_json(eval_data_path, "eval")
    return DatasetDict({"train": train_dataset})


 
def main(script_args, training_args, model_args):
    # Get reward functions
    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]

    # # Load the dataset
    # dataset = load_dataset(script_args.dataset_name, name=script_args.dataset_config)
    # Load the dataset, now handles both raw and preprocessed data
    
    print('\ntraining_args')
    print(training_args)
    
    dataset = load_json_dataset(
        script_args.dataset_name_list, 
        script_args.sample_method, 
        script_args.sample_ratio,
        script_args.max_frames,
        num_epochs=training_args.num_train_epochs,
        warmup_ratio=script_args.fine_to_coarse_warmup_ratio,
        min_sub_video_ratio=script_args.min_sub_video_ratio,
        sub_video_ratio_warmup_stride=script_args.sub_video_ratio_warmup_stride,

    )

    #
    train_dataset = dataset[script_args.dataset_train_split]
    
    '''
    disturb_ratio, min_sub_video_duration, min_sub_video_ratio, max_sub_video_ratio, disturb_video_type
    '''
    key_list = [
         "disturb_ratio", 
         "min_sub_video_duration", 
         "min_sub_video_ratio", 
         'fine_to_coarse_warmup_ratio',
         "disturb_video_type",
         'sub_video_ratio_warmup_stride'
    ]
    print('\ndisturb_training hypers')
    print(
        {
            k: getattr(script_args, k) for k in key_list
        }
    )
    train_dataset.disturb_ratio = getattr(script_args, 'disturb_ratio')
    train_dataset.min_sub_video_duration = getattr(script_args, 'min_sub_video_duration')

    train_dataset.sub_video_ratio_warmup_stride = getattr(script_args, 'sub_video_ratio_warmup_stride')
    
    assert 0 < getattr(script_args, 'fine_to_coarse_warmup_ratio') <= 1
    
    train_dataset.min_sub_video_ratio = getattr(script_args, 'min_sub_video_ratio')
    train_dataset.fine_to_coarse_warmup_ratio = getattr(script_args, 'fine_to_coarse_warmup_ratio')

    train_dataset.disturb_video_type = getattr(script_args, 'disturb_video_type')
    

    proc_id = int(os.environ['SLURM_PROCID'])
    
    print('\nproc_id: %d' % (
        proc_id
    ))
    if proc_id == 0:
        train_dataset.print_flag = True
        
    else:
        train_dataset.print_flag = False
    

        
    train_dataset.print_flag = False
    # reset for print
    
    dataset._step_counter = 0.0
    


    trainer_cls = Qwen2VLGRPOTrainer if not training_args.use_vllm else Qwen2VLGRPOVLLMTrainer
    print("using: ", trainer_cls)


    # train_dataset = dataset[script_args.dataset_train_split]
    
    # Initialize the GRPO trainer
    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        peft_config=get_peft_config(model_args),
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
    )



    # Train and push the model to the Hub
    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    
    launcher = os.environ.get('LAUNCHER', 'slurm')
    init_dist(launcher=launcher, backend='nccl')
    
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)