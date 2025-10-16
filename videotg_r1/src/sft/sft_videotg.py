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

"""
Supervised fine-tuning script for decoder language models.

Usage:

# One 1 node of 8 x H100s
accelerate launch --config_file=configs/zero3.yaml src/open_r1/sft.py \
    --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
    --dataset_name HuggingFaceH4/Bespoke-Stratos-17k \
    --learning_rate 2.0e-5 \
    --num_train_epochs 1 \
    --packing \
    --max_seq_length 4096 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --gradient_checkpointing \
    --bf16 \
    --logging_steps 5 \
    --eval_strategy steps \
    --eval_steps 100 \
    --output_dir data/Qwen2.5-1.5B-Open-R1-Distill
"""

import logging
import os
import sys

import datasets
from dataclasses import dataclass, field
from typing import Optional
import torch
import transformers
from datasets import load_dataset, load_from_disk, Dataset, DatasetDict
from transformers import AutoTokenizer, set_seed, AutoProcessor
from transformers.trainer_utils import get_last_checkpoint
import trl
from trl import (
    ModelConfig,
    ScriptArguments,
    SFTTrainer,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)

from tqdm import tqdm
import json
import random

from qwen_vl_utils import process_vision_info
logger = logging.getLogger(__name__)

# import dataset loader
from src.sft.get_multi_source_dataset_for_train import dataset_sampler


from src.sft.dist_utils import init_dist

# 
from src.sft.get_sub_video_clip_and_new_gt_start_end import get_new_video_start_end_and_new_gt_start_end


# 
# from transformers.trainer_pt_utils import get_global_step
import torch.distributed as dist

import math

@dataclass
class SFTScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'iou', 'format'.
    """

    train_data_path: str = field(
        default="./Charades/charades_annotation/train.json",
        metadata={"help": "Path to the training data JSON file."},
    )
    eval_data_path: str = field(
        default="./Charades/charades_annotation/val.json",
        metadata={"help": "Path to the evaluation data JSON file."},
    )

    video_folder: str = field(
        default="./Charades/Charades_v1",  # Replace with your actual video folder path
        metadata={"help": "Path to the folder containing video files."},
    )
    preprocessed_data_path: Optional[str] = field( # Add preprocessed_data_path argument
        default="",
        metadata={"help": "Path to the preprocessed dataset directory. If provided, load preprocessed data instead of raw videos."},
    )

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
    
@dataclass
class SFTConfig(trl.SFTConfig):
    """
    args for callbacks, benchmarks etc
    """

    benchmarks: list[str] = field(
        default_factory=lambda: [], metadata={"help": "The benchmarks to run after training."}
    )
    callbacks: list[str] = field(
        default_factory=lambda: [], metadata={"help": "The callbacks to run during training."}
    )
    system_prompt: Optional[str] = field(
        default=None,
        metadata={"help": "The optional system prompt to use for benchmarking."},
    )
    hub_model_revision: Optional[str] = field(
        default="main",
        metadata={"help": "The Hub model branch to push the model to."},
    )
    overwrite_hub_revision: bool = field(default=False, metadata={"help": "Whether to overwrite the Hub revision."})
    push_to_hub_revision: bool = field(default=False, metadata={"help": "Whether to push to a Hub revision/branch."})

    
    # dataset_name_list: str = field(
    #     default='qvhighlights,didemo,tacos,queryd,hirest_grounding,hirest_step,cosmo_cap,internvid_vtime', 
    # )
    # sample_method: str = field(
    #     default="random", 
    # )
    # sample_ratio: float = field(
    #     default=0.1, 
    # )
    
    # max_frames: int = field(
    #     default=384, 
    # )
    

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
        # with open(file_path, 'r') as f:
            # data = json.load(f)
        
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
        
        if sample_ratio != 1:
            
            examples = dataset_sampler(dataset_name_list, sample_method, sample_ratio)
        else:
            
            examples = dataset_sampler_full(dataset_name_list, sample_method, sample_ratio)

        random.shuffle(examples)
        print(len(examples))
        print(examples[:5])
        dataset = Dataset.from_list(examples)

        example = dataset[[0]]


        # return example
        data_to_return = {k: v for k, v in example.items()} # Create a copy to avoid modifying original dataset

         # 1) 世界并行度
        if dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
        else:
            world_size = 1
        
        # 2) 计算总 step 数 = len(dataset) * num_epochs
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


        dataset._step_counter = 0.0
        dataset._world_size = world_size
        dataset._total_steps = total_steps
        dataset._warmup_steps = warmup_steps
        dataset._start_ratio = min_sub_video_ratio  # 假设已经设置好了初始值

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
            
            # 不需要inference多次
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

            # print(data_to_return)
            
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

processor = None


QUESTION_TEMPLATE = """To accurately pinpoint the event "[EVENT]" in the video, determine the precise time period of the event.

Provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: "12.54 to 17.83"."""


def convert_example(example):
    """
    correct example into "messages" 
    eg:
    {
      "system": "You are a helpful assistant.",
      "conversations": [
          {"from": "user", "value": "How many objects are included in this image?",
           "image_path": "/path/to/image.png"},
          {"from": "assistant", "value": "<think>\nI can see 10 objects\n</think>\n<answer>\n10\n</answer>"}
      ]
    }
    """
    messages = []
    messages.append({
        "role": "user",
        "content": [
            {"type": "text", "text": QUESTION_TEMPLATE.replace("[EVENT]", example["problem"])},
            {"type": "video", 
            "video": example["video_path"], 
            "total_pixels": 3584 * 28 * 28, 
            "min_pixels": 16 * 28 * 28,
            },
            ]
    })

    st, ed = example["solution"]
    answer_text = f"<answer>{str(st)} to {str(ed)}</answer>"
    messages.append({
        "role": "assistant",
        "content": answer_text,
    })
    
    example["messages"] = messages
    return example


def collate_fn(examples):
    texts = [
        processor.apply_chat_template( convert_example(example)["messages"], tokenize=False, add_generation_prompt=True)
        for example in examples
    ]

    video_inputs = [x["video_inputs"] for x in examples]
    fps_inputs = [x["video_kwargs"]["fps"] for x in examples]

    video_inputs = video_inputs[0]
    fps_inputs = fps_inputs[0]

    image_inputs = None
    batch = processor(
        text=[texts[0]],
        images=image_inputs, 
        videos=[video_inputs[0]], 
        fps=[fps_inputs[0]], 
        return_tensors="pt",
        padding=True,
    )
    labels = batch["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100
    video_token_id = processor.tokenizer.convert_tokens_to_ids(processor.video_token)
    labels[labels == video_token_id] = -100
    batch["labels"] = labels

    return batch


def main(script_args, training_args, model_args):
    # Set seed for reproducibility
    set_seed(training_args.seed)

    
    print('\ntraining_args')
    print(training_args)
    
    ###############
    # Setup logging
    ###############
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Log on each process a small summary
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f" distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Model parameters {model_args}")
    logger.info(f"Script parameters {script_args}")
    logger.info(f"Data parameters {training_args}")

    # Check for last checkpoint
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint=}.")

    ################
    # Load datasets
    ################

    # dataset = load_dataset(script_args.dataset_name, name=script_args.dataset_config)
    # import pdb; pdb.set_trace()
    # dataset = load_json_dataset(
    #     script_args.train_data_path,
    #     script_args.eval_data_path,
    #     script_args.video_folder,
    #     script_args.preprocessed_data_path # Pass preprocessed_data_path
    # )
    dataset = load_json_dataset(
        script_args.dataset_name_list, 
        script_args.sample_method, 
        script_args.sample_ratio,
        script_args.max_frames,
        
        num_epochs=training_args.num_train_epochs,
        warmup_ratio=script_args.fine_to_coarse_warmup_ratio,
        min_sub_video_ratio=script_args.min_sub_video_ratio,
        sub_video_ratio_warmup_stride=script_args.sub_video_ratio_warmup_stride,
        
        # script_args.train_data_path,
        # script_args.eval_data_path,
        # script_args.video_folder,
        # script_args.preprocessed_data_path # Pass preprocessed_data_path
    )
    ################
    # Load tokenizer
    ################
    global processor
    if "vl" in model_args.model_name_or_path.lower():
        processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code
        )
        logger.info("Using AutoProcessor for vision-language model.")
    else:
        processor = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code, use_fast=True
        )
        logger.info("Using AutoTokenizer for text-only model.")
    if hasattr(processor, "pad_token") and processor.pad_token is None:
        processor.pad_token = processor.eos_token
    elif hasattr(processor.tokenizer, "pad_token") and processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    
    ###################
    # Model init kwargs
    ###################
    logger.info("*** Initializing model kwargs ***")
    torch_dtype = (
        model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
    )
    quantization_config = get_quantization_config(model_args)

    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
        use_sliding_window=True,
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
    print('\ndisturb_training超参')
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
    


    
    # training_args.model_init_kwargs = model_kwargs
    from transformers import Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path, 
        # torch_dtype=torch.bfloat16,
        **model_kwargs
    )
    ############################
    # Initialize the SFT Trainer
    ############################
    training_args.dataset_kwargs = {
        "skip_prepare_dataset": True,
    }
    training_args.remove_unused_columns = False
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=None, # dataset["test"] if training_args.eval_strategy != "no" else None,
        processing_class=processor.tokenizer,
        data_collator=collate_fn,
        peft_config=get_peft_config(model_args)
    )

    ###############
    # Training loop
    ###############
    logger.info("*** Train ***")
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = len(dataset[script_args.dataset_train_split])
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    ##################################
    # Save model and create model card
    ##################################
    logger.info("*** Save model ***")
    trainer.save_model(training_args.output_dir)
    processor.save_pretrained(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")

    # Save everything else on main process
    kwargs = {
        "dataset_name": script_args.dataset_name,
        "tags": ["R1-V"],
    }
    if trainer.accelerator.is_main_process:
        trainer.create_model_card(**kwargs)
        # Restore k,v cache for fast inference
        trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(training_args.output_dir)
    #############
    # push to hub
    #############

    if training_args.push_to_hub:
        logger.info("Pushing to hub...")
        trainer.push_to_hub(**kwargs)
        processor.push_to_hub(training_args.hub_model_id)


if __name__ == "__main__":
    
    launcher = os.environ.get('LAUNCHER', 'slurm')
    init_dist(launcher=launcher, backend='nccl')
    
    parser = TrlParser((SFTScriptArguments, SFTConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)