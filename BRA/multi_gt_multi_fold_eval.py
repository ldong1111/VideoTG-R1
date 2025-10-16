# from data_configs import DATASETS
import argparse
import numpy as np
import json
from tqdm import tqdm
import os
import re
import pickle
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, GenerationConfig
from qwen_vl_utils import process_vision_info, get_video_duration
import random

# VIDEO_INFO_CACHE = {}


################################
# read from ceph
# from ckpt_from_ceph import read_from_ceph, delete_ceph_cache
import time

import functools
import multiprocessing as mp

from multiprocessing import Pool

# load partial dataset
from get_sub_test_set import full_training_set_sampler


# get_start_end in [0, duration]

from get_non_gt_interval import get_gt_and_get_non_gt_interval_list


# load prompt
from get_prompt_and_postprocess import get_gt_align_or_multi_gt_prompt, postprocess_gt_alignment_and_multiple_gt_label, get_all_metrics


def get_args():
    parser = argparse.ArgumentParser(description='Evaluation for training-free video temporal grounding (Single GPU Version)')
    parser.add_argument('--dataset', default='charades', type=str, help='Specify the dataset.')
    # video_dir_path
    parser.add_argument('--video_dir_path', default='charades', type=str,)
    parser.add_argument('--exp_name', default='charades', type=str,)
    parser.add_argument('--split', default='default', type=str, help='Specify the split.')
    parser.add_argument("--model_base", type=str, default="/path/to/qwen-model")
    
    
    parser.add_argument("--save_root_path", type=str, default="./eval_results/")
    
    
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--use_cache", type=int, default=1)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--device", type=str, default="cuda", help="GPU device to use")
    
    parser.add_argument("--model_train_flag", type=int, default=0)
    
    # text_before_video_flag
    parser.add_argument("--text_before_video_flag", type=int, default=1)
    
    
    # # enlarge_context_ratio, enlarge_max_context_time
    parser.add_argument("--enlarge_context_ratio", type=float, default=0.1)
    
    parser.add_argument("--enlarge_max_context_time", type=int, default=5)
    
    parser.add_argument("--base_dataset_size", type=int, default=16000)
    
    parser.add_argument("--this_fold_index", type=int, default=0)
    
    # save_root_path = './eval_results/'
    args = parser.parse_args()
    print('\nargs')
    print(
        {
            'args.dataset': args.dataset,
            'split': args.split,
            'exp_name': args.exp_name,
            'video_dir_path': args.video_dir_path,
            'save_root_path': args.save_root_path,
            'model_path': args.model_base,
            'use_cache': args.use_cache,
            'model_train_flag': args.model_train_flag,
            'text_before_video_flag': args.text_before_video_flag
        }
    )

    print(
        {
            'enlarge_context_ratio': args.enlarge_context_ratio,
            'enlarge_max_context_time': args.enlarge_max_context_time
        }
    )
    
    # base_dataset_size, this_fold_index
    print('\nMulti split')
    print(
        {
            'base_dataset_size': args.base_dataset_size,
            'this_fold_index': args.this_fold_index,
        }
    )
    return args

def calc_iou(candidates, gt):
    start, end = candidates[:,0], candidates[:,1]
    s, e = gt[0], gt[1]
    inter = np.minimum(end, e) - np.maximum(start, s)
    union = np.maximum(end, e) - np.minimum(start, s)
    return inter.clip(min=0) / union

def cached_process_vision_info(messages, return_video_kwargs=False):
    '''
    No cache
    '''
    # global VIDEO_INFO_CACHE
    
    video_path = None
    for msg in messages:
        for content in msg.get('content', []):
            if isinstance(content, dict) and 'video' in content:
                video_path = content['video']
                break
    
    cache_key = f"{video_path}_{return_video_kwargs}"
    # if cache_key in VIDEO_INFO_CACHE:
    #     return VIDEO_INFO_CACHE[cache_key]
    
    result = process_vision_info(messages, return_video_kwargs=return_video_kwargs)
    # VIDEO_INFO_CACHE[cache_key] = result
    
    return result

def print_with_shape(x, first_flag=True):
    if type(x) is dict or hasattr(x, 'keys'):
        # keys for other dict??
        print('\ndict length: %d' % len(x))
        for k, v in x.items():
            print(f'{k}')
            if hasattr(v, 'shape'):
                print(v.shape)
                print(v)
            elif hasattr(v, '__len__'):
                print(len(v))
                print(v)
            else:
                print(v)
    elif type(x) is list and first_flag:
        print('\nlist len: %d' % len(x))
        if len(x) <= 10:
            for i, xx in enumerate(x):
                print('\nlist item: %d' % i)
                print_with_shape(xx, first_flag=False)
        else:
            print(x)
    else:
        if hasattr(x, 'shape'):
            print(x.shape)
            print(x)
        elif hasattr(x, '__len__'):
            print(len(x))
            print(x)
        else:
            print(x)

def parse_times_from_filename(filename: str, print_flag=False) -> tuple[float, float]:
    """

    """

    base = os.path.splitext(filename)[0]

    parts = base.split('_')
    if len(parts) < 2:
        raise ValueError(f"wrong file name：{filename}")
    

    start_str = parts[-2]
    end_str   = parts[-1]
    
    def _time_str_to_seconds(t: str) -> float:
        """

        """
        segs = t.split(':')
        if len(segs) != 4:
            raise ValueError(f"wrong time: {t}")
        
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

def inference(video_path, prompt, model, processor, max_new_tokens=2048, device="cuda:0", use_cache=False, text_before_video_flag=False, gt_interval=[], non_gt_eval_flag=True, num_workers=1, print_flag=False):
    
    if text_before_video_flag:
        raise NotImplementedError
        messages = [
            {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"video": video_path, 
                    "total_pixels": 3584 * 28 * 28, 
                    "min_pixels": 16 * 28 * 28,
                    
                    # new num_workers
                    'print_flag': print_flag,
                    'decord_num_workers': num_workers,
                    
                    'video_start': gt_interval[0],
                    'video_end': gt_interval[1],
                    
                    'non_gt_eval_flag': non_gt_eval_flag,
                    },
                    
                ]
            },
        ]
    else:
        video_name = video_path.split('/')[-1]
        if ':' not in  video_name:
            messages = [
                {"role": "user", "content": [
                        
                        {"video": video_path, 
                        "total_pixels": 3584 * 28 * 28, 
                        "min_pixels": 16 * 28 * 28,
                        
                        
                        # new num_workers
                        'print_flag': print_flag,
                        'decord_num_workers': num_workers,
                        
                        'video_start': gt_interval[0],
                        'video_end': gt_interval[1],
                        
                        'non_gt_eval_flag': non_gt_eval_flag,
                        
                        },
                        {"type": "text", "text": prompt},
                    ]
                },
            ]
        else:
            # internvid vtime,laj
            raw_video_start, raw_video_end = parse_times_from_filename(video_name,)
            
            messages = [
                {"role": "user", "content": [
                        
                        {"video": video_path, 
                        "total_pixels": 3584 * 28 * 28, 
                        "min_pixels": 16 * 28 * 28,
                        
                        # added raw video_start
                        'raw_video_start': raw_video_start,
                        'raw_video_end': raw_video_end,
                        
                        # new num_workers
                        'print_flag': print_flag,
                        'decord_num_workers': num_workers,
                        
                        'video_start': gt_interval[0],
                        'video_end': gt_interval[1],
                        
                        'non_gt_eval_flag': non_gt_eval_flag,
                        
                        },
                        {"type": "text", "text": prompt},
                    ]
                },
            ]
    if print_flag:
        print('\nmessages')
        print(messages)
        
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    # no cache
    image_inputs, video_inputs, video_kwargs = cached_process_vision_info(messages, return_video_kwargs=True)
    fps_inputs = video_kwargs['fps']
    
    # naive eval? only 1 output
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, fps=fps_inputs, padding=True, return_tensors="pt", )
    inputs = inputs.to(device)

    with torch.no_grad():
        
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    
    generated_ids = [output_ids[i][len(inputs.input_ids[i]):] for i in range(len(output_ids))]
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    base_output = output_text[0]

    if print_flag:
        print('\nmessages')
        print(messages)
        
        print('\ntext')
        print(text)
        print('\noutput_ids (1, N)')
        print_with_shape(output_ids)

        print('\ninputs.input_ids')
        print_with_shape(inputs.input_ids)
        
        
    ########################################
    # training output
    # generated_ids = [output_ids_multiple_generation[i][len(inputs.input_ids[0]):] for i in range(len(output_ids_multiple_generation))]
    # output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    # multiple_output = output_text

    if print_flag:
        print('\nbase output')
        print(base_output)
        
        # print('\nmultiple output')
        # print(multiple_output)
        
    return base_output

def parse_timestamp_output(output_string):
    matches = re.findall(r"(\d+\.?\d*) (to|and) (\d+\.?\d*)", output_string)
    if not matches:
        answer_match = re.search(r"<answer>(.*?)</answer>", output_string)
        if answer_match:
            answer_content = answer_match.group(1).strip()
            answer_matches = re.findall(r"(\d+\.?\d*) (to|and) (\d+\.?\d*)", answer_content)
            if answer_matches:
                last_match = answer_matches[-1]
                return float(last_match[0]), float(last_match[2])
        return None, None

    last_match = matches[-1]
    start_time_str = last_match[0]
    end_time_str = last_match[2]
    
    try:
        start_time = float(start_time_str)
        end_time = float(end_time_str)
        return start_time, end_time
    except ValueError:
        return None, None

GROUND_TEMPLATE = """To accurately pinpoint the event "[EVENT]" in the video, determine the precise time period of the event.

Output your thought process within the <think> </think> tags, including analysis with either specific timestamps (xx.xx) or time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.

Then, provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: "12.54 to 17.83"."""

def create_work_items(data):
    work_items = []
    
    qid = 0
    for vid, ann in data.items():
        for i in range(len(ann['sentences'])):
            work_items.append({
                'vid': vid,
                'ann': ann,
                'sentence_idx': i,
                'qid': str(qid),
            })
            
            qid += 1

    # random.shuffle(work_items)
    return work_items

def setup_model(model_type,  rank=0, world_size=1, model_train_flag=0):
    '''
    
    '''
    # load_model(model_type='Qwen2.5-VL-7B-Instruct')

    # model_type='Qwen2.5-VL-3B-Instruct'

    # exp_name="0318_debug_v1"

    # enlarge_max_length_flag=False
    print('\nload model and processor-------------')
    print(
        {
            'model_type': model_type,
            # 'exp_name': exp_name,
            'rank': rank,
        }
    )
    
    if 's3' in model_type:
        if str(rank) == '0':
            
            tmp_model_path = read_from_ceph(
                model_type=model_type,
                # exp_name=exp_name,
                running_command_flag=True,
            )
            # remove /
            # tmp_model_path = tmp_model_path[:-1]

            print('\nwriting: %s' % tmp_model_path)
            with open('/tmp/' + 'temp.txt', 'w') as f:
                f.write('{}'.format(tmp_model_path))
        else:
            
            tmp_model_path = read_from_ceph(
                model_type=model_type,
                # exp_name=exp_name,
                running_command_flag=False,
            )
            
            start_time = time.time()
            
            max_time = 120
            
            each_wait = 3
            while time.time() - start_time < max_time:
                if os.path.exists('/tmp/' + 'temp.txt'):
                    
                    time.sleep(3)
                    
                    with open('/tmp/' + 'temp.txt', ) as f:
                        lines = f.readlines()[0].strip()
                        print('\nlines')
                        print(lines)
                        # tmp_model_path = lines
                        # break
                        if tmp_model_path == lines:
                            break
                else:
                    time.sleep(each_wait)
    else:
        tmp_model_path = model_type
    
    
    print('\ntmp model_path: %s' % tmp_model_path)
    
    # with open('/tmp/' + 'temp.txt', ) as f:
    #     lines = f.readlines()[0].strip()
    #     print('\nlines')
    #     print(lines)
    #     tmp_model_path = lines
    
    processor = AutoProcessor.from_pretrained(tmp_model_path)
    
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            tmp_model_path,
            
            # config=config,  # added config
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            use_sliding_window=True,
            device_map="cuda" if world_size == 1 else 'cuda:' + str(rank),
            local_files_only=True,
        )
    
    if model_train_flag:
        raise NotImplementedError
        print('\nmodel.train-----------------------')
        model.train()
    else:
        print('\nmodel.eval-----------------------')
        model.eval()
        
    # model.train()
    return model, processor

# def setup_model(model_base, device):
#     print(f"Setting up model on device {device}")
#     # model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#     #     model_base,
#     #     torch_dtype=torch.bfloat16,
#     #     use_sliding_window=True,
#     #     attn_implementation="flash_attention_2",
#     #     device_map=device
#     # )
#     # processor = AutoProcessor.from_pretrained(model_base)
    
#     # model, processor = load_model_and_processor(
#     #     model_type, 
#     #     exp_name, 
#     #     rank=0 if world_size==1 else rank, 
#     #     enlarge_max_length_flag=enlarge_max_length_flag
#     #     )
    
#     # model = model.to(device)
    
#     return model, processor

def get_checkpoint_path(checkpoint_dir):
    os.makedirs(checkpoint_dir, exist_ok=True)
    return os.path.join(checkpoint_dir, "checkpoint.pkl")

def load_checkpoint(checkpoint_path):
    if os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
    return {'processed_items': set(), 'ious': [], 'recall': np.array([0, 0, 0])}

def save_checkpoint(checkpoint_path, state):
    with open(checkpoint_path, 'wb') as f:
        pickle.dump(state, f)


# new parser?
def extract_dict_values(text, print_flag=False):

    
    pattern = r'\"start\"\s*:\s*\"(.*?)\".*?\"end\"\s*:\s*\"(.*?)\"'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        start, end = match.groups()
        try:
            start = float(start)
            end = float(end)
        except Exception as e:
            start = -1
            end = -1
            
    else:
        start, end = -1, -1
    if print_flag:
        print('\ninput text')
        print([text])
        
        print('\nstart, end')
        print([start, end])
    return start, end


        

def get_gt_interval(video_path, start, end, num_workers, args, print_flag=False):
    '''

    '''
    # decord duration
    if print_flag:
        print('\nget video_duration')
        print(video_path)
        
    decord_duration = get_video_duration(video_path, decord_num_workers=num_workers, print_flag=print_flag)
    
    # get_gt_and_get_non_gt_interval_list(start, end, duration):
    # enlarge_context_ratio, enlarge_max_context_time
    gt_interval, gt_context_interval_dict, non_gt_eval_requirement_label = get_gt_and_get_non_gt_interval_list(
        start,
        end,
        decord_duration,
        enlarge_flag=True,
        enlarge_context_ratio=args.enlarge_context_ratio,
        enlarge_max_context_time=args.enlarge_max_context_time,
        print_flag=print_flag,
    )
    
    return decord_duration, gt_interval, non_gt_eval_requirement_label

    
def process_work_items(rank, world_size, work_items, args):
    
    #  video_dir_path, model_base, device, checkpoint_dir, resume=False, use_cache=False
    
    video_dir_path = args.video_dir_path
    
    model_base = args.model_base
    device = 'cuda' if world_size == 1 else 'cuda:'  + str(rank)
    
    text_before_video_flag = args.text_before_video_flag
    
    checkpoint_dir = args.checkpoint_dir
    # resume = args.resume
    use_cache = args.use_cache
    
    print('\ndevice')
    print(device)
    
    print('\nuse cache: %d' % use_cache)
    
    model_train_flag = args.model_train_flag
    
    print('\nmodel_train_flag: %d' % (
        model_train_flag
    ))
    
    print('\ntext_before_video_flag: %d' % (
        text_before_video_flag
    ))
    if world_size == 1:
        pass
    else:
        import math
        
        split_length = math.ceil(len(work_items) / world_size)
        
        work_items = work_items[int(rank * split_length): int((rank+1)*split_length)]

        print('\nsplitting work items')
        print(len(work_items))
        print(work_items[:5])
        

    model, processor = setup_model(model_base, rank, world_size, model_train_flag)
    
    # item_ids = [f"{item['vid']}_{item['sentence_idx']}" for item in work_items]
    remaining_items = [(i, item) for i, item in enumerate(work_items)]
    
    if not remaining_items:
        print("All items already processed")
        # return ious, recall
    
    print(f"Processing {len(remaining_items)} out of {len(work_items)} items")
    
    pbar = tqdm(remaining_items)
    
    
    print('\nnum_workers: %d !!!' % (
        args.num_workers
    ))
    
    all_iou_dict_list = []
    for idx, (_, item) in enumerate(pbar):
        
        '''
        source='didemo',
                data_type='grounding',
                video_path=nncore.join(video_root_path, raw_anno['video'] + '.mp4'),
                duration=durations[vid],
                query=parse_query(raw_anno['description']),
                span=span)
        
        anno['gt_alignment_label'] = json_data[i]['gt_alignment(0 - 10, 0 none, 10 full event)']
        
        anno['gt_alignment_quality'] = json_data[i]['query_ratio(0, extractly, 1, more, -1, less)']
        
        anno['multi_gt_label'] = json_data[i]['multi_gt_label (0, no, 1, some, 2 multi or full)']

        # added dataset_name
        anno['dataset_name'] = dataset_name
        
        '''
        video_path = item['video_path']
        
        
        this_data = {k:v for k, v in item.items()}
        
        
        
        
        '''
        non_gt_eval_requirement_label
        '''
        decord_duration, gt_interval, non_gt_eval_requirement_label = get_gt_interval(
            video_path=video_path,
            start=this_data['span'][0],
            end=this_data['span'][1],
            
            num_workers=args.num_workers,
            args=args,
            print_flag=(idx < 3)
        )
        
        gt_alignment_prompt, multiple_gt_prompt = get_gt_align_or_multi_gt_prompt(
            this_data['query'],
            total_duration=decord_duration,
            start=this_data['span'][0],
            end=this_data['span'][1],
        )
        
        if idx < 3:
            print('\nidx: %d' % idx)
            print(this_data)
            
            print(
                {
                    'video_path': video_path,
                    'duration': this_data['duration'],
                    'decord_duration': decord_duration,
                    
                    
                    
                    'device': device,
                    'use_cache': use_cache,
                }
            )

            print('\ngt_interval(enlarged)')
            print(gt_interval)
            
            print('\nnon_gt_eval_requirement_label')
            print(non_gt_eval_requirement_label)
            
            print('\nprompt---')
            print('\ngt_alignment_prompt')
            print([gt_alignment_prompt])
            print(gt_alignment_prompt)
            
            print('\nmultiple_gt_prompt')
            print([multiple_gt_prompt])
            print(multiple_gt_prompt)
            
        ##################################
        # 1. eval on gt alignment
        if gt_interval != []:
            # non_gt_eval_flag=False
            ans_gt_alignment = inference(video_path,  gt_alignment_prompt, model, processor, device=device, use_cache=use_cache, text_before_video_flag=text_before_video_flag, gt_interval=gt_interval, non_gt_eval_flag=False, num_workers=args.num_workers, print_flag=(idx < 5))
        
        else:
            ans_gt_alignment = ''
        #############################
        # 2. eval
        if False: # non_gt_eval_requirement_label:
            # non_gt_eval_flag=True,
            ans_multiple_gt = inference(video_path,  multiple_gt_prompt, model, processor, device=device, use_cache=use_cache, text_before_video_flag=text_before_video_flag, gt_interval=gt_interval, non_gt_eval_flag=True, print_flag=(idx < 5))
        else:
            ans_multiple_gt = ''
        
        
        this_data = postprocess_gt_alignment_and_multiple_gt_label(
            this_data,
            ans_gt_alignment,
            ans_multiple_gt,
            args.gt_alignment_label_flag,
            print_flag=(idx < 3)
        )
        
        
        if idx < 3:
            print('\nidx: %d' % idx)
            print('\nNew this_data')
            print(this_data)
            
        all_iou_dict_list.append(this_data)
        
       
                
    return  all_iou_dict_list

def get_total_cpu_number():
    

    cpus_on_node = int(os.environ.get("SLURM_CPUS_ON_NODE", 1))


    cpus_per_task = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    ntasks = int(os.environ.get("SLURM_NTASKS", 1))

    total_cpus = cpus_per_task * ntasks

    return total_cpus


def evaluate(data, args):
    # dataset = DATASETS[args.dataset]
    # video_dir_path = dataset['video_path']
    # video_dir_path = args.video_dir_path
    
    # work_items = create_work_items(data)
    
    work_items = data
    
    
    multiprocess_device_count = torch.cuda.device_count()
    
    num_workers = args.cpu_total // multiprocess_device_count
    
    
    args.num_workers = num_workers
    
    
    print('\nYou are running on %d devices, each_num_workers: %d' % (
        multiprocess_device_count,
        num_workers
    ))
    
    this_save_path = args.save_root_path + args.exp_name + '/'
    
    print('\nthis_save_path')
    print(this_save_path)
    
    os.makedirs(this_save_path, exist_ok=True)
    
    
    if multiprocess_device_count == 1:
        
        output_list = process_work_items(
            rank=0,
            world_size=multiprocess_device_count,
            work_items=work_items, 
            args=args
        )
        
        
    else:
        

        mp.set_start_method('spawn')
        
        n_gpus = multiprocess_device_count
        world_size = n_gpus
        
        print('\nworld size: %d' % world_size)
        with Pool(world_size) as pool:
            func = functools.partial(process_work_items, world_size=world_size, work_items=work_items, args=args, )
            result_lists = pool.map(func, range(world_size))

        global_count_error = 0
        output_list = []
        for i in range(world_size):
            
            if i == 0:
                print('\nresult lists[0]')
                print(result_lists[i])
            output_list = output_list + result_lists[i]
                
    print('\nargs')
    print(
        {
            'args.dataset': args.dataset,
            'exp_name': args.exp_name,
            'video_dir_path': args.video_dir_path,
            
            'save_root_path': args.save_root_path,
            'model_path': args.model_base,
            'use_cache': args.use_cache,
        }
    )
    # get_all_metrics([x['iou'] for x in output_list],prefix='')
    # return ious, recall
    
    print('\noutput list')
    # print(output_list)
    
    print(len(output_list))
    print(output_list[:100])
    
    get_all_metrics(
        output_list,
        args.gt_alignment_label_flag
    )
    
    
    
    this_save_path_final = args.save_root_path + args.exp_name + '_ALL.json'
    
    # save
    with open(this_save_path_final, 'w') as f:
        json.dump(output_list, f)




if __name__=='__main__':
    args = get_args()
    # assert args.dataset in DATASETS
    # dataset = DATASETS[args.dataset]
    # assert args.split in dataset['splits']
    
    print('evaluate', args.dataset, args.split)
    
    
    print('\nargs')
    print(
        {
            'args.dataset': args.dataset,
            
            'video_dir_path': args.video_dir_path,
            'model_path': args.model_base,
            'use_cache': args.use_cache,
        }
    )
    
    # load data
    # with open(dataset['splits'][args.split]['annotation_file']) as f:
    #     data = json.load(f)

    # # base_dataset_size, this_fold_index
    data = full_training_set_sampler(
        dataset_name=args.dataset,
        base_dataset_size=args.base_dataset_size,
        this_dataset_fold_index=args.this_fold_index,
        split=args.split,
    )
    
    cpu_total = get_total_cpu_number()
    
    print('\ncpu_total: %d' % cpu_total)
    
    args.cpu_total = cpu_total
    
    if 'gt_alignment_label' in data[0]:
        # your manual labeled dataset
        args.gt_alignment_label_flag = True
    else:
        args.gt_alignment_label_flag = False
    
    print('\ngt_alignment_label_flag: %d' % (
        args.gt_alignment_label_flag
    ))
    evaluate(data, args)