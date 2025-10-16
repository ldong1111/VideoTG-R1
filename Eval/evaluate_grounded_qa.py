
import argparse
import numpy as np
import json
from tqdm import tqdm
import os
import re
import pickle
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from videomind_utils import process_vision_info as process_vision_info_qwenvl2
from qwen_vl_utils import process_vision_info as process_vision_info_qwenvl25
import random

from collections import defaultdict

# VIDEO_INFO_CACHE = {}



import time



import functools
import multiprocessing as mp

from multiprocessing import Pool

import pysrt

import nncore

# postprocess
from eval_nextgqa_and_cgbench_post_processing_0611 import evaluate_nextgqa_or_cgbench

# dataset
from get_nextgqa_and_cgbench_0610 import get_annos, get_duration
def get_args():
    parser = argparse.ArgumentParser(description='Evaluation for training-free video temporal grounding (Single GPU Version)')
    parser.add_argument('--dataset', default='charades', type=str, help='Specify the dataset.')
    # video_dir_path

    parser.add_argument('--exp_name', default='charades', type=str,)
    parser.add_argument('--split', default='default', type=str, help='Specify the split.')
    parser.add_argument("--model_base", type=str, default="/path/to/qwen-model")
    
    
    
    
    parser.add_argument("--save_root_path", type=str, default="./eval_results/")
    
    
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--use_cache", type=int, default=1)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--device", type=str, default="cuda", help="GPU device to use")
    
    
    #############################
    # for grounded qa model
    parser.add_argument("--model_base_qa", type=str, default="/path/to/qwen-model")
    parser.add_argument("--qa_flag", type=int, default=1)
    
    #############################
    # for grounded qa hypers
    parser.add_argument("--grounding_qa_interval_type", type=str, default="enlarged")
    parser.add_argument("--grounding_context_min_len", type=float, default=32)
    
    parser.add_argument("--grounding_context_ratio", type=float, default=0.4)
    parser.add_argument("--grounding_context_min_time", type=float, default=10)
    
    parser.add_argument("--use_subtitle_flag", type=float, default=0)
    
    # max_frames
    parser.add_argument("--max_frames_grounding", type=int, default=-1)
    parser.add_argument("--max_frames_qa", type=int, default=-1)
    
    # grounding_eval_model
    parser.add_argument("--grounding_eval_model", type=str, default='videomind')
    
    '''
    grounding_context_min_len
     1. grounding_qa_interval_type = min_len or enlarged (min_len=32 videomind / enlarged 20%)
                    2. grounding_context_ratio =0.4 (+- 20%)
                    3. grounding_context_min_time = 10 (+- 5s)
    '''
    # save_root_path = './eval_results/'
    args = parser.parse_args()
    print('\nargs')
    print(
        {
            'args.dataset': args.dataset,
            'exp_name': args.exp_name,

            'save_root_path': args.save_root_path,
            'model_path': args.model_base,
            'model_base_qa': args.model_base_qa,
            'use_cache': args.use_cache,
        }
    )
    
    print('\nqa_flag: %d' % (
        args.qa_flag
    ))
    
    key_list = [
        'grounding_qa_interval_type',
        'grounding_context_min_len',
        'grounding_context_ratio',
        'grounding_context_min_time',
        'max_frames_grounding',
        'max_frames_qa',
        
    ]
    print('\ngrounded qa')
    print(
        {
            k: getattr(args, k) for k in key_list
        }
    )
    
    print('\ncg bench')
    print(
        {
            'use_subtitle_flag': args.use_subtitle_flag
    
        }
    )
    
    print('\n-----------------------------------------------------')
    print('\ngrounding_eval_model: %s' % (
        args.grounding_eval_model
    ))
    return args

def calc_iou(candidates, gt):
    start, end = candidates[:,0], candidates[:,1]
    s, e = gt[0], gt[1]
    inter = np.minimum(end, e) - np.maximum(start, s)
    union = np.maximum(end, e) - np.minimum(start, s)
    return inter.clip(min=0) / union

def cached_process_vision_info_qwenvl25(messages, return_video_kwargs=False):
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
    
    result = process_vision_info_qwenvl25(messages, return_video_kwargs=return_video_kwargs)
    # VIDEO_INFO_CACHE[cache_key] = result
    
    return result

def inference(video_path, prompt, model, processor, max_new_tokens=2048, device="cuda:0", use_cache=False, max_frames_grounding=-1, print_flag=False):
    
    if max_frames_grounding == -1:
        messages = [
            {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"video": video_path, 
                    "total_pixels": 3584 * 28 * 28, 
                    "min_pixels": 16 * 28 * 28,
                    },
                ]
            },
        ]
    else:
        messages = [
            {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"video": video_path, 
                    "total_pixels": 3584 * 28 * 28, 
                    "min_pixels": 16 * 28 * 28,
                    'max_frames': max_frames_grounding,
                    },
                ]
            },
        ]
    
    if print_flag:
        print('\nmessages_grounding')
        print(messages)
        
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    video_read_success = True
    try:
        image_inputs, video_inputs, video_kwargs = cached_process_vision_info_qwenvl25(messages, return_video_kwargs=True)
        fps_inputs = video_kwargs['fps']
    except Exception as e:
        video_read_success = False

        print(messages)
        image_inputs, video_inputs = None, None
        fps_inputs = 2
        
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, fps=fps_inputs, padding=True, return_tensors="pt")
    inputs = inputs.to(device)

    with torch.no_grad():
        # print('\nuse_cache: %d' % use_cache)
        if use_cache:
            output_ids = model.generate(**inputs, use_cache=True, max_new_tokens=max_new_tokens)
        else:
            output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    
    generated_ids = [output_ids[i][len(inputs.input_ids[i]):] for i in range(len(output_ids))]
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return output_text[0], video_read_success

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

Output your thought process within the <think> </think> tags in one sentence, including analysis with either specific timestamps (xx.xx) or time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.

Then, provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: "12.54 to 17.83"."""

QUESTION_TEMPLATE = """To accurately pinpoint the event "[EVENT]" in the video, determine the precise time period of the event.

Output your thought process within the <think> </think> tags in one sentence, including analysis with either specific timestamps (xx.xx) or time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.

Then, provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: "12.54 to 17.83"."""

QA_PROMPT = """You are given a video with """
QA_PROMPT_WITH_SUBTITLE = """"""

def time_to_seconds(t):
    return (t.hour * 60 + t.minute) * 60 + t.second + t.microsecond / 1000000


def load_subtitle(path):
    subs = pysrt.open(path)

    parsed = []
    for sub in subs:
        s = time_to_seconds(sub.start.to_time())
        e = time_to_seconds(sub.end.to_time())
        parsed.append((s, e, sub.text))

    return parsed

def get_qa_prompt(anno, s, e, use_subtitle_flag=False,):
    
    question, options, ans = anno['question'], anno['options'], anno['ans']

    
    if True: # args.style in ('mcq', 'options'):
        prompt = question + '\nOptions:'
        for idx, opt in enumerate(options):
            prompt += f"\n({chr(ord('A') + idx)}) {opt.capitalize()}"
        prompt += '\nPlease only give the best option.'
    else:
        prompt = question
    
    if use_subtitle_flag and 'subtitle_path' in anno:
        subs = load_subtitle(anno['subtitle_path'])
        subs = [f'{round(a - s, 1)}s - {round(b - s, 1)}s, {t}\n' for a, b, t in subs if a >= s and b <= e]
        # use only the first 100 subtitles to save memory
        subs = ''.join(subs[:100])
        prompt = f'You are given a video with {round(e - s, 1)} seconds long.\nSubtitles:\n{subs}' + prompt

    # prompt += 'Best Option: ('
    
    return prompt

def check_ans(options, ans, response):
    a = ans.lower()
    b = response.lower().split(' ')[0].replace('(', '').replace(')', '').replace('.', '')
    if len(b) != 1:
        b = b[0]
        nncore.log(f'WARNING: {response} -> {b}')
    if b not in [chr(ord('a') + i) for i in range(len(options))]:
        nncore.log(f'ERROR: {response} -> {b}')
        return
    return a == b

def parse_span(span, duration, min_len=32):
    '''
    32 followed videomind
    '''
    s, e = span
    s, e = min(duration, max(0, s)), min(duration, max(0, e))
    s, e = min(s, e), max(s, e)

    if min_len != -1 and e - s < min_len:
        h = min_len / 2
        c = min(duration - h, max(h, (s + e) / 2))
        s, e = c - h, c + h

    s, e = min(duration, max(0, s)), min(duration, max(0, e))
    return s, e


def grounded_qa_forward(s, e, use_subtitle_flag, anno, model, processor, max_new_tokens=128, device="cuda:0", use_cache=False, print_flag=False, max_frames_qa=-1):


    prompt = get_qa_prompt(
        anno=anno,
        s=s,
        e=e,
        use_subtitle_flag=use_subtitle_flag,
        
    )
    
    if print_flag:
        print('\nget prompt')
        print(prompt)
        
    video_path = anno['video_path']
    
    '''
    messages = [
        {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"video": video_path, 
                "total_pixels": 3584 * 28 * 28, 
                "min_pixels": 16 * 28 * 28,
                },
            ]
        },
    ]
    '''
    messages = [{
                'role':
                'user',
                'content': [{
                    'type': 'video',
                    'video': video_path,
                    'num_threads': 0,
                    'video_start': s,
                    'video_end': e,
                    'min_pixels': 128 * 28 * 28,
                    'max_pixels': 256 * 28 * 28,
                    'max_frames': 32,
                    'fps': 2.0
                }, {
                    'type': 'text',
                    'text': prompt
                }]
            }]
    if print_flag:
        print('\ngrounded qa, messages')
        print(messages)
    #### forward
    text = processor.apply_chat_template(messages,  add_generation_prompt=True)
    
    text += 'Best Option: (' # if args.style == 'mcq' else ''
    
    if print_flag:
        print('\ntext')
        print(text)
    
    try:
        images, videos = process_vision_info_qwenvl2(messages)
    except Exception as e:

        print(messages)
        
        images, videos = None, None
        
    data = processor(text=[text], images=images, videos=videos, return_tensors='pt')
    data = data.to(device)
    
    
    with torch.no_grad():
        # print('\nuse_cache: %d' % use_cache)
        output_ids = model.generate(
                    **data,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=None,
                    max_new_tokens=256)

    assert data.input_ids.size(0) == output_ids.size(0) == 1
    output_ids = output_ids[0, data.input_ids.size(1):]
    if output_ids[-1] == processor.tokenizer.eos_token_id:
        output_ids = output_ids[:-1]
    response = processor.decode(output_ids, clean_up_tokenization_spaces=False)
    
    if print_flag:
        print('\nqwenvl2 response')
        print(response)
        
    return response



'''
grounded qa dataset

'''
def create_work_items_grounded_qa(dataset_name):
    pass


def create_work_items(data, dataset_name):
    work_items = []
    
    qid = 0
    
    # difficulty_list, difficulty_counter = get_test_set_difficulty(dataset_name)
    
    for vid, ann in data.items():
        for i in range(len(ann['sentences'])):
            work_items.append({
                'vid': vid,
                'ann': ann,
                'sentence_idx': i,
                'qid': str(qid),
                

            })
            
            qid += 1

    return work_items


def setup_model_qwenvl25(model_type,  rank=0, world_size=1):
    '''
    
    '''

    print('\nload grounding model and processor-------------')
    print(
        {
            'model_type': model_type,
            # 'exp_name': exp_name,
            'rank': rank,
        }
    )

    if 's3' in model_type:
        
        model_type_split = model_type.split('/')
        # tmp_path = '/tmp/' + model_type_split[-2] + '/' + model_type_split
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
            
            max_time = 240
            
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
    model.eval()
    return model, processor


def setup_model_qwenvl2(model_type,  rank=0, world_size=1):
    '''
    
    '''
    # load_model(model_type='Qwen2.5-VL-7B-Instruct')

    # model_type='Qwen2.5-VL-3B-Instruct'

    # exp_name="0318_debug_v1"

    # enlarge_max_length_flag=False
    print('\nload QA model and processor-------------')
    print(
        {
            'model_type': model_type,
            # 'exp_name': exp_name,
            'rank': rank,
        }
    )
    '''

    '''
    if 's3' in model_type:
        
        model_type_split = model_type.split('/')
        # tmp_path = '/tmp/' + model_type_split[-2] + '/' + model_type_split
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
            
            max_time = 240
            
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
    
    # with open('/tmp/' + 'temp.txt', ) as f:
    #     lines = f.readlines()[0].strip()
    #     print('\nlines')
    #     print(lines)
    #     tmp_model_path = lines
    
    processor = AutoProcessor.from_pretrained(tmp_model_path)
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
            tmp_model_path,
            
            # config=config,  # added config
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            use_sliding_window=True,
            device_map="cuda" if world_size == 1 else 'cuda:' + str(rank),
            local_files_only=True,
        )
    model.eval()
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

def process_work_items(rank, world_size, work_items, args):
    
    #  video_dir_path, model_base, device, checkpoint_dir, resume=False, use_cache=False

    
    model_base = args.model_base
    device = 'cuda' if world_size == 1 else 'cuda:'  + str(rank)
    
    

    # resume = args.resume
    use_cache = args.use_cache
    
    print('\ndevice')
    print(device)
    
    print('\nuse cache: %d' % use_cache)
    
    if world_size == 1:
        pass
    else:
        import math
        
        split_length = math.ceil(len(work_items) / world_size)
        
        work_items = work_items[int(rank * split_length): int((rank+1)*split_length)]

        print('\nsplitting work items')
        print(len(work_items))
        print(work_items[:5])
        



    

    model, processor = setup_model_qwenvl25(args.grounding_eval_model, rank, world_size)
    
    if args.qa_flag:
        print('\nEvaluting using qa model')
        model_qa, processor_qa = setup_model_qwenvl2(args.model_base_qa, rank, world_size)

    # item_ids = [f"{item['vid']}_{item['sentence_idx']}" for item in work_items]
    remaining_items = [(i, item) for i, item in enumerate(work_items)]

    
    print(f"Processing {len(remaining_items)} out of {len(work_items)} items")
    
    pbar = tqdm(remaining_items)
    
    all_iou_dict_list = []
    for idx, (_, item) in enumerate(pbar):
        # vid = item['vid']
        # ann = item['ann']
        # sentence_idx = item['sentence_idx']
        # item_id = f"{vid}_{sentence_idx}"
        
        prompt = GROUND_TEMPLATE.replace('[EVENT]', item['query'])
        

        duration = item['duration'] if 'duration' in item else get_duration(item['video_path'])
        video_path = None
        
        video_path = item['video_path']
        
        # for ext in ['mp4', 'mkv', 'webm']:
        #     path = os.path.join(video_dir_path, f"{vid}.{ext}")
        #     if os.path.isfile(path):
        #         video_path = path
        #         break
        
        this_data = {k:v for k, v in item.items()}
        
        gt_timestamp = item['span']
        
        print_flag = (idx < 3)
        if idx < 3:
            print('\nidx: %d' % idx)
            print(this_data)
            
            print(
                {
                    'video_path': video_path,
                    'prompt': prompt,
                    'device': device,
                    'use_cache': use_cache,
                }
            )
            
        if True:
            # try:
            if True: #
                ans, video_read_success = inference(video_path, prompt, model, processor, device=device, use_cache=use_cache, max_frames_grounding=args.max_frames_grounding, print_flag=print_flag)
                # print('prompt', prompt)
                # print('ans', ans)
                this_data['prompt'] = prompt
                
                # this_data['ans'] = ans
                sp, ep = parse_timestamp_output(ans)
                
                if print_flag:
                    print('\nidx=%d' % idx)
                    print(
                        {
                            'gt_timestamp(list)': gt_timestamp,
                            'pred_timestamp': [sp, ep]
                        }
                    )
                if sp is None:
                    print(f'\nInvalid grounding output: [{sp}, {ep}]')
                    sp, ep = 0, duration 
                    
                selected = [sp, ep]
                # selected = this_data['grounding_pred'][0]
                # sp, ep = selected
                
                '''
                New hypers
                    1. grounding_qa_interval_type = min_len or enlarged (min_len=32 videomind / enlarged 20%)
                    2. grounding_context_min_len (32)
                    2. grounding_context_ratio =0.4 (+- 20%)
                    3. grounding_context_min_time = 10 (+- 5s)
                '''
                if args.grounding_qa_interval_type == 'min_len':
                    min_len = args.grounding_context_min_len
                    
                elif args.grounding_qa_interval_type == 'enlarged':
                    min_len = max((ep - sp) * (1+ args.grounding_context_ratio), (ep - sp) + args.grounding_context_min_time)
                else:
                    raise NotImplementedError
                
                # followed videomind..
                # only 1 predictions
                this_data['grounding_pred'] = [[sp, ep]]
                
                s, e = parse_span(selected, duration, min_len)
                
                
                if print_flag:
                    print(
                        {
                            '[sp, ep]': [sp, ep],
                            'grounding_qa_interval_type': args.grounding_qa_interval_type,
                            'grounding_context_min_len': args.grounding_context_min_len,
                            'grounding_context_ratio': args.grounding_context_ratio,
                            'grounding_context_min_time': args.grounding_context_min_time,
                        }
                    )
                    print('\nfinal grounded interval')
                    print(
                        {
                            'duration': duration,
                            's, e': [s, e],
                        }
                    )
                #######################################################
                # grounded qa
                response = grounded_qa_forward(
                    s, 
                    e,
                    use_subtitle_flag=args.use_subtitle_flag,
                    anno=item,
                    model=model_qa,  # qa model
                    processor=processor_qa,
                    max_new_tokens=128,
                    device=device,
                    use_cache=use_cache,
                    print_flag=print_flag,
                    max_frames_qa=args.max_frames_qa,
                )
                
                this_data['response'] = response
                
                this_data['video_read_success'] = video_read_success
                
                # each_save_path = args.save_root_path + args.exp_name + '/' + this_data['qid'] + '.json'
                # with open(each_save_path, 'w') as f:
                #     json.dump(this_data, f)
                
                if idx < 3:
                    print('\nthis_data')
                    print(this_data)
                    
                all_iou_dict_list.append(this_data)
                


    return  all_iou_dict_list




def evaluate( args):

    
    # work_items = create_work_items(data, args.dataset)
    work_items = get_annos(
        dataset_name=args.dataset,
        # model_type=args.grounding_eval_model
    )
    # debug
    # work_items = work_items[:10]
    
    multiprocess_device_count = torch.cuda.device_count()
    
    print('\nYou are running on %d devices' % multiprocess_device_count)
    
    this_save_path = args.save_root_path + args.exp_name + '/'
    
    print('\nthis_save_path')
    print(this_save_path)
    
    # os.makedirs(this_save_path, exist_ok=True)
    
    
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
            
            'save_root_path': args.save_root_path,
            'model_path': args.model_base,
            'use_cache': args.use_cache,
        }
    )

    this_save_path_final = args.save_root_path + args.exp_name + '_ALL.json'
    
    # save
    with open(this_save_path_final, 'w') as f:
        json.dump(output_list, f)

    video_read_success_list = [x['video_read_success'] for x in output_list]
    print('\nvideo read success, %d/%d=%.3f' % (
        sum(video_read_success_list),
        len(video_read_success_list),
        sum(video_read_success_list) / len(video_read_success_list)
    ))
    ##############################
    # evaluate nextgqa or cgbench, followed Videomind
    evaluate_nextgqa_or_cgbench(
        output_list,
        dataset=args.dataset
    )
    # return ious, recall
    
   
    



if __name__=='__main__':
    args = get_args()



    evaluate(args)