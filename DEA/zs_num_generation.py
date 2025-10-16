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
from qwen_vl_utils import process_vision_info
import random

# VIDEO_INFO_CACHE = {}


################################
# read from ceph
# from ckpt_from_ceph_0303 import read_from_ceph, delete_ceph_cache
import time


# get datasets
from get_multi_source_dataset import get_meta_file


import functools
import multiprocessing as mp

from multiprocessing import Pool

def get_args():
    parser = argparse.ArgumentParser(description='Evaluation for training-free video temporal grounding (Single GPU Version)')
    parser.add_argument('--dataset', default='charades', type=str, help='Specify the dataset.')
    # video_dir_path
    # parser.add_argument('--video_dir_path', default='charades', type=str,)
    parser.add_argument('--exp_name', default='charades', type=str,)
    # parser.add_argument('--split', default='default', type=str, help='Specify the split.')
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
    
    
    parser.add_argument("--base_dataset_size", type=int, default=2000)
    
    parser.add_argument("--this_dataset_fold_index", type=int, default=0)
    
    parser.add_argument("--video_fps", type=float, default=2)
    
    # base_dataset_size, this_dataset_fold_index
    # save_root_path = './eval_results/'
    args = parser.parse_args()
    print('\nargs')
    print(
        {
            'args.dataset': args.dataset,
            'exp_name': args.exp_name,
            # 'video_dir_path': args.video_dir_path,
            'save_root_path': args.save_root_path,
            'model_path': args.model_base,
            'use_cache': args.use_cache,
            'model_train_flag': args.model_train_flag,
            'text_before_video_flag': args.text_before_video_flag,
            
            'video_fps': args.video_fps,
        }
    )
    
    key_list = [
        
        'exp_name',
        'dataset',
        'base_dataset_size',
        
        'this_dataset_fold_index',
        
        'video_fps',
    ]
    print('\nhypers')
    print(
        {
            k: getattr(args, k) for k in key_list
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
    # global VIDEO_INFO_CACHE
    
    video_path = None
    for msg in messages:
        for content in msg.get('content', []):
            if isinstance(content, dict) and 'video' in content:
                video_path = content['video']
                break
    
    # cache_key = f"{video_path}_{return_video_kwargs}"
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


def inference(video_path, generation_config, prompt, model, processor, max_new_tokens=2048, device="cuda:0", use_cache=False, text_before_video_flag=False, video_fps=2, print_flag=False):
    
    if text_before_video_flag:
        raise NotImplementedError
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
        
        if video_fps == 2:
            messages = [
                {"role": "user", "content": [
                        
                        {"video": video_path, 
                        "total_pixels": 3584 * 28 * 28, 
                        "min_pixels": 16 * 28 * 28,
                        },
                        {"type": "text", "text": prompt},
                    ]
                },
            ]
        else:
            messages = [
                {"role": "user", "content": [
                        
                        {"video": video_path, 
                        "total_pixels": 3584 * 28 * 28, 
                        "min_pixels": 16 * 28 * 28,
                        
                        ####################################
                        # 减小video_fps和max_frames
                        'max_frames': int(768 / (2 / video_fps)),
                        'fps': video_fps,
                        
                        },
                        {"type": "text", "text": prompt},
                    ]
                },
            ]
    if print_flag:
        print('\nmessages')
        print(messages)
        
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    image_inputs, video_inputs, video_kwargs = cached_process_vision_info(messages, return_video_kwargs=True)
    fps_inputs = video_kwargs['fps']
    
    # exact the same as training
    
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, fps=fps_inputs, padding=True, return_tensors="pt", padding_size='left', add_special_tokens=False)
    inputs = inputs.to(device)

    with torch.no_grad():
        # print('\nuse_cache: %d' % use_cache)
        if True:
            # [1, N]
            # output_ids = model.generate(**inputs, use_cache=True, max_new_tokens=max_new_tokens)
            
            # [K, N]
            output_ids_multiple_generation = model.generate(
                **inputs,
                # use_cache=True,
                generation_config=generation_config
            )
            
            # not support single/multi?
            output_ids = output_ids_multiple_generation[:1]
        else:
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
        
        print('\ngeneration_config')
        print(generation_config)
        
        print('\noutput_ids multiple generation')
        print_with_shape(output_ids_multiple_generation)
        
        print('\ninputs.input_ids')
        print_with_shape(inputs.input_ids)
        
        
    ########################################
    # training output
    generated_ids = [output_ids_multiple_generation[i][len(inputs.input_ids[0]):] for i in range(len(output_ids_multiple_generation))]
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    multiple_output = output_text

    if print_flag:
        print('\nbase output')
        print(base_output)
        
        print('\nmultiple output')
        print(multiple_output)
        
    return base_output, multiple_output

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

def create_work_items(data, args):
    work_items = []
    
    # qid = 0
    # for vid, ann in data.items():
    #     for i in range(len(ann['sentences'])):
    #         work_items.append({
    #             'vid': vid,
    #             'ann': ann,
    #             'sentence_idx': i,
    #             'qid': str(qid),
    #         })
            
    #         qid += 1
    
    '''
     dict(
            source='qvhighlights',
            data_type='grounding',
            video_path=nncore.join(video_root_path, vid + '.mp4'),
            duration=raw_anno['duration'],
            query=parse_query(raw_anno['query']),
            span=raw_anno.get('relevant_windows'),
            vid=vid,
            qid=qid)
    
     # base_dataset_size, this_dataset_fold_index
    '''
    this_start_index = args.base_dataset_size * args.this_dataset_fold_index
    this_end_index = args.base_dataset_size * (1 + args.this_dataset_fold_index)
    # assert this_end_index + 1 >= len(data), 'Your split is wrong!!!!' 
    
    
    print('\ndataset size: %d, this start/end index: %d-%d' % (
        len(data),
        this_start_index,
        this_end_index,
    ))
    data = data[this_start_index:this_end_index]
    
    print('\nthis split final: %d' % (
        len(data)
    ))
    for i, sub_data in enumerate(data):
        
        this_new_data = {
            'video_path': sub_data['video_path'],
            'query': sub_data['query'],
            'gt_timestamp': sub_data['span'],
            
            'sentence_idx': 0,
            'qid': str(this_start_index + i),
        }
        
        if i < 3:
            print('\ni=%d' % i)
            print(sub_data)
            print('\nnew data')
            print(this_new_data)
            
        work_items.append(
            this_new_data
        )
    # 随机打乱列表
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
    # 去除可能的 ```json 或 ``` 包裹
    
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

def process_work_items(rank, world_size, work_items, args):
    
    #  video_dir_path, model_base, device, checkpoint_dir, resume=False, use_cache=False
    
    # video_dir_path = args.video_dir_path
    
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
        
    ious = []
    thresh = np.array([0.3, 0.5, 0.7])
    recall = np.array([0, 0, 0])
    

    model, processor = setup_model(model_base, rank, world_size, model_train_flag)
    
    # item_ids = [f"{item['vid']}_{item['sentence_idx']}" for item in work_items]
    # remaining_items = [(i, item) for i, (item, item_id) in enumerate(zip(work_items, item_ids)) 
                    #   if  item_id not in processed_items]
    
    remaining_items = work_items
    
    
    if not remaining_items:
        print("All items already processed")
        return ious, recall
    
    print(f"Processing {len(remaining_items)} out of {len(work_items)} items")
    
    pbar = tqdm(remaining_items)
    
    
    generation_config = GenerationConfig(
            max_new_tokens=1024,
            do_sample=True,  
            temperature=1, # HACK
            num_return_sequences=8,
            pad_token_id=processor.tokenizer.pad_token_id,
            
            # top_k=2,
            # top_p=0.001,
        )
    
    print('\ngeneration_config')
    print(generation_config)
    
    all_iou_dict_list = []
    for idx, item in enumerate(pbar):
        # vid = item['vid']
        # ann = item['ann']
        # sentence_idx = item['sentence_idx']
        # item_id = f"{vid}_{sentence_idx}"
        
        # prompt = GROUND_TEMPLATE.replace('[EVENT]', ann['sentences'][sentence_idx])
        
        # sentence_query = ann['sentences'][sentence_idx]
        
        '''
                    'video_path': sub_data['video_path'],
            'query': sub_data['query'],
            'gt_timestamp': sub_data['span'],
            
            'sentence_idx': 0,
            'qid': str(this_start_index + i),
        '''
        gt_timestamp = item['gt_timestamp']
        sentence_query = item['query']
        
        prompt = "Give the query: '" + sentence_query + "', when does the described content occur in the video? Provide the result in json format with {start:xx, end:xx}, use second format for time depiction."

        
        video_path = item['video_path']

        
        this_data = {k:v for k, v in item.items()}
        
        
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
                ans, ans_multiple = inference(video_path, generation_config, prompt, model, processor, device=device, use_cache=use_cache, text_before_video_flag=text_before_video_flag, video_fps=args.video_fps, print_flag=(idx < 5))
                # print('prompt', prompt)
                # print('ans', ans)
                # this_data['prompt'] = prompt
                
                this_data['ans_multiple'] = ans_multiple
                
                
                this_data['ans'] = ans
                # sp, ep = parse_timestamp_output(ans)
                
                sp, ep = extract_dict_values(
                    ans,
                    print_flag=(idx < 3)
                )
                if idx < 3:
                    print(f"Parsed times: {sp}, {ep}")
                    print(f"Ground truth: {gt_timestamp}")
                    print('-' * 50)
                
                if (sp != -1) and (ep != -1):
                    s, e = gt_timestamp
                    
                    if (max(e, ep) - min(s, sp)) != 0:
                        iou_ = (min(e, ep) - max(s, sp)) / (max(e, ep) - min(s, sp))
                    else:
                        iou_ = 0
                        
                    this_iou = max(iou_, 0)
                    ious.append(this_iou)
                    recall += (thresh <= iou_)
                    
                    # all_iou_dict[ann['qid']] = this_iou
                    
                    this_data['iou'] = this_iou
                else:
                    ious.append(0)
                    
                    # all_iou_dict[ann['qid']] = 0
                    this_data['iou'] = 0
                
                # each_save_path = args.save_root_path + args.exp_name + '/' + this_data['qid'] + '.json'
                # with open(each_save_path, 'w') as f:
                #     json.dump(this_data, f)
                    
                    
                all_iou_dict_list.append(this_data)
                
                # processed_items.add(item_id)
                
                # if (idx + 1) % 5 == 0 or idx == len(remaining_items) - 1:
                #     state = {
                #         'processed_items': processed_items,
                #         'ious': ious,
                #         'recall': recall
                #     }
                #     save_checkpoint(checkpoint_path, state)
                    
                miou = sum(ious) / len(ious) if ious else 0
                recall_str = str(recall / len(ious) if ious else [0, 0, 0])
                pbar.set_postfix({"mIoU": miou, 'recall': recall_str})
                
            # except Exception as e:
            #     print(f"Error processing {vid}_{sentence_idx}: {e}")
    
    print('=== final result ===')
    # if ious:
    print('mIoU:', sum(ious) / len(ious))
    for th, r in zip(thresh, recall):
        print(f'R@{th}:', r / len(ious))
                
    return  all_iou_dict_list

def evaluate(data, args):
    
    # video_dir_path = dataset['video_path']
    # video_dir_path = args.video_dir_path
    
    # 拆分大的split
    work_items = create_work_items(data, args)
    
    multiprocess_device_count = torch.cuda.device_count()
    
    print('\nYou are running on %d devices' % multiprocess_device_count)
    
    this_save_path = args.save_root_path + args.exp_name + '/'
    
    print('\nthis_save_path')
    print(this_save_path)
    
    # os.makedirs(this_save_path, exist_ok=True)
    
    this_save_path_final = args.save_root_path + args.exp_name + '_ALL.json'
    
    print('\nthis_final_save_path: %s' % (
        this_save_path_final
    ))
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
            # 'video_dir_path': args.video_dir_path,
            
            'save_root_path': args.save_root_path,
            'model_path': args.model_base,
            'use_cache': args.use_cache,
        }
    )
    get_all_metrics([x['iou'] for x in output_list],prefix='')
    # return ious, recall
    
    
    
    
    
    
    # save
    with open(this_save_path_final, 'w') as f:
        json.dump(output_list, f)


def get_all_metrics(all_iou_dict, prefix=''):
    
    if type(all_iou_dict) == dict:
        iou_list = list(all_iou_dict.values())
    else:
        iou_list = all_iou_dict
        
    num_samples = len(iou_list)
    
    # Calculate metrics
    miou = np.mean(iou_list) * 100
    r_03 = sum(1 for iou in iou_list if iou >= 0.3) / num_samples * 100
    r_05 = sum(1 for iou in iou_list if iou >= 0.5) / num_samples * 100
    r_07 = sum(1 for iou in iou_list if iou >= 0.7) / num_samples * 100

    # return num_samples, round(miou, 2), round(r_03, 2), round(r_05, 2), round(r_07, 2)
    output_dict = {
        'num_samples': num_samples,
        'mIoU': round(miou, 2),
        'IoU>0.3': round(r_03, 2),
        'IoU>0.5': round(r_05, 2),
        'IoU>0.7': round(r_07, 2),
        
    }
    
    print('\n%s iou computation------------------------------------' % prefix)
    print(output_dict)
    
    return output_dict

if __name__=='__main__':
    args = get_args()


    print('evaluating', args.dataset, )
    
    
    print('\nargs')
    print(
        {
            'args.dataset': args.dataset,
            
            # 'video_dir_path': args.video_dir_path,
            'model_path': args.model_base,
            'use_cache': args.use_cache,
        }
    )
    
    # load data
    annos = get_meta_file(args.dataset)
    
    evaluate(annos, args)