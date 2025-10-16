from data_configs import DATASETS
import argparse
import numpy as np
import json
from tqdm import tqdm
import os
import re
import pickle
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import random

from collections import defaultdict

VIDEO_INFO_CACHE = {}


################################
# read from ceph
# from ckpt_from_ceph_0303 import read_from_ceph, delete_ceph_cache
import time



import functools
import multiprocessing as mp

from multiprocessing import Pool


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
    
    # save_root_path = './eval_results/'
    args = parser.parse_args()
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
    
    return args

def calc_iou(candidates, gt):
    start, end = candidates[:,0], candidates[:,1]
    s, e = gt[0], gt[1]
    inter = np.minimum(end, e) - np.maximum(start, s)
    union = np.maximum(end, e) - np.minimum(start, s)
    return inter.clip(min=0) / union

def cached_process_vision_info(messages, return_video_kwargs=False):
    global VIDEO_INFO_CACHE
    
    video_path = None
    for msg in messages:
        for content in msg.get('content', []):
            if isinstance(content, dict) and 'video' in content:
                video_path = content['video']
                break
    
    cache_key = f"{video_path}_{return_video_kwargs}"
    if cache_key in VIDEO_INFO_CACHE:
        return VIDEO_INFO_CACHE[cache_key]
    
    result = process_vision_info(messages, return_video_kwargs=return_video_kwargs)
    VIDEO_INFO_CACHE[cache_key] = result
    
    return result

def inference(video_path, prompt, model, processor, max_new_tokens=2048, device="cuda:0", use_cache=False):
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
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    image_inputs, video_inputs, video_kwargs = cached_process_vision_info(messages, return_video_kwargs=True)
    fps_inputs = video_kwargs['fps']
    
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
    return output_text[0]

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


def create_work_items(data, dataset_name):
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

    return work_items

def setup_model(model_type,  rank=0, world_size=1):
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
    
    video_dir_path = args.video_dir_path
    
    model_base = args.model_base
    device = 'cuda' if world_size == 1 else 'cuda:'  + str(rank)
    
    
    checkpoint_dir = args.checkpoint_dir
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
        
    ious = []
    thresh = np.array([0.3, 0.5, 0.7])
    recall = np.array([0, 0, 0])
    

    processed_items = set()
    

    model, processor = setup_model(model_base, rank, world_size)
    
    item_ids = [f"{item['vid']}_{item['sentence_idx']}" for item in work_items]
    remaining_items = [(i, item) for i, (item, item_id) in enumerate(zip(work_items, item_ids)) 
                      if  item_id not in processed_items]
    
    if not remaining_items:
        print("All items already processed")
        return ious, recall
    
    print(f"Processing {len(remaining_items)} out of {len(work_items)} items")
    
    pbar = tqdm(remaining_items)
    
    all_iou_dict_list = []
    for idx, (_, item) in enumerate(pbar):
        vid = item['vid']
        ann = item['ann']
        sentence_idx = item['sentence_idx']
        item_id = f"{vid}_{sentence_idx}"
        
        prompt = GROUND_TEMPLATE.replace('[EVENT]', ann['sentences'][sentence_idx])
        
        # 确定视频路径
        duration = ann['duration'] if 'duration' in ann else ann['video_duration']
        video_path = None
        
        video_path = os.path.join(video_dir_path, f"{vid}.mp4")
        
        # for ext in ['mp4', 'mkv', 'webm']:
        #     path = os.path.join(video_dir_path, f"{vid}.{ext}")
        #     if os.path.isfile(path):
        #         video_path = path
        #         break
        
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
                ans = inference(video_path, prompt, model, processor, device=device, use_cache=use_cache)
                # print('prompt', prompt)
                # print('ans', ans)
                this_data['prompt'] = prompt
                
                this_data['ans'] = ans
                sp, ep = parse_timestamp_output(ans)
                
                if idx < 3:
                    print('\nprompt')
                    print(prompt)
                    
                    print('\nans')
                    print(ans)
                    
                    print(f"Parsed times: {sp}, {ep}")
                    print(f"Ground truth: {ann['timestamps'][sentence_idx]}")
                    print('-' * 50)
                
                if (sp is not None) and (ep is not None):
                    s, e = ann['timestamps'][sentence_idx]
                    iou_ = (min(e, ep) - max(s, sp)) / (max(e, ep) - min(s, sp))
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
                    
                if idx < 3:
                    print('\nthis_data')
                    print(this_data)
                    
                all_iou_dict_list.append(this_data)
                
                processed_items.add(item_id)
                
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
    dataset = DATASETS[args.dataset]
    # video_dir_path = dataset['video_path']
    video_dir_path = args.video_dir_path
    
    work_items = create_work_items(data, args.dataset)
    
    multiprocess_device_count = torch.cuda.device_count()
    
    print('\nYou are running on %d devices' % multiprocess_device_count)
    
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
    get_all_metrics([x['iou'] for x in output_list],prefix='')
    # return ious, recall
    
 
    
    this_save_path_final = args.save_root_path + args.exp_name + '_ALL.json'
    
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
    assert args.dataset in DATASETS
    dataset = DATASETS[args.dataset]
    assert args.split in dataset['splits']
    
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
    with open(dataset['splits'][args.split]['annotation_file']) as f:
        data = json.load(f)

    evaluate(data, args)