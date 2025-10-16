import re
import nncore

import csv

import json

import os

from decord import VideoReader

import io


from petrel_client.client import Client

client = Client('~/petreloss.conf', enable_mc=True)

import pandas as pd 

def parse_query(query):
    return re.sub(r'\s+', ' ', query).strip().strip('.').strip()


def parse_question(question):
    return re.sub(r'\s+', ' ', question).strip()


def load_nextgqa_annos(split='test'):
    
    
    root_path = 'your_VideoMind/'
    
    
    ANNO_PATH_TEST = root_path + 'data/nextgqa/test.csv'
    
    SPAN_PATH_TEST = root_path + 'data/nextgqa/gsub_test.json'


    assert split in ( 'test')  # 'valid',

    VIDEO_ID_MAP = root_path + 'data/nextgqa/map_vid_vidorID.json'
    
    SOURCE = 'nextgqa'
    
    DATA_TYPE = 'multimodal'
    
    
    VIDEO_ROOT = 'phdd2:s3://nextqa'
    
    # if split == 'valid':
    #     anno_path = ANNO_PATH_VALID
    #     raw_spans = nncore.load(SPAN_PATH_VALID)
    # else:
    
    if True: 
        anno_path = ANNO_PATH_TEST
        raw_spans = nncore.load(SPAN_PATH_TEST)

    with open(anno_path, mode='r') as f:
        reader = csv.DictReader(f)
        raw_annos = [d for d in reader]

    video_id_map = nncore.load(VIDEO_ID_MAP)

    annos = []
    for raw_anno in raw_annos:
        vid = raw_anno['video_id']
        qid = raw_anno['qid']

        video_id = video_id_map[vid]

        query = parse_query(raw_anno['question'].capitalize() + '?')
        question = parse_question(raw_anno['question'].capitalize() + '?')
        options = [raw_anno[k].capitalize() for k in ('a0', 'a1', 'a2', 'a3', 'a4')]
        answer = raw_anno['answer'].capitalize()
        ans = chr(ord('A') + options.index(answer))

        anno = dict(
            source=SOURCE,
            data_type=DATA_TYPE,
            video_path=nncore.join(VIDEO_ROOT, video_id + '.mp4'),
            duration=raw_spans[vid]['duration'],
            query=query,
            question=question,
            options=options,
            answer=answer,
            ans=ans,
            span=raw_spans[vid]['location'][qid],
            task=raw_anno['type'])

        annos.append(anno)

    return annos

def load_rextime_annos(split='valid'):
    root_path = 'your_VideoMind/'
    
    ANNO_PATH_TRAIN = root_path +  'data/rextime/rextime_train.json'
    ANNO_PATH_VALID = root_path +   'data/rextime/rextime_val.json'
    ANNO_PATH_TEST = root_path +   'data/rextime/rextime_test_release.json'

    VIDEO_ROOT_ANET = 'phdd2:s3://anet/ANet_320p_fps30/val/'
    VIDEO_ROOT_QVHL = 'phdd2:s3://qvhighlight/videos/'

    DURATIONS_ANET =  root_path +  'data/activitynet/durations.json'
    DURATIONS_QVHL = root_path +   'data/qvhighlight/durations.json'

    if split == 'train':
        raw_annos = nncore.load(ANNO_PATH_TRAIN)
    elif split == 'valid':
        raw_annos = nncore.load(ANNO_PATH_VALID)
    else:
        print('WARNING: Test split does not have ground truth annotations')
        raw_annos = nncore.load(ANNO_PATH_TEST)

    durations_anet = nncore.load(DURATIONS_ANET)
    durations_qvhl = nncore.load(DURATIONS_QVHL)

    annos = []
    
    SOURCE = 'rextime'
    DATA_TYPE = 'multimodal'

    UNIT = 1.0
    MIN_LEN = 64
    
    for raw_anno in raw_annos:
        vid = raw_anno['vid']

        if len(vid) == 13:
            video_path = nncore.join(VIDEO_ROOT_ANET, vid + '.mp4')
            duration = durations_anet[vid]
        else:
            video_path = nncore.join(VIDEO_ROOT_QVHL, vid + '.mp4')
            duration = durations_qvhl[vid]

        anno = dict(
            source=SOURCE,
            data_type=DATA_TYPE,
            video_path=video_path,
            duration=duration,
            query=parse_query(raw_anno['question']),
            question=parse_question(raw_anno['question']),
            options=[o.capitalize() for o in raw_anno['options']],
            answer=raw_anno['answer'].replace('From <s0> to <e0>, ', '').capitalize(),
            ans=raw_anno['ans'],
            span=[raw_anno['span']],
            task=raw_anno['category'])

        annos.append(anno)

    return annos
    

def load_cg_bench_annos( split='test'):
    assert split == 'test'

    root_path = 'your_VideoMind/'
    
    ANNO_PATH_TEST = root_path + 'data/cgbench/cgbench_mini.json'

    # VIDEO_ROOT = 'data/cgbench/videos_3fps_480_noaudio'
    VIDEO_ROOT = 'phdd2:s3://CGBench/cg_videos_720p'
    
    SUBTITLE_ROOT = root_path + 'data/cgbench/subtitles'
    DURATIONS = root_path +  'data/cgbench/durations.json'


    raw_annos = nncore.load(ANNO_PATH_TEST)

    durations = nncore.load(DURATIONS)

    annos = []
    for raw_anno in raw_annos:
        vid = raw_anno['video_uid']

        anno = dict(
            source='cgbench',
            data_type='multimodal',
            video_path=nncore.join(VIDEO_ROOT, vid + '.mp4'),
            subtitle_path=nncore.join(SUBTITLE_ROOT, vid + '.srt'),
            duration=durations[vid],
            query=parse_query(raw_anno['question']),
            question=parse_question(raw_anno['question']),
            options=[o.capitalize() for o in raw_anno['choices']],
            answer=raw_anno['answer'].capitalize(),
            ans=raw_anno['right_answer'],
            span=raw_anno['clue_intervals'],
            task=raw_anno['sub_category'],
            domain=raw_anno['domain'])

        annos.append(anno)

    return annos


def get_duration(path, num_threads=1):
    # sometimes the video is loaded as a list of frames
    if isinstance(path, list):
        return len(path)

    # vr = VideoReader(path, num_threads=num_threads)
    
                
    if 's3://' in path:
        video_bytes = client.get(path)
        vr = VideoReader(io.BytesIO(video_bytes), num_threads=num_threads)
    else:
        vr = VideoReader(path, num_threads=num_threads)
    
    
    duration = len(vr) / vr.get_avg_fps()
    return duration

def load_mvbench_annos( split='test', sample_frames=32):
    assert split == 'test'

    VIDEO_ROOT_PATH = 'sssd:s3://myBucket_donglu/MVBench/'
    annos = []
    
    META_DATA = [('Episodic Reasoning', 'episodic_reasoning.json', 'tvqa/frames_fps3_hq', 'frame'),
                ('Action Sequence', 'action_sequence.json', 'star/Charades_v1_480', 'video'),
                ('Action Prediction', 'action_prediction.json', 'star/Charades_v1_480', 'video'),
                ('Action Antonym', 'action_antonym.json', 'ssv2_video', 'video'),
                ('Fine-grained Action', 'fine_grained_action.json', 'Moments_in_Time_Raw/videos', 'video'),
                ('Unexpected Action', 'unexpected_action.json', 'FunQA_test/test', 'video'),
                ('Object Existence', 'object_existence.json', 'clevrer/video_validation', 'video'),
                ('Object Interaction', 'object_interaction.json', 'star/Charades_v1_480', 'video'),
                ('Object Shuffle', 'object_shuffle.json', 'perception/videos', 'video'),
                ('Moving Direction', 'moving_direction.json', 'clevrer/video_validation', 'video'),
                ('Action Localization', 'action_localization.json', 'sta/sta_video', 'video'),
                ('Scene Transition', 'scene_transition.json', 'scene_qa/video', 'video'),
                ('Action Count', 'action_count.json', 'perception/videos', 'video'),
                ('Moving Count', 'moving_count.json', 'clevrer/video_validation', 'video'),
                ('Moving Attribute', 'moving_attribute.json', 'clevrer/video_validation', 'video'),
                ('State Change', 'state_change.json', 'perception/videos', 'video'),
                ('Fine-grained Pose', 'fine_grained_pose.json', 'nturgbd', 'video'),
                ('Character Order', 'character_order.json', 'perception/videos', 'video'),
                ('Egocentric Navigation', 'egocentric_navigation.json', 'vlnqa', 'video'),
                ('Counterfactual Inference', 'counterfactual_inference.json', 'clevrer/video_validation', 'video')]

    DATA_ROOT = 'your_VideoMind/data/mvbench'

    for meta in META_DATA:
        raw_annos = nncore.load(nncore.join(DATA_ROOT, 'json', meta[1]))

        print_flag = True
        for raw_anno in raw_annos:
            video_name = nncore.join(meta[2], raw_anno['video'])
            # video_path = nncore.join(VIDEO_ROOT_PATH, 'video', video_name)
            video_path = nncore.join(VIDEO_ROOT_PATH,  video_name)
            if meta[3] == 'frame':
                if 's3' not in video_path:
                    num_frames = len(nncore.ls(video_path, ext='.jpg'))
                else:
                    if video_path.endswith('/'):
                        pass
                    else:
                        video_path = video_path + '/'
                        
                    # read from ceph
                    generator = client.list(video_path)
                    file_list = []
                    for file in generator:
                        file_list.append(file)
                    
                    num_frames = len(file_list)
                    
                    if print_flag:
                        print('\nvideo path: %s ' % video_path)
                        print(len(file_list))
                        print(file_list)
                        print_flag = False
                        
                video_path = [
                    nncore.join(video_path, f'{i:0>5}.jpg')
                    for i in range(1, num_frames + 1, num_frames // (sample_frames - 1))
                ][:sample_frames]

                # fps=3 for TVQA
                duration = num_frames / 3
            else:
                duration = get_duration(video_path)
                
            options = raw_anno['candidates']
            answer = raw_anno['answer']
            ans = chr(ord('A') + options.index(answer))
            '''
            source=SOURCE,
            data_type=DATA_TYPE,
            video_path=nncore.join(VIDEO_ROOT, video_id + '.mp4'),
            duration=raw_spans[vid]['duration'],
            query=query,
            question=question,
            options=options,
            answer=answer,
            ans=ans,
            span=raw_spans[vid]['location'][qid],
            task=raw_anno['type'])

            '''
            anno = dict(
                source='mvbench',
                data_type='multimodal',
                video_path=video_path,
                query=parse_query(raw_anno['question']),
                question=parse_question(raw_anno['question']),
                options=options,
                answer=answer,
                ans=ans,
                duration=duration,
                span=[[0,1]],  # fake multi_gt
                task=meta[0])

            annos.append(anno)

    return annos

def load_videomme_annos(split='test'):
    
    ANNO_PATH = 'your_VideoMind/data/videomme/test-00000-of-00001.parquet'

    VIDEO_ROOT = 'shdd:s3://VideoMME_0629/videos/'
    SUBTITLE_ROOT = 'your_VideoMind/data/videomme/subtitles'

    assert split == 'test'

    raw_annos = pd.read_parquet(ANNO_PATH).to_dict(orient='records')

    annos = []
    for raw_anno in raw_annos:
        vid = raw_anno['videoID']

        options = raw_anno['options'].tolist()

        assert len(options) == 4
        assert all(any(o.startswith(k) for k in ('A. ', 'B. ', 'C. ', 'D. ')) for o in options)

        options = [o[3:] for o in options]
        ans = raw_anno['answer']
        answer = options[ord(ans) - ord('A')]
        assert ans in 'ABCD'

        video_path = nncore.join(VIDEO_ROOT, vid + '.mp4')
        # duration = get_duration(video_path)
        anno = dict(
            source='videomme',
            data_type='multimodal',
            video_path=nncore.join(VIDEO_ROOT, vid + '.mp4'),
            query=parse_query(raw_anno['question']),
            question=parse_question(raw_anno['question']),
            options=options,
            answer=answer,
            ans=ans,
            span=[[0, 1]], # fake multi gt
            # duration=duration,
            task=raw_anno['duration'])

        annos.append(anno)

    return annos

def get_annos(dataset_name='nextgqa'):
    
    if dataset_name == 'nextgqa':
        annos = load_nextgqa_annos(split='test')
    elif dataset_name == 'cgbench':
        annos = load_cg_bench_annos(split='test')
    elif dataset_name == 'rextime':
        annos = load_rextime_annos(split='valid')
    elif dataset_name == 'mvbench':
        annos = load_mvbench_annos(split='test')
    elif dataset_name == 'videomme':
        annos = load_videomme_annos(split='test')
    else:
        raise NotImplementedError
    
    print('\nannos')
    print(len(annos))
    print(annos[:3])
    
    for i, anno in enumerate(annos):
        
        if i < 3:
            print('\ni=%d' % (i))
            print(anno)
        else:
            break
    return annos

def merge_output_files(root_path: str, num_chunks: int = 8, output_prefix: str = 'output_', output_suffix: str = '.json', ) -> None:
    '''
    Merge JSON files output_0.json ... output_{num_chunks-1}.json in root_path into one file,
    preserving the original order of the dataset prior to chunking.

    Args:
        root_path (str): Directory containing the chunked JSON files.
        num_chunks (int): Number of chunks (default: 8).
        output_prefix (str): Prefix of each chunk file (default: 'output_').
        output_suffix (str): Suffix/extension of each chunk file (default: '.json').
        merged_name (str): Filename for the merged JSON (default: 'merged.json').

    The original splitting logic was:
        chunks = [annos[i::num_chunks] for i in range(num_chunks)]
    This function reverses that split, interleaving elements from each chunk in turn.
    '''
    # Load all chunks into memory
    chunks = []
    max_len = 0
    for i in range(num_chunks):
        fname = os.path.join(root_path, f"{output_prefix}{i}{output_suffix}")
        if not os.path.isfile(fname):
            raise FileNotFoundError(f"Chunk file not found: {fname}")
        with open(fname, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if not isinstance(data, list):
                raise ValueError(f"Expected list in {fname}, got {type(data)}")
            chunks.append(data)
            max_len = max(max_len, len(data))

    # Interleave chunks to restore original order
    merged = []
    for idx in range(max_len):
        for chunk in chunks:
            if idx < len(chunk):
                merged.append(chunk[idx])

    return merged

   
