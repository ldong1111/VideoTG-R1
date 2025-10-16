import json

import nncore
import re

import numpy as np

import random

from collections import OrderedDict, Counter


import io

from petrel_client.client import Client

client = Client('~/petreloss.conf', enable_mc=True)

from decord import VideoReader

from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm

import os

try:
    from src.open_r1.get_example_label import label_examples
except Exception as e:
    from get_example_label import label_examples

import pandas as pd 


def parse_query(query):
    return re.sub(r'\s+', ' ', query).strip().strip('.').strip()

def get_qvhighlight_meta_data(data_path, video_root_path, print_flag=False):
    '''

    '''
    raw_annos = nncore.load(data_path)

    annos = []
    for i, raw_anno in enumerate(raw_annos):
        vid = raw_anno['vid']
        qid = raw_anno['qid']

        if print_flag and i < 3:
            print('\ni=%d' % i)
            print(raw_anno)
            
        # skip samples with multiple moments
        if len(raw_anno['relevant_windows']) > 1:
            continue
        
        anno = dict(
            source='qvhighlights',
            data_type='grounding',
            video_path=nncore.join(video_root_path, vid + '.mp4'),
            duration=raw_anno['duration'],
            query=parse_query(raw_anno['query']),
            span=raw_anno.get('relevant_windows'),
            vid=vid,
            qid=qid)
        
        # only keep single span dataset
        if True: # anno['span'] == 1:
            anno['span'] = anno['span'][0]
            annos.append(anno)

    if print_flag:
        print('\nqvhighlights annos')
        print(len(annos))
        print(annos[:5])
    return annos

def get_didemo_annos(data_path, duration_path, video_root_path, split='train'):
    '''
    '10015567@N08_3655084291_d8b58466fa.mov.mp4'
    '''
    annos = []
    
    
    raw_annos = nncore.load(data_path)
    
    durations = nncore.load(duration_path)
    
    # missing
    
    missing_video_list = ['33195950@N00_7349648576_18848ca0f7.mp4.mp4', '59627558@N00_4659075184_253744838b.3gp.mp4', '71701932@N00_3326901843_c126d74aac.mov.mp4', '43295298@N00_4731778856_6b442c57e5.mov.mp4', '10279741@N00_6757697855_6f83d834a2.wmv.mp4', '73858264@N00_5714645478_f5b65214b4.avi.mp4', '44124421772@N01_2867159874_e39e716b7e.mpg.mp4', '85154009@N00_3183361585_1c1c1143aa.avi.mp4', '9161595@N03_6019640821_67dcbb6797.mov.mp4', '29812295@N07_6093883918_0e9fb3d764.avi.mp4', '77807177@N00_5753455690_1e04ccb364.mp4.mp4', '37996615073@N01_3336195519_579ea4136c.3gp.mp4', '64015205@N00_3934026744_6e1ca97e3b.mp4.mp4', '63513545@N00_4075865949_1e9792e3da.mov.mp4', '58773213@N00_3727553755_cbb12bf1ae.mov.mp4']
    for raw_anno in raw_annos:
        vid = raw_anno['video'].split('.')[0]

        # apply mean on multiple spans
        span = np.array(raw_anno['times']).mean(axis=0).tolist()
        span = [round(span[0] * 5), round((span[1] + 1) * 5)]

        # augment spans during training
        if split == 'train':
            offset = random.randint(-2, 2)
            span = [span[0] + offset, span[1] + offset]
        
        if raw_anno['video'] + '.mp4' not in missing_video_list:
            anno = dict(
                source='didemo',
                data_type='grounding',
                video_path=nncore.join(video_root_path, raw_anno['video'] + '.mp4'),
                duration=durations[vid],
                query=parse_query(raw_anno['description']),
                span=span)

            annos.append(anno)

    return annos

def load_tacos_annos(data_path, video_root_path, split='train'):

    raw_annos = nncore.load(data_path)

    annos = []
    for raw_anno in raw_annos:
        assert len(raw_anno['relevant_windows']) == 1

        vid = raw_anno['vid']

        anno = dict(
            source='tacos',
            data_type='grounding',
            # 's07-d72-cam-002.avi'
            video_path=nncore.join(video_root_path, vid + '-cam-002.avi'),
            duration=raw_anno['duration'],
            query=parse_query(raw_anno['query']),
            span=raw_anno['relevant_windows'])

        if len(anno['span']) != 1:
            print(anno)
        else:
            anno['span'] = anno['span'][0]
            
        annos.append(anno)

    return annos

def load_queryd_annos(vid_path, query_path, span_path, duration_path, video_root_path, split='train'):
    assert split == 'train'

    vids = nncore.load(vid_path)
    queries = nncore.load(query_path)
    spans = nncore.load(span_path)
    durations = nncore.load(duration_path)

    missing_video_path_list = ['iztVDmKM5FY.mp4', 'pCuE_A58ye0.mp4', 'uc0O6cqYbyk.mp4', 'fFSJiqNdbgU.mp4', 'PfyJQEIsMt0.mp4', '-FcsIyqJDzc.mp4', '8Lk8pXaDkh8.mp4', 'ihlN5nf1qew.mp4', 'xerx80SWgkA.mp4', 'ggt_6Xb0c48.mp4', 'UGvlQOWyB2Y.mp4', 'cB7O_JIxGuY.mp4', 'Gu0wmiIngAw.mp4', 'tfOatPuULl4.mp4', 'GF60Iuh643I.mp4', '2_A9TThqY-s.mp4', 'tloBMf_KmX4.mp4', 'hUenwQAtW8M.mp4', '_NWYeVyZz9I.mp4', 'B8ISzf2pryI.mp4', 'GYDaVvjI5kY.mp4', 'QGGyYVsEGGo.mp4', '3aZadizk_Io.mp4', 'kxzG4szI61U.mp4', 'qX9FSZJu448.mp4', 'VfDWQG47pAQ.mp4', 'Vcgn4EY5_S8.mp4', 'xhM-e5QkRNo.mp4', 'Bf6D-i8YpHg.mp4', 'OIDEGN4Js40.mp4', 'DCWHh_mZogE.mp4', 'e_SGyd4JPKU.mp4', 'OxrBik16Hzg.mp4', '6sI2w91iQXQ.mp4', '3U-umc-pE20.mp4', 'v9wRrYhlRgs.mp4', 'dJz_noKP-Bw.mp4', 'd5TiaQeuNO0.mp4', 'PvKiWRTSAzg.mp4', 'ekpylglrh2U.mp4', 'd6PMG7kXpF4.mp4', 'DH2DgD9Rdi0.mp4', 'UuAUKwAhIjY.mp4', 'GPbvr9LH84w.mp4', 'TCw-iEJoVfY.mp4', 'YmafohV2RX8.mp4', 'v0jX8zWZaok.mp4', 'IPPs6cIFZqM.mp4', 'ND63UPelkIw.mp4', 'Ezg4sr67OGA.mp4', 'NVItPJAu_Fk.mp4', 'Fuj29nJezzc.mp4', 'IApvU6SMq-8.mp4', 'TdUsyXQ8Wrs.mp4', 'JgWgJa1NtAY.mp4', 'xqZQ9KM_LjY.mp4', 'tXKw_rBhOTs.mp4', 'LJnpwL-2Drc.mp4', 'eR03PFbs5XY.mp4', 'Nq8hOsO6FrA.mp4', 'WxZoXz8FYsg.mp4', '6fan6ggvh4U.mp4', 'o2VFgHGKzx4.mp4', 'aB_s9lw9E-M.mp4', '6TEwKxBs78k.mp4', 'ahj8Vef9L24.mp4', 'c8LraDxreeI.mp4', 'lSOd9IHNBBY.mp4', 'roCX0AfBseQ.mp4', 'G0E31788Nfg.mp4', 'ikGVWEvUzNM.mp4', 'l3eMgzKC39Q.mp4', '5xniR1GN69U.mp4', 'emx92kBKads.mp4', 'XsE_JdzpAbI.mp4', 'B_PklVas9cA.mp4', 'YoMEedm1DXM.mp4', 'qi2m4V21bw4.mp4', 'Gq0jfzgvvrM.mp4', 'T_FdjXqSZlc.mp4', '99jwJbaMG1Q.mp4', 'WnW-fl0mNwo.mp4', 'Qw6RD5S3e8o.mp4', 'X9nPJamttwM.mp4', 'Dhq6eNEb9h4.mp4', '-9WnLz26Bwc.mp4', 'L_A_HjHZxfI.mp4', 'qMzt3yQFT-Q.mp4', 'rCZ3SN65kIs.mp4', 'PnUGWl7K4x0.mp4', 'TvMAUk3Etjw.mp4', 'w38j0ea8HO4.mp4', 'Qo95rTt9ikU.mp4']
    
    annos = []
    for vid in vids:
        for query, span in zip(queries[vid], spans[vid]):
            video_name = vid[6:]

            if video_name not in durations:
                continue
            

            if video_name + '.mp4' not in missing_video_path_list:
                
                anno = dict(
                    source='queryd',
                    data_type='grounding',
                    video_path=nncore.join(video_root_path, video_name + '.mp4'),
                    duration=durations[video_name],
                    query=parse_query(' '.join(query)),
                    span=span)

                annos.append(anno)

    return annos

def get_ceph_video_list(ceph_data_path):
    
    generator = client.list(ceph_data_path)
    
    file_list = []
    
    for i, file in enumerate(generator):
        
        file_list.append(file)
    
    return file


def load_hirest_grounding_annos(data_path, video_root_path, split='train'):
    if split == 'train':
        raw_annos = nncore.load(data_path, object_pairs_hook=OrderedDict)
    else:
        raw_annos = nncore.load(data_path, object_pairs_hook=OrderedDict)

    # if 's3' not in video_root_path:
        
    #     all_videos = nncore.ls(video_root_path, ext='.mp4')
    # else:
    #     all_videos = get_ceph_video_list(video_root_path)
    
    missing_video_list = [
    "En9LTxk7jK0.mp4",
    "q3lEVuEPvBg.mp4",
    "wFEiYUNTVnQ.mp4",
    "xNXDb2lpezY.mp4",
    "56wHwwJfACM.mp4",
    "wL3_FIK1hZQ.mp4",
    "NeJBE0N48kk.mp4",
    "LkFLE403Kpk.mp4",
    "38fCSFJ16Kw.mp4",
    "yZrLJag8TvU.mp4",
    "XKH3wHOujhA.mp4",
    "SeO9bvQ-Ut0.mp4",
    "WcKidP9nRNg.mp4",
    "NYtmioAfUII.mp4",
    "dMCNUhrs3FQ.mp4",
    "V2MCR_2hqmI.mp4",
    "mlGerzXZcto.mp4",
    "x-LVBdAdics.mp4",
    "FsxbSqlqiQo.mp4",
    "uThIUD6ibjg.mp4",
    "HhE2UizWJUE.mp4",
    "p6gyc5wsuE0.mp4",
    "jTZV59JKaf4.mp4",
    "QXb7xX7MQcs.mp4",
    "AXFQjpOvO90.mp4",
    "lb_97YUGYaY.mp4",
    "CAB-4KfX8x0.mp4",
    "PrjXoDOpJ2Y.mp4",
    "zClLzMBXTns.mp4",
    "soElVZ1fVLQ.mp4",
    "RQFUOD4QMEU.mp4",
    "S8cXnVKPW1Y.mp4",
    "8GiBcvkNYsU.mp4",
    "rCRyHBbC_1g.mp4",
    "HvXmXV96Vk0.mp4",
    "6B7PQXt3J8k.mp4",
    "I1HFOJYP5pI.mp4",
    "2R99JS3nSDU.mp4",
    "jEXPDrU-Png.mp4",
    "DqROqpKKeXs.mp4",
    "WGkGRZHJB4Y.mp4",
    "1eHsxyTuAoQ.mp4",
    "gSrnQV-cYcE.mp4",
    "ZjABjivojCM.mp4",
    "roigpbZ6Dpc.mp4",
    "yfzA_oAMdos.mp4",
    "nOcsURgsLXY.mp4",
    "mZyGc6QNpl8.mp4",
    "xM8es-iYYt4.mp4",
    "K4lfkf-DGno.mp4",
    "P9VDzun5eF4.mp4",
    "AZ09lS0HMRs.mp4",
    "C2vtmb7q_08.mp4",
    "SBiqOmp8k0k.mp4",
    "LL6GaNjoV_M.mp4",
    "6NM3tz4q99o.mp4",
    "hQPcSj4uM0g.mp4",
    "F7f2u15cY5c.mp4",
    "VUbdikKNnkM.mp4",
    "SdxiGy6zhOU.mp4",
    "BQAn-AqtyaI.mp4",
    "d-c3yq9Jg9A.mp4",
    "Msvu5eUIy1w.mp4",
    "nMtFPDSavGY.mp4",
    "wsFtw6aCVKM.mp4",
    "XeNDMqoQdZU.mp4",
    "25FDDAnJybI.mp4",
    "QE7y8z8fYe0.mp4",
    "DlxKvSyLtpU.mp4",
    "kDRfPpITptA.mp4",
    "xcbz-rPpqqE.mp4",
    "EWv_R6AwdQs.mp4",
    "NERJgyv6m6A.mp4",
    "cwe_3hRXuS8.mp4",
    "ukAAHsmvWRI.mp4",
    "q4zuieSkLj8.mp4",
    "lKUJkNbfRPo.mp4",
    "__3wl1Rg86c.mp4",
    "mstoP8Lg-fU.mp4",
    "miZNGBzgT5I.mp4",
    "TAqgqAmiE8E.mp4",
    "_iOnMYWGG5k.mp4",
    "5nUJVKSY5nY.mp4",
    "_ecRyDM-hkk.mp4",
    "T9-UOBx9oUQ.mp4",
    "jPI1oD9bu40.mp4",
    "IsI_4RZ6JMc.mp4",
    "dRMnsFGFXPA.mp4",
    "yYpoViAKbME.mp4",
    "VT7sKP4NKEo.mp4",
    "5zr-wFuvneE.mp4",
    "08ZhjprxTVk.mp4",
    "X8WRJJTBhj8.mp4",
    "uBKEqNnb34I.mp4"
    ]
    # print('\nall video s')
    # print(len(all_videos))
    # print(all_videos)
    
    # all_videos = set(v[:11] for v in all_videos)

    annos = []
    for query, videos in raw_annos.items():
        for video_name, raw_anno in videos.items():
            if not raw_anno['relevant'] or not raw_anno['clip']:
                continue

            assert len(raw_anno['bounds']) == 2

            vid = video_name.split('.')[0]

            # if vid not in all_videos:
            #     continue
            
            if video_name in missing_video_list:
                continue
            
            anno = dict(
                source='hirest_grounding',
                data_type='grounding',
                video_path=nncore.join(video_root_path, video_name),
                duration=raw_anno['v_duration'],
                query=parse_query(query),
                span=raw_anno['bounds'])

            if check_span(anno):
                annos.append(anno)

    return annos


def load_hirest_step_annos(data_path, video_root_path, split='train'):
    if split == 'train':
        raw_annos = nncore.load(data_path, object_pairs_hook=OrderedDict)
    else:
        raw_annos = nncore.load(data_path, object_pairs_hook=OrderedDict)

    # if 's3' not in video_root_path:
        
    #     all_videos = nncore.ls(video_root_path, ext='.mp4')
    # else:
    #     all_videos = get_ceph_video_list(video_root_path)
    
    # print('\nall video s')
    # print(len(all_videos))
    # print(all_videos)
    
    # all_videos = set(v[:11] for v in all_videos)
    
    missing_video_list = [
    "En9LTxk7jK0.mp4",
    "q3lEVuEPvBg.mp4",
    "wFEiYUNTVnQ.mp4",
    "xNXDb2lpezY.mp4",
    "56wHwwJfACM.mp4",
    "wL3_FIK1hZQ.mp4",
    "NeJBE0N48kk.mp4",
    "LkFLE403Kpk.mp4",
    "38fCSFJ16Kw.mp4",
    "yZrLJag8TvU.mp4",
    "XKH3wHOujhA.mp4",
    "SeO9bvQ-Ut0.mp4",
    "WcKidP9nRNg.mp4",
    "NYtmioAfUII.mp4",
    "dMCNUhrs3FQ.mp4",
    "V2MCR_2hqmI.mp4",
    "mlGerzXZcto.mp4",
    "x-LVBdAdics.mp4",
    "FsxbSqlqiQo.mp4",
    "uThIUD6ibjg.mp4",
    "HhE2UizWJUE.mp4",
    "p6gyc5wsuE0.mp4",
    "jTZV59JKaf4.mp4",
    "QXb7xX7MQcs.mp4",
    "AXFQjpOvO90.mp4",
    "lb_97YUGYaY.mp4",
    "CAB-4KfX8x0.mp4",
    "PrjXoDOpJ2Y.mp4",
    "zClLzMBXTns.mp4",
    "soElVZ1fVLQ.mp4",
    "RQFUOD4QMEU.mp4",
    "S8cXnVKPW1Y.mp4",
    "8GiBcvkNYsU.mp4",
    "rCRyHBbC_1g.mp4",
    "HvXmXV96Vk0.mp4",
    "6B7PQXt3J8k.mp4",
    "I1HFOJYP5pI.mp4",
    "2R99JS3nSDU.mp4",
    "jEXPDrU-Png.mp4",
    "DqROqpKKeXs.mp4",
    "WGkGRZHJB4Y.mp4",
    "1eHsxyTuAoQ.mp4",
    "gSrnQV-cYcE.mp4",
    "ZjABjivojCM.mp4",
    "roigpbZ6Dpc.mp4",
    "yfzA_oAMdos.mp4",
    "nOcsURgsLXY.mp4",
    "mZyGc6QNpl8.mp4",
    "xM8es-iYYt4.mp4",
    "K4lfkf-DGno.mp4",
    "P9VDzun5eF4.mp4",
    "AZ09lS0HMRs.mp4",
    "C2vtmb7q_08.mp4",
    "SBiqOmp8k0k.mp4",
    "LL6GaNjoV_M.mp4",
    "6NM3tz4q99o.mp4",
    "hQPcSj4uM0g.mp4",
    "F7f2u15cY5c.mp4",
    "VUbdikKNnkM.mp4",
    "SdxiGy6zhOU.mp4",
    "BQAn-AqtyaI.mp4",
    "d-c3yq9Jg9A.mp4",
    "Msvu5eUIy1w.mp4",
    "nMtFPDSavGY.mp4",
    "wsFtw6aCVKM.mp4",
    "XeNDMqoQdZU.mp4",
    "25FDDAnJybI.mp4",
    "QE7y8z8fYe0.mp4",
    "DlxKvSyLtpU.mp4",
    "kDRfPpITptA.mp4",
    "xcbz-rPpqqE.mp4",
    "EWv_R6AwdQs.mp4",
    "NERJgyv6m6A.mp4",
    "cwe_3hRXuS8.mp4",
    "ukAAHsmvWRI.mp4",
    "q4zuieSkLj8.mp4",
    "lKUJkNbfRPo.mp4",
    "__3wl1Rg86c.mp4",
    "mstoP8Lg-fU.mp4",
    "miZNGBzgT5I.mp4",
    "TAqgqAmiE8E.mp4",
    "_iOnMYWGG5k.mp4",
    "5nUJVKSY5nY.mp4",
    "_ecRyDM-hkk.mp4",
    "T9-UOBx9oUQ.mp4",
    "jPI1oD9bu40.mp4",
    "IsI_4RZ6JMc.mp4",
    "dRMnsFGFXPA.mp4",
    "yYpoViAKbME.mp4",
    "VT7sKP4NKEo.mp4",
    "5zr-wFuvneE.mp4",
    "08ZhjprxTVk.mp4",
    "X8WRJJTBhj8.mp4",
    "uBKEqNnb34I.mp4"
    ]
    annos = []
    for query, videos in raw_annos.items():
        for video_name, raw_anno in videos.items():
            if not raw_anno['relevant'] or not raw_anno['clip'] or len(raw_anno['steps']) == 0:
                continue

            vid = video_name.split('.')[0]

            # if vid not in all_videos:
            #     continue
            if video_name in missing_video_list:
                continue
            
            
            for i in range(len(raw_anno['steps']) - 1):
                span_a = raw_anno['steps'][i]['absolute_bounds']
                span_b = raw_anno['steps'][i + 1]['absolute_bounds']

                assert len(span_a) == 2 and len(span_b) == 2 and span_a[1] == span_b[0]

                query_a = parse_query(f"The moment before {raw_anno['steps'][i + 1]['heading']}")
                query_b = parse_query(f"The moment after {raw_anno['steps'][i]['heading']}")

                anno_a = dict(
                    source='hirest_step_bias',
                    data_type='grounding',
                    video_path=nncore.join(video_root_path, video_name),
                    duration=raw_anno['v_duration'],
                    query=query_a,
                    span=span_a)

                anno_b = dict(
                    source='hirest_step_bias',
                    data_type='grounding',
                    video_path=nncore.join(video_root_path, video_name),
                    duration=raw_anno['v_duration'],
                    query=query_b,
                    span=span_b)

                if check_span(anno_a):
                    annos.append(anno_a)
                
                if check_span(anno_b):
                    annos.append(anno_b)

    return annos

def check_span(anno):
    if anno['span'][1] > anno['span'][0] and anno['span'][0] >= 0:
        return True
    
    return False

def load_cosmp_cap_annos(data_path, video_root_path, split='train'):
    assert split == 'train'

    raw_annos = nncore.load(data_path)

    annos = []
    for raw_anno in raw_annos:
        anno = dict(
            source='cosmo_cap',
            data_type='grounding',
            video_path=nncore.join(video_root_path, raw_anno['vid'] + '.mp4'),
            duration=raw_anno['duration'],
            query=parse_query(raw_anno['query']),
            span=raw_anno['span'])
        
        # some span len is less than 0,
        if check_span(anno):
            
            annos.append(anno)

    return annos


def load_internvid_vtime_annos(data_path, video_root_path, split='train', video_id_to_mp4_name_dict={}):
    assert split == 'train'

    raw_annos = nncore.load(data_path)

    annos = []
    for raw_anno in raw_annos:
        vid = raw_anno['vid']

        # if vid not in all_videos:
        #     continue

        anno = dict(
            source='internvid_vtime',
            data_type='grounding',
            video_path=nncore.join(video_root_path, video_id_to_mp4_name_dict[vid]),
            duration=raw_anno['duration'],
            query=parse_query(raw_anno['query']),
            span=raw_anno['span'])

        annos.append(anno)

    return annos


class VideoExistenceDataset(Dataset):
    def __init__(self, annos):
        self.video_path_list = [x['video_path'] for x in annos]
        
        
        print('\nBuilding video path list')
        print(len(self.video_path_list))
        print(self.video_path_list[:10])
        
        self.video_path_list = list(set(self.video_path_list))
        
        print('\nunique: %d' % (
            len(self.video_path_list)
        ))
        
        self.print_flag =True
        for i in [0, 1, 10]:
            output = self.__getitem__(i)

            print('\ni=%d' % i)
            print(output)
            
        self.print_flag = False
        
        
    def __len__(self):
        return len(self.video_path_list)

    def __getitem__(self, idx):
        
        # construct video path

        video_path = self.video_path_list[idx]
        
        exists = True
        
        video_name = video_path.split('/')[-1]
        
        
        try:
            
            if self.print_flag:
                print('\nvideo_path: %s' % video_path)
                
            if 's3://' in video_path:
                video_bytes = client.get(video_path)
                vr = VideoReader(io.BytesIO(video_bytes))
            else:
                vr = VideoReader(video_path)
            
            if self.print_flag:
                # print('\nvideo_path: %s' % video_path)
                print('\nvr')
                print(vr)
            # _ = vr.get_batch([0])
            
            total_video, video_fps = len(vr), vr.get_avg_fps()
            
            video_duration = total_video / video_fps
            
            video_start, video_end = parse_times_from_filename(video_name, print_flag=self.print_flag)
            
            assert video_start < video_end and video_end <= video_duration, f'wrong video_start-end: {video_start} - {video_end}, total video_duration is only {video_duration}'
            
            frame = vr.get_batch([0])
            if frame is None or len(frame) == 0:

                raise RuntimeError("No frames available")

        except Exception:
            exists = False
        return {'vid': video_path.split('/')[-1], 'exists': exists}


def check_all_video_path_existence(annos, num_workers=128):

    dataset = VideoExistenceDataset(annos)
    loader = DataLoader(
        dataset,
        batch_size=num_workers,
        num_workers=num_workers,
        collate_fn=lambda batch: batch
    )

    missing = []
    
    
    for batch in tqdm(loader):
        for item in batch:
            if not item['exists']:
                missing.append(item['vid'])

    print(f"Checked {len(dataset)} videos. {len(missing)} missing. ")
    print(missing)
    

def get_meta_file(dataset_name, split='train'):
    
    
    print('\nreading meta_file: %s' % (
        dataset_name
    ))
    VIDEOMIND_DATA_ROOT_PATH = 'your_VideoMind/data/'
    ######################################
    # 1. video_root_path
    if dataset_name == 'qvhighlights':
        # '10015567@N08_3655084291_d8b58466fa.mov.mp4', '100233434@N08_9622921646_c39ac10ea3.mp4.mp4', 
        
        '''
        {"qid": 9769, "query": "some military patriots takes us through their safety procedures and measures.", "duration": 150, "vid": "j7rJstUseKg_360.0_510.0", "relevant_clip_ids": [36, 37, 38, 39, 40, 42, 43, 44, 45, 46, 48, 49, 50, 51, 52, 54, 55, 56, 57, 58, 60, 61, 62, 63, 64, 68, 69, 70, 72], "saliency_scores": [[4, 3, 2], [4, 1, 3], [4, 3, 4], [4, 1, 2], [4, 2, 2], [4, 2, 2], [4, 2, 2], [4, 2, 2], [4, 1, 2], [4, 1, 3], [4, 3, 4], [4, 3, 3], [4, 3, 3], [4, 3, 4], [4, 3, 2], [4, 1, 2], [4, 3, 2], [4, 1, 2], [4, 1, 2], [4, 1, 2], [4, 1, 2], [3, 3, 3], [4, 3, 4], [4, 1, 3], [4, 1, 2], [4, 1, 2], [4, 1, 2], [4, 1, 2], [4, 1, 2]], "relevant_windows": [[72, 82], [84, 94], [96, 106], [108, 118], [120, 130], [136, 142], [144, 146]]}
        '''
        video_root_path = 'phdd2:s3://qvhighlight/videos/'
        
        # --a6qL3eL0c_210.0_360.0.mp4
        
        this_json_path = VIDEOMIND_DATA_ROOT_PATH + 'qvhighlight/' + 'highlight_' + split + '_release.jsonl'
        
        annos = get_qvhighlight_meta_data(
            data_path=this_json_path,
            video_root_path=video_root_path,
        )
        
    elif dataset_name == 'didemo':
        '''
        {"num_segments": 5, "description": "the girl throws her towel down.", "dl_link": "https://www.flickr.com/video_download.gne?id=2466357830", "times": [[2, 2], [2, 2], [0, 0], [2, 2]], "video": "21006049@N06_2466357830_9007c17cbd.3gp", "annotation_id": 59717},
        '''
        assert split == 'train', 'test set is useless'
        
        video_root_path = 'sssd:s3://yjsBucket/DiDeMo/'
        
        this_json_path = VIDEOMIND_DATA_ROOT_PATH + 'didemo/' + split + '_data.json'
        
        duration_path = VIDEOMIND_DATA_ROOT_PATH + 'didemo/' + 'durations.json'
        annos =  get_didemo_annos(
            data_path=this_json_path,
            duration_path=duration_path,
            video_root_path=video_root_path,
            split=split
        )

    elif dataset_name == 'tacos':
        '''
        {"qid": "s30-d52_7", "query": "She put kiwi on plate", "duration": 249.8639455782313, "vid": "s30-d52", "relevant_windows": [[111.02040816326532, 114.01360544217688]]}
        '''
        video_root_path = 'phdd2:s3://mpii/videos/'
        
        this_json_path = VIDEOMIND_DATA_ROOT_PATH + 'tacos/' + split + '.jsonl'
        
        # duration_path = VIDEOMIND_DATA_ROOT_PATH + 'tacos/' + 'durations.json'
        annos =  load_tacos_annos(
            data_path=this_json_path,
            # duration_path=duration_path,
            video_root_path=video_root_path,
            split=split
        )
        
        
        
    elif dataset_name == 'queryd':
        video_root_path = 'phdd2:s3://QuerYD/videos/'
        
        vid_path = VIDEOMIND_DATA_ROOT_PATH + 'queryd/' + split + '_list.txt'
        
        query_path =  VIDEOMIND_DATA_ROOT_PATH + 'queryd/' + 'raw_captions_combined_filtered-v2.pkl'
        
        span_path = VIDEOMIND_DATA_ROOT_PATH + 'queryd/' + 'times_captions_combined_filtered-v2.pkl'
        
        duration_path = VIDEOMIND_DATA_ROOT_PATH + 'queryd/' + 'durations.json'
        
        annos = load_queryd_annos(vid_path, query_path, span_path, duration_path, video_root_path, split)
        
        
    elif dataset_name == 'hirest_grounding':
        video_root_path = 'phdd2:s3://HiREST/videos/'
        
        
        
        this_json_path = VIDEOMIND_DATA_ROOT_PATH + 'hirest/' + 'all_data_' + split + '.json'
        
        annos = load_hirest_grounding_annos(
            data_path=this_json_path,
            video_root_path=video_root_path,
            split=split,
        )
        pass
    
    elif dataset_name == 'hirest_step':
        video_root_path = 'phdd2:s3://HiREST/videos/'
        
        
        
        this_json_path = VIDEOMIND_DATA_ROOT_PATH + 'hirest/' + 'all_data_' + split + '.json'
        
        annos = load_hirest_step_annos(
            data_path=this_json_path,
            video_root_path=video_root_path,
            split=split,
        )
        pass
    elif dataset_name == 'cosmo_cap':
        video_root_path = 'phdd2:s3://videomind_cosmos/videos/'
        
        assert split == 'train'
        
        this_json_path = VIDEOMIND_DATA_ROOT_PATH + 'cosmo_cap/anno_cosmo_cap.jsonl'
        
        annos = load_cosmp_cap_annos(
            data_path=this_json_path,
            video_root_path=video_root_path,
            split=split
        )
        
    
    elif dataset_name == 'internvid_vtime':

        
        video_root_path = 'your_internvid_vtime_videos/'

        this_json_path = VIDEOMIND_DATA_ROOT_PATH + 'internvid_V_time/anno_internvid_vtime_query_gpt4o_mini.jsonl'
        
        video_id_to_mp4_name_json_path = 'your_VideoMind/data/internvid_V_time/video_id_to_mp4_name.json'
        
        video_id_to_mp4_name_dict = json.load(open(video_id_to_mp4_name_json_path))
        annos = load_internvid_vtime_annos(
            data_path=this_json_path,
            video_root_path=video_root_path,
            split=split,
            video_id_to_mp4_name_dict=video_id_to_mp4_name_dict
        )
    else:
        raise NotImplementedError(f'dataset_name={dataset_name}')

    
    return annos


def test_anno(anno, print_flag=False):
    
    video_path = anno['video_path']
    
    print('\nvideo path: %s' % (
        video_path,
    ))
    exists = True
    try:
        
        if print_flag:
            print('\nvideo_path: %s' % video_path)
            
        if 's3://' in video_path:
            video_bytes = client.get(video_path)
            vr = VideoReader(io.BytesIO(video_bytes))
        else:
            vr = VideoReader(video_path)
        
        if print_flag:
            # print('\nvideo_path: %s' % video_path)
            print('\nvr')
            print(vr)
        # _ = vr.get_batch([0])
        total_frames, video_fps = len(vr), vr.get_avg_fps()
        if print_flag:
            print('\nvideo duration: %d/%.3f = %.4f' % (
                total_frames,
                video_fps,
                
            ))
    except Exception:
        exists = False
    
    return exists

def get_all_iou_list(anno, dataset_name):
    
    '''
    给所有的数据打上初始的iou标签
    
     {
    "qid": "0",
    "vid": "s17-d69-cam-002.avi",
    "query": "He took out a pan",
    "duration": 423.06122448979596,
    "gt_timestamp": [
      7.6190476190476195,
      12.17687074829932
    ],
    "iou_0": 0.0,
    "all_iou_list": [
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0
    ],
    
    '''
    
    root_path = 'DEA_results/'
    
    this_meta_file = root_path + dataset_name + '_video_fps_2__All.json'
    
    this_json_data = json.load(open(this_meta_file))
    
    this_json_data_dict = 1
    print('\nanno')
    print(len(anno))
    print(anno[0])
    print('\nthis_meta_file')
    print(this_meta_file)
    
    print('\nthis_json_data')
    print(len(this_json_data))
    print(this_json_data[0])
    
    if len(anno) == len(this_json_data):
        pass
    
        assert list(range(len(anno))) == [int(x['qid']) for x in this_json_data]
        for i, data in enumerate(anno):
            data['init_iou_list'] = this_json_data[i]['all_iou_list']
            
            # all predictions
            data['all_predictions'] = this_json_data[i]['all_predictions']
            
    else:
        j = 0
        for i, ann in enumerate(anno):
            '''
            dict(
                    source='queryd',
                    data_type='grounding',
                    video_path=nncore.join(video_root_path, video_name + '.mp4'),
                    duration=durations[video_name],
                    query=parse_query(' '.join(query)),
                    span=span)
            '''
            if ann['span'][1] > ann['span'][0]:
                ann['init_iou_list'] = this_json_data[j]['all_iou_list']
                
                ann['all_predictions'] = this_json_data[j]['all_predictions']
                # 保存的json_data的qid是和all的qid对齐的
                assert int(this_json_data[j]['qid']) == i
                j += 1
            else:
                # ann['init']
                # init_iou_list will not used
                pass
            
        assert j == len(this_json_data)
        
    return anno


def dataset_sampler(dataset_list_string, sample_method='random', sample_ratio=0.1, print_flag=False):
    """
    Sample annotations from datasets using specified method.
    dataset_name_list: list of dataset names
    sample_method: 'random' currently supported

    Returns:
        List of sampled annotations concatenated across datasets.
    """
    
    dataset_name_list = dataset_list_string.split(',')
    
    existing_dataset_name_list = [
        'qvhighlights',
        'didemo',
        'tacos',
        'queryd',
        'hirest_grounding',
        'hirest_step',
        'cosmo_cap',
        'internvid_vtime',
    ]
    assert len(set(dataset_name_list) - set(existing_dataset_name_list)) == 0, f'some training set not exist!!! {dataset_list_string}'
    

    available_method_list =  [
        'random',
        'multi_eq_0'
    ]
    
    # gt_alignment_and_multiple_gt
    '''

    '''
    
    gt_alignment_and_multiple_gt_method_list = [
        'random',
        'multi_eq_0',

    ]
    
    sampled_annos = []
    if sample_method in gt_alignment_and_multiple_gt_method_list:
        '''

        '''
        assert sample_ratio == 0.1
        
        print('\nUsing gt_alignment__multi_gt data')
        print(sample_method)
        
        for dataset_name in dataset_name_list:
                # load saved indices
                random_indices_save_path = '../sampled_index/' + 'sample_ratio_0.1_' + dataset_name + '_' + sample_method + '.json'
                
                print('\nreading json')
                filepath = os.path.join(random_indices_save_path)
                if not os.path.exists(filepath):
                    raise FileNotFoundError(f"Indices file not found for dataset {dataset_name}: {filepath}")
                with open(filepath, 'r') as f:
                    '''
                      "82",
                    '''
                    indices = json.load(f)
                    # int
                    indices = [int(x) for x in indices]
                # retrieve full annotations
                annos = get_meta_file(dataset_name)
                
                # get init_all_iou_list
                annos = get_all_iou_list(annos, dataset_name)
                
                # pick those annotations
                sampled_annos.extend([annos[i] for i in indices])
    else:
        raise ValueError(f"Unsupported sample method: {sample_method}")


    #########################
    # 2. convert to timezero format
    
    print('\nsampled annos')
    print(len(sampled_annos))
    
    examples = []
    all_v_len_list = []
    
    all_gt_len_list = []
    
    all_span_ratio_list = []
    
    for anno in sampled_annos:
        '''
         dict(
            source='cosmo_cap',
            data_type='grounding',
            video_path=nncore.join(video_root_path, raw_anno['vid'] + '.mp4'),
            duration=raw_anno['duration'],
            query=parse_query(raw_anno['query']),
            span=raw_anno['span'])
        
        '''
        example = {
            'source': anno['source'],
            'problem': anno['query'],
            'solution': anno['span'],
            'video_path': anno['video_path'],  # not used
            'preprocessed_path': anno['video_path'],
            'durations': anno['duration'],
        }
        
        if example['solution'][1] > example['solution'][0]:
            
            # added init_iou_list
            example['init_iou_list'] = anno['init_iou_list']
            example['all_predictions'] = anno['all_predictions']
            
            examples.append(example)
        
    print('\nexamples,(remove span start <= end)')
    print(len(examples))
    
    
    states, keys, examples = label_examples(examples, print_flag=print_flag)
    
    # each each_iou_label's video_duration/... 
    # with open('./sampled_training_set_all/' + sample_method + '.ALL.json', 'w') as f:
    #     json.dump(examples, f)
        
    return examples


def check_non_gt_ratio_and_time(start, end, duration):
    
    start = min(duration, max(0, start))
    end = min(duration, max(0, end))
    
    gt_ratio = (end - start) / duration
    
    gt_ratio = round(gt_ratio, 1)
    remaining_time = duration - end + start
    
    return gt_ratio, remaining_time


def check_anno_gt_ratio_and_time(annos):
    # annos_bad_0p5 = [x for x in annos if x['span'][1] > x['span'][0] and x['span'][1] - x['span'][0] <= 0.5]
    
    all_gt_ratio_list = []
    all_remaining_time_list = []
    
    all_success_list = []
    for anno in annos:
        gt_ratio, remaining_time = check_non_gt_ratio_and_time(
            anno['span'][0],
            anno['span'][1],
            duration=anno['duration']
        )
        
        all_gt_ratio_list.append(gt_ratio)
        
        all_remaining_time_list.append(remaining_time)

        if gt_ratio <=0.7 and remaining_time >=5:
            all_success_list.append(1)
            
    x_counter = Counter(all_gt_ratio_list)
    x_counter_ratio = {k: round(v/len(all_gt_ratio_list), 3) for k, v in x_counter.items()}
    print('\nall gt ratio')
    print(x_counter)
    print('\nx_counter_ratio')
    print(x_counter_ratio)
    
    temp = [x for x in all_gt_ratio_list if x <=0.7]
    print('\ngt_ratio<=0.7比例: %d/%d=%.3f' % (
        len(temp),
        len(all_gt_ratio_list),
        len(temp) / len(all_gt_ratio_list)
    ))
    
    
    temp = len([x for x in all_remaining_time_list if x >=5])
    print('\nall remaining_time >=5: %d/%d=%.3f' % (
        temp,
        len(all_remaining_time_list),
        temp / len(all_remaining_time_list)
    ))
    print('\nall success ratio: %d/%d=%.3f' % (
        len(all_success_list),
        len(all_gt_ratio_list),
        len(all_success_list) / len(all_gt_ratio_list)
    ))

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

def each_dataset_test():
    

    sample_ratio = 0.1
    
    dataset_name_list = [
        # 'qvhighlights',
        # 'didemo',
        # 'tacos',
        # 'queryd',
        # 'hirest_grounding',
        # 'hirest_step',
        # 'cosmo_cap',
        'internvid_vtime',
    ]
    
    all_data_record_num_dict = {}
    
    
    for i, dataset_name in enumerate(dataset_name_list):
        
        annos = get_meta_file(dataset_name)
        
        '''
        source='hirest_grounding',
                data_type='grounding',
                video_path=nncore.join(video_root_path, video_name),
                duration=raw_anno['v_duration'],
                query=parse_query(query),
                span=raw_anno['bounds'])
        '''
        # remove bad data?
        annos = [x for x in annos if x['span'][1] > x['span'][0]]
        
        # video_path包含root的s3://
        vid_with_colon_list = [x['video_path'].split('/')[-1] for x in annos if ':' in x['video_path'].split('/')[-1]]
        
        print('\ndataset_name: %s' % (
            dataset_name,
        ))
        
        # parse start/end
        vid_start_end_list = [parse_times_from_filename(x, print_flag=(i in [0,1,10,100])) for i, x in enumerate(vid_with_colon_list)]
        print('\nvid_start_end')
        print(len(vid_start_end_list))
        print(vid_start_end_list[:5])
        
        vid_duration_list = [x[1] - x[0] for x in vid_start_end_list]
        
        print('\nvid_duration: min: %.1f, max: %.1f, mean: %.1f' % (
            min(vid_duration_list),
            max(vid_duration_list),
            np.mean(vid_duration_list),
        ))
        print('\nvid with colon(:) list')
        print(len(vid_with_colon_list))
        print(vid_with_colon_list[:5])
        
        '''
        save random indices
        '''
        

        
        # single测试
        print('\ni=%d---' % i)
        print('\ndataset_name: %s' % (
            dataset_name
        ))
        print(len(annos))
        print(annos[0])
        
        
        test_anno(annos[0], print_flag=True)
        
        v_len_list =  [ann['duration'] for ann in annos]
        span_len_list = [anno['span'][1] - anno['span'][0] for anno in annos]
        
        print_mean_and_counter(
            v_len_list,
            'video_duraiton'
        )
        
        print_mean_and_counter(
            span_len_list,
            'gt_span_len'
        )
        
        print_mean_and_counter(
            [x for x in span_len_list if x <=0],
            'span_len_is_0'
        )
        
        annos_bad = [x for x in annos if x['span'][1] <= x['span'][0]]
        
        print('\nannos bad')
        print(len(annos_bad))
        print(annos_bad)
        
        annos_bad_0p5 = [x for x in annos if x['span'][1] > x['span'][0] and x['span'][1] - x['span'][0] <= 0.5]
        
        
        # check all video_path exitence
        # check_all_video_path_existence(annos)
        print('\nannos_bad_0p5')
        print(len(annos_bad_0p5))
        print(annos_bad_0p5)
        
        print('\ndataset_name: %s' % dataset_name)
        check_anno_gt_ratio_and_time(annos)
        all_data_record_num_dict[dataset_name] = len(annos)
    
    print('\nall data set number')
    print(all_data_record_num_dict)

def print_mean_and_counter(data_list, prefix=''):
    
    if len(data_list) == 0:
        print('\n%s, num: %d, ' % (
            prefix,
            len(data_list),
            
        ))
    else:
        print('\n%s, num: %d, mean: %.1f, min: %.1f, max: %.1f' % (
            prefix,
            len(data_list),
            np.mean(data_list),
            min(data_list),
            max(data_list),
            
        ))
if __name__ == '__main__':
    '''
    
    QVHighlight
    
    '''
    # each_dataset_test()
    dataset_list_string = 'qvhighlights,didemo,tacos,queryd,hirest_grounding,hirest_step,cosmo_cap,internvid_vtime'
    # dataset_sampler(dataset_list_string, sample_method='random', sample_ratio=0.1, print_flag=True)
    
    '''
    [
        'gt_eq_1',
        'multi_eq_0',
        'gt1_multi0',
        'gt_ge_0.5_multi_le_0.3',
        'gt_ge_0.5',
        'multi_le_0.3',
    ]
    '''
    dataset_sampler(dataset_list_string, sample_method='multi_le_0.3', sample_ratio=0.1, print_flag=True)
    