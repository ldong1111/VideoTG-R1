
import math


def non_gt_video_frame_indices_sampler(total_frames, video_fps, video_sample_fps,
                   duration, start, end,
                   min_frames, max_frames):
    """
    Sample frame indices outside a ground-truth interval [start, end].
    Returns indices in [0, start] and [end, duration] according to video_sample_fps.

    Args:
        total_frames (int): total number of frames in video
        video_fps (float): original video fps
        video_sample_fps (float): target sampling fps
        duration (float): video duration in seconds
        start (float): start time in seconds
        end (float): end time in seconds
        min_frames (int): minimum number of frames to sample per segment
        max_frames (int): maximum number of frames to sample per segment

    Returns:
        List[int]: sorted unique frame indices sampled outside [start, end]
    """
    sampled_indices = []
    segments = []
    # decide which segments to sample
    # if start >= 0.5s, sample from [0, start]
    if start >= 0.5:
        segments.append((0.0, start))
    # if end <= duration - 0.5s, sample from [end, duration]
    if end <= duration - 0.5:
        segments.append((end, duration))

    if len(segments) == 2:

        max_frames = max_frames // 2
        

    total_frames_new = 0
    n_frames = 0
    
    for seg_start, seg_end in segments:
        # convert times to frame positions
        frame_s = 0
        frame_e = total_frames - 1
        # compute exact frame positions
        f0 = round(seg_start * video_fps)
        f1 = round(seg_end * video_fps)
        # clamp within available frames
        f0 = max(frame_s, min(frame_e, f0))
        f1 = max(frame_s, min(frame_e, f1))

        total_frames_new += f1 - f0 + 1
        
        # compute desired number of samples
        seg_duration = seg_end - seg_start
        n = int(round(seg_duration * video_sample_fps))
        # enforce limits
        n = max(min_frames, min(max_frames, n))
        # make even
        if n % 2 != 0:
            n += 1
        # skip if no frames
        if n <= 0:
            continue
        
        n_frames += n
        
        
        # uniform sampling in [f0, f1)
        step = (f1 - f0) / float(n)
        for i in range(n):
            idx = int(round(f0 + step * i))
            sampled_indices.append(idx)

    # unique and sorted
    sampled_indices = sorted(set(sampled_indices))
    return sampled_indices, total_frames_new, n_frames


def get_enlarged_gt_interval(gt_interval, duration, context_ratio, max_context_time):
    '''
    
    '''
    if gt_interval != []:
        start, end = gt_interval
        raw_dur = gt_interval[1] - gt_interval[0]
        context = min(context_ratio * raw_dur, max_context_time)

        gt_interval = [
            max(0, gt_interval[0] - context),
            min(duration, gt_interval[1] + context)
        ]
    return gt_interval


def get_non_gt_interval_requirement_label(start, end, duration, max_gt_ratio=0.7, min_non_gt_time=5):

    gt_duration = end - start
    remaining_before = start
    remaining_after = duration - end

    if (
        (gt_duration / duration <= max_gt_ratio)
        and
        ((remaining_after >= 0.5 or remaining_before >= 0.5)
         and (remaining_after + remaining_before >= min_non_gt_time))
    ):
        non_gt_eval_requirement_label = True
    else:
        non_gt_eval_requirement_label = False

    return non_gt_eval_requirement_label


def get_gt_interval_context(
    start: float,
    end: float,
    duration: float,
    gt_context_ratio: float = 0.2,
    min_gt_context_time: float = 5,
    min_left_right_interval_time=1
) -> dict:
    """

    Returns:
        dict: {'left': [left_start, left_end], 'right': [right_start, right_end]}
    """

    start = max(0.0, min(start, duration))
    end   = max(0.0, min(end,   duration))

    # 2. 
    raw_len = end - start
    context = max(min_gt_context_time, raw_len * gt_context_ratio)

    # 3. 
    left_end   = start
    left_start = max(0.0, start - context)
    
    output_dict = {}
    # 
    if left_end - left_start >= min_left_right_interval_time:
        output_dict['left'] = [left_start, left_end]

    # 4. 
    right_start = end
    right_end   = min(duration, end + context)
    # 
    if right_end - right_start >= min_left_right_interval_time:
        output_dict['right'] = [right_start, right_end]
    
    return output_dict

def get_gt_and_get_non_gt_interval_list(start, end, duration,  enlarge_flag=False,  enlarge_context_ratio=0.1, enlarge_max_context_time=5, gt_context_ratio=0.2, min_gt_context_time=5, min_left_right_interval_time=1, max_gt_ratio=0.7, min_non_gt_time=5, print_flag=False):

    
    if print_flag:
        print('\nget gt/non_gt eval')
        print('\nraw input')
        print(
            {
                'start': start,
                'end': end,
                'duration': duration,
                'enlarge_flag': enlarge_flag,
                
            }
        )
    # 1. 
    start = max(0, min(start, duration))
    end = max(0, min(end, duration))

    # 2. 
    start = math.floor(start)
    end = min(math.ceil(end), duration)

    # 3. 
    if end - start < 1:
        end = min(start + 1, duration)


    # 4. 
    if end - start <= 0.5:
        gt_interval = []
        
        context_interval_dict = {}
    else:
        gt_interval = [start, end]

        # context dict
        
        context_interval_dict = get_gt_interval_context(
            start=start,
            end=end,
            duration=duration,
            gt_context_ratio=gt_context_ratio,
            min_gt_context_time=min_gt_context_time,
            min_left_right_interval_time=min_left_right_interval_time
        )
        # enlarge
        
        if enlarge_flag:
            gt_interval = get_enlarged_gt_interval(
                gt_interval=gt_interval,
                duration=duration,
                context_ratio=enlarge_context_ratio,
                max_context_time=enlarge_max_context_time
            )
            
    
    # 5. 
    if gt_interval != []:
        '''
        using gt_interval,? enlarged?
        '''
        non_gt_eval_requirement_label = get_non_gt_interval_requirement_label(
            start=gt_interval[0],
            end=gt_interval[1],
            duration=duration,
            max_gt_ratio=max_gt_ratio,
            min_non_gt_time=min_non_gt_time
        )
    else:
        # only 1 case?
        non_gt_eval_requirement_label = 0
        
    if print_flag:
        print('\ngt_interval(maybe enlarged)')
        print(
            {
                'gt_interval': gt_interval,
                'non_gt_eval_requirement_label': non_gt_eval_requirement_label,
                'context_interval_dict': context_interval_dict,
            }
        )
    return gt_interval, context_interval_dict, non_gt_eval_requirement_label

