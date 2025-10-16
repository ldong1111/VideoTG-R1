import random


def get_sub_video_and_gt_interval(start, end, duration, min_interval_len, sub_interval_ratio, print_flag=False):
    """

    """

    start = max(0, min(start, duration))
    end = max(0, min(end, duration))
    # if end < start:
    #     start, end = end, start

    span_len = end - start

    sub_interval_time = max(min_interval_len, sub_interval_ratio * duration, span_len * 3)

    sub_interval_time = min(sub_interval_time, duration)

    if print_flag:
        print('\nget sub_video_interval----')
        print(
            {
                'duration': duration,
                'start': start,
                'end': end,
                'min_interval_len': min_interval_len,
                'sub_interval_len_ratio': sub_interval_ratio
            }
        )

    low = max(0, end - sub_interval_time)
    high = min(start, duration - sub_interval_time)
    
    
    if print_flag:
        print('\nrandom sub_video_start: %.1f-%.1f' % (
            low, 
            high
        ))
    if high < low:

        new_start = 0
    else:
        new_start = random.uniform(low, high)
    new_end = new_start + sub_interval_time

    new_gt_start = start - new_start
    new_gt_end = end - new_start

    if print_flag:
        print('\nnew start-end')
        print(
            {
                'new_video_start': [new_start, new_end],
                'new_gt_start': [new_gt_start, new_gt_end],
            }
        )
    return new_start, new_end, new_gt_start, new_gt_end



def get_new_video_start_end_and_new_gt_start_end(start, end, duration, min_interval_len, sub_interval_ratio, video_start, video_end, print_flag=False):

    if video_start is not None:
        # using internvid_vtime new duration
        
        if print_flag:
            print('\nold video_duration: %.1f' % (
                duration,
            ))
        duration = video_end - video_start
        
        if print_flag:
            print('\nvideo_start is not None')
            print(
                {
                    'video_start': video_start,
                    'video_end': video_end,
                    'new_video_duration (internvid_vtime partial)': duration
                }
            )
    
    new_start, new_end, new_gt_start, new_gt_end = get_sub_video_and_gt_interval(start, end, duration, min_interval_len, sub_interval_ratio, print_flag)
    
    if video_start is None:
        return new_start, new_end, new_gt_start, new_gt_end
    else:
        '''

        '''
        new_start = video_start + new_start
        new_end = video_start + new_end
        
        return new_start, new_end, new_gt_start, new_gt_end

