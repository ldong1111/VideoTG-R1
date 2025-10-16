from collections import Counter

import re



def get_gt_alignment_eval_prompt(sentence_query, total_duration, start, end):
    '''
    query_ratio
    "Give the query: '" + sentence_query + "', when does the described content occur in the video? Provide the result in json format with {start:xx, end:xx}, use second format for time depiction."
    
    Given the video and a query, evaluate whether the described content occur in the video? Give a score
    1. If the described content fully occur in the video, give a score of 1.
    2. If the described content included multiple events and only partial events are observed in the video, give a score from 0 to 1 to evaluate the ratio of sub-events are occurred in the video.
    3. If the described content do not occur in the video at all, or the describe content is inconsistent with the video, give a score of 0

    Provide the result with a number from 0 to 1.
    '''
    
    # round
    total_duration = round(total_duration, 1)
    start = round(start, 1)
    end = round(end, 1)

    output = f"""Given the video clip extracted from a long video and a query, determine how well the video clip matches the query with a score. 

Focusing solely on whether the described objects, motions, and relative order of sub-events (if any) appear in this video clip. Do NOT consider where or how many times these query sub-events occur in the original long video.
 
The original long video's duration: {total_duration} seconds. This video clip spans from {start} seconds to {end} seconds of the original.
  
Scoring Criteria:
1. Exact Match (score = 1.0):
   - The video clip fully depicts all the content described in the query, depicts all objects, motions and sub-event order correctly.

2. Partial Match (0 < score < 1.0):
   - The clip contains only some of the sub-events or details mentioned in the query.
   - Assign a fractional score proportional to the fraction of sub-events present.
     • For example, if the query describes four distinct sub-events and the clip shows three of them, score = 3/4 = 0.75.

3. No Match or Inconsistency (score = 0.0):
   - The clip does not contain any of the described content.
   - Or the visual content contradicts the query.

Query: \"{sentence_query}\"

Provide a single score between 0 and 1 representing the degree of alignment."""

    return output


def get_multiple_gt_alignment_eval_prompt(sentence_query, duration, start, end):
    '''
    
    '''
    # round
    duration = round(duration, 1)
    start = round(start, 1)
    end = round(end, 1)
    
    
    new_duration = duration - end + start 
    new_duration = round(new_duration, 1)
    
    prompt = f"""Given a video clip and a query, compute the total amount of time (in seconds) during which the described event occurs in this video clip.

The video clip is constructed by removing an interval from the original video:
• Original video duration: {duration} seconds  
• Removed segment: [{start}, {end}] seconds  
• Evaluated clip: segments [0, {start}) and ({end}, {duration}] concatenated together
• Current video duration: {new_duration} seconds 

Task:
- Examine the concatenated video clip and identify all temporal intervals where the query event occurs.
- Sum up the durations (in seconds) of these detected intervals to get a total “occurrence time.”

Formatting requirements:
- If the query event does not occur at all in the video clip, return `0.0`.
- If the event occurs multiple times (possibly with gaps), sum up each occurrence’s duration and return the total as a floating-point number (e.g., `3.5` means the event lasted 3.5 seconds in total).
- Round or format the result to one decimal place (if you detect partial seconds); otherwise, you may return an integer.

Query: "{sentence_query}"

Provide the result as a single number indicating the total seconds of query-event occurrence."""


    return prompt

def get_gt_align_or_multi_gt_prompt(sentence_query, total_duration, start, end):
    '''
    生成2个eval的prompt
    '''
    gt_alignment_prompt =  get_gt_alignment_eval_prompt(sentence_query, total_duration, start, end)
    multiple_gt_prompt =  get_multiple_gt_alignment_eval_prompt(sentence_query, total_duration, start, end)
    
    
    return gt_alignment_prompt, multiple_gt_prompt



def extract_first_number(text, default_value=0, print_flag=False):
    """

    """
    if not text:
        if print_flag:
            print("extract_first_number: 输入为空，返回 0.0")
        return default_value



    joined = text
    

    pattern = r"-?\d+(?:\.\d+)?"
    m = re.search(pattern, joined)
    if m:
        num_str = m.group()
        try:
            val = float(num_str)
            if print_flag:
                print(f"extract_first_number: '{num_str}' -> {val}")
            return val
        except Exception as e:
            if print_flag:
                print(f"extract_first_number: fail '{num_str}' {e}")
            return default_value
    else:
        if print_flag:
            print("extract_first_number fail: 0.0")
        return default_value
    
def parse_gt_alignment_label(ans_gt_alignment, print_flag=False):
    
    if ans_gt_alignment == '':

        
        if print_flag:
            print('\nans gt alignment is null, output gt_alignment=0')
        return 0
    
    try:
        output = float(ans_gt_alignment)
    except Exception as e:
        print('\nparse gt_alignment falied: %s' % (
            ans_gt_alignment
        ))
        print([ans_gt_alignment])

        output = extract_first_number(
            ans_gt_alignment, default_value=0, print_flag=True
        )
    
    if print_flag:
        print('\nans_gt_alignment')
        print(ans_gt_alignment)
        
        print('\nparsed result: %.4f' % (
            output
        ))
    return output


def parse_multi_gt_label(ans_multiple_gt, gt_span, print_flag=False):
    
    if ans_multiple_gt == '':
        
        if print_flag:
            print('\nmulti_gt_label is null, no multiple_gt')
            print(ans_multiple_gt)

        return 0
    
    
    gt_span_duration = gt_span[1] - gt_span[0]
    try:
        output = float(ans_multiple_gt) / max(0.1, gt_span_duration)
        
    except Exception as e:
        print('\nparse multi_gt_pred falied: %s' % (
            ans_multiple_gt
        ))
        print([ans_multiple_gt])

        output = extract_first_number(
            ans_multiple_gt, default_value=1, print_flag=True
        ) / max(0.1, gt_span_duration)
    
    if print_flag:
        print('\nans_multiple_gt')
        print(ans_multiple_gt)
        
        print('\noutput (relative time)')
        print(
            {
                'gt_span_duration': gt_span_duration,
                
            }
        )
    return output

def get_gt_alignment_acc(gt_alignment_pred, gt_label):
    '''

    '''
    gt_label = float(gt_label) / 10 
    
    '''

    '''
    if (gt_label == 0 and gt_alignment_pred < 0.5) or (gt_label == 1 and gt_alignment_pred > 0.5) or (gt_label == 0.5 and gt_alignment_pred > 0.25 and gt_alignment_pred < 0.75): 
        return True
    else:
        return False
    
def get_multiple_gt_acc(multiple_gt_pred, gt_label):
    '''
    gt是0,1,2
    
    '''
    
    gt_label = float(gt_label) 
    
    '''
    同0 (no multiple gt),
    同非0， (has multiple gt)
    
    '''
    if (gt_label == 0 and multiple_gt_pred <= 0.3) or (gt_label > 0 and multiple_gt_pred >= 0.7): 
        return True
    else:
        return False
    
    
def postprocess_gt_alignment_and_multiple_gt_label(this_data, ans_gt_alignment, ans_multiple_gt,  gt_alignment_label_flag, print_flag=False):
    '''
    如果有gt label,也计算acc,
    没有gt label
        只Parse
    '''

    pass

    # 1. parse
    gt_alignment_pred = parse_gt_alignment_label(ans_gt_alignment, print_flag=print_flag)
    
    multiple_gt_pred = parse_multi_gt_label(ans_multiple_gt, this_data['span'], print_flag=print_flag)
    
    # record raw
    this_data['gt_alignment_pred_raw'] = ans_gt_alignment
    
    this_data['multiple_gt_pred_raw'] = ans_multiple_gt
    
    
    # record pred
    # gt_alignment_pred, multiple_gt_pred
    this_data['gt_alignment_pred'] = gt_alignment_pred
    
    this_data['multiple_gt_pred'] = multiple_gt_pred
    
    if print_flag:
        print('\nparse pred gt_alignment/multiple_gt--')
        print('\nraw input--')
        print(
            {
                'ans_gt_alignment': ans_gt_alignment,
                'ans_multiple_gt': ans_multiple_gt,
                
            }
        )
    if gt_alignment_label_flag:
        # get acc
        '''
        anno['gt_alignment_label'] = json_data[i]['gt_alignment(0 - 10, 0 none, 10 full event)']
        
        anno['gt_alignment_quality'] = json_data[i]['query_ratio(0, extractly, 1, more, -1, less)']
        
        anno['multi_gt_label'] = json_data[i]['multi_gt_label (0, no, 1, some, 2 multi or full)']


        '''
        
        gt_alignment_acc = get_gt_alignment_acc(
            gt_alignment_pred=gt_alignment_pred,
            gt_label=this_data['gt_alignment_label']
        )
        
        multiple_gt_acc = get_multiple_gt_acc(
            multiple_gt_pred=multiple_gt_pred,
            gt_label=this_data['multi_gt_label'],
        )
        # get acc
        this_data['gt_alignment_acc'] = gt_alignment_acc
        
        this_data['multiple_gt_acc'] = multiple_gt_acc

    return this_data



def get_ratio_counter(gt_alignment_pred_list, prefix='gt_alignment'):
    gt_alignment_pred_list_0 = [x for x in gt_alignment_pred_list if x == 0]
    
    gt_alignment_pred_list_1 = [x for x in gt_alignment_pred_list if x == 1]
    print(f'\n{prefix} pred Counter')
    print(f'\n{prefix} = 0 ratio: %d/%d=%.3f, 1 ratio: %d/%d=%.3f, other: %.3f' % (
        len(gt_alignment_pred_list_0),
        len(gt_alignment_pred_list),
        len(gt_alignment_pred_list_0) / len(gt_alignment_pred_list),
        
        len(gt_alignment_pred_list_1),
        len(gt_alignment_pred_list),
        len(gt_alignment_pred_list_1) / len(gt_alignment_pred_list),
        
        1 - (len(gt_alignment_pred_list_0) + len(gt_alignment_pred_list_1) ) / len(gt_alignment_pred_list)
        
    ))
    

def compute_and_print_stats(data_list):
    """

    """

    # 初始化累加器和计数器
    total_gt_align_acc = 0.0
    total_multigt_acc = 0.0
    count_all = 0

    # 用于按标签分别统计
    gt0_sum = 0.0
    gt0_count = 0
    gt10_sum = 0.0
    gt10_count = 0

    mt0_sum = 0.0
    mt0_count = 0
    mt_non0_sum = 0.0
    mt_non0_count = 0

    for entry in data_list:


        gt_label = int(entry.get('gt_alignment_label'))
        gt_acc = entry.get('gt_alignment_acc', 0.0)
        mt_acc = entry.get('multiple_gt_acc', 0.0)
        mt_label = int(entry.get('multi_gt_label'))


        total_gt_align_acc += gt_acc
        total_multigt_acc += mt_acc
        count_all += 1


        if gt_label == 0:
            gt0_sum += gt_acc
            gt0_count += 1
        elif gt_label == 10:
            gt10_sum += gt_acc
            gt10_count += 1


        if mt_label == 0:
            mt0_sum += mt_acc
            mt0_count += 1
        else:
            mt_non0_sum += mt_acc
            mt_non0_count += 1


    avg_gt_align_acc = total_gt_align_acc / count_all if count_all > 0 else 0.0
    avg_multigt_acc = total_multigt_acc / count_all if count_all > 0 else 0.0

    avg_gt0_acc = gt0_sum / gt0_count if gt0_count > 0 else 0.0
    avg_gt10_acc = gt10_sum / gt10_count if gt10_count > 0 else 0.0

    avg_mt0_acc = mt0_sum / mt0_count if mt0_count > 0 else 0.0
    avg_mt_non0_acc = mt_non0_sum / mt_non0_count if mt_non0_count > 0 else 0.0

    # print average

    print(f" (N={count_all})  gt_alignment_acc : {avg_gt_align_acc:.4f}")
    print(f"(N={count_all})  multiple_gt_acc : {avg_multigt_acc:.4f}")



def get_all_metrics(data_list, gt_alignment_label_flag=False):
    '''

    '''
    
    # 1. counter
    
    # # gt_alignment_pred, multiple_gt_pred
    
    gt_alignment_pred_list = [x['gt_alignment_pred'] for x in data_list]
    
    multiple_gt_pred_list = [x['multiple_gt_pred'] for x in data_list]
    
    get_ratio_counter(gt_alignment_pred_list, prefix='gt_alignment')
    
    get_ratio_counter(multiple_gt_pred_list, prefix='multiple_gt')
    
    # 2. acc
    
    
    if gt_alignment_label_flag:
        compute_and_print_stats(data_list)


if __name__ == '__main__':
    
    '''
    parse number
    '''
    hard_output_list = [
        '1.0\n\nThe video clip shows a fire truck parked near a train accident scene, which aligns perfectly with the query.',
        '1.0\n\nThe video clip shows a man standing up in the background, which matches the query exactly.'
    ]
    for text in hard_output_list:
        extract_first_number(
            text,
            default_value=0, print_flag=True
        )