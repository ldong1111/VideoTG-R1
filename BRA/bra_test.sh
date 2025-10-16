# source ~/.bashrc

# conda activate timezero

work_path=$(dirname $0)





LOG_ROOT_PATH=../srun_eval_full_dataset_logs


mkdir -p ${LOG_ROOT_PATH}


video_dir_path=your_Charades_v1_480_videos/

use_cache=1
model_train_flag=0



export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7


split="train"
text_before_video_flag=0




model_base=/mnt/petrelfs/share_data/videointern/Qwen2.5-VL-7B-Instruct

echo "model_base=${model_base}"

# # # enlarge_context_ratio, enlarge_max_context_time
enlarge_context_ratio=0.1
enlarge_max_context_time=5



##############################
# usage exmaple

CPU_PER_TASK=16
dataset=$1  # 

base_dataset_size=$2
this_fold_index=$3



# debug
# export CUDA_VISIBLE_DEVICES=0

# bash test.sh cosmo_cap 22000 0 16 

RUN_NAME=full_eval_dataset_${dataset}_this_fold_index_${this_fold_index}

echo " job_name=${RUN_NAME}, work_path=${work_path}, CPU_PER_TASK=${CPU_PER_TASK}, "


python -u multi_gt_multi_fold_eval.py \
    --model_base ${model_base} \
    --dataset ${dataset} \
    --exp_name ${RUN_NAME} \
    --split ${split} \
    --base_dataset_size ${base_dataset_size} \
    --this_fold_index ${this_fold_index} \
    --video_dir_path ${video_dir_path} \
    --use_cache=${use_cache} \
    --model_train_flag=${model_train_flag} \
    --text_before_video_flag=${text_before_video_flag} \
    --enlarge_context_ratio=${enlarge_context_ratio} \
    --enlarge_max_context_time=${enlarge_max_context_time} \
    2>&1 | tee -a ${work_path}/log_${RUN_NAME}.txt
