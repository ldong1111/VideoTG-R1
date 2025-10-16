# source ~/.bashrc

# conda activate timezero

work_path=$(dirname $0)



use_cache=1

CEPH_PREFIX=$1

CKPT_STEP=''

echo "model_base=${CEPH_PREFIX}${CKPT_STEP}"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

CPU_PER_TASK=16


dataset_name=${2}
split="test"



LOG_ROOT_PATH=srun_eval_${dataset_name}_logs_0630
mkdir -p ${LOG_ROOT_PATH}



#############################
# grounded qa model
model_base_qa=/mnt/petrelfs/share_data/videointern/Qwen2-VL-7B-Instruct
qa_flag=1

#############################
# grounded qa hyper
# NOT Used
grounding_qa_interval_type=enlarged  # min_len/ enlarged
grounding_context_min_len=32

grounding_context_ratio=0.2  # maybe very large
grounding_context_min_time=10

use_subtitle_flag=0

# max_frames for cg_bench
max_frames_grounding=-1
max_frames_qa=-1

### important
model_type=${CEPH_PREFIX}${CKPT_STEP}  # videomind or my_random



RUN_NAME=eval_dataset_${dataset_name}


python -u evaluate_grounded_qa.py \
    --model_base ${CEPH_PREFIX}${CKPT_STEP} \
    --dataset ${dataset_name} \
    --exp_name ${RUN_NAME} \
    --grounding_eval_model ${model_type} \
    --split ${split} \
    --use_cache=${use_cache} \
    --model_base_qa=${model_base_qa} \
    --max_frames_grounding=${max_frames_grounding} \
    --max_frames_qa=${max_frames_qa} \
    --grounding_qa_interval_type=${grounding_qa_interval_type} \
    --grounding_context_min_len=${grounding_context_min_len} \
    --grounding_context_ratio=${grounding_context_ratio} \
    --grounding_context_min_time=${grounding_context_min_time} \
    --use_subtitle_flag=${use_subtitle_flag}
