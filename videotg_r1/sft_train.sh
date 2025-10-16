work_path=$(dirname $0)


export WANDB_PROJECT=Video-GRPO


export PYTHONPATH=".:$PYTHONPATH"


export DEBUG_MODE="true"

# login wandb
# wandb login 94103c5510243939d30c373bfcc9393c9fdb7b9b



video_folder=sssd:s3://myBucket_donglu/Charades_v1_480_videos/

# phdd2
# video_folder=phdd2:s3://star/Charades_v1_480/


LOG_ROOT_PATH=../VideoTG_r1_sft_test

mkdir -p ${LOG_ROOT_PATH}

export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export MASTER_PORT=$((12000 + $RANDOM % 20000))
export TF_CPP_MIN_LOG_LEVEL=3


echo "MASTER_PORT=${MASTER_PORT}"

# # dataset_name_list='qvhighlights,didemo,tacos,queryd,hirest_grounding,hirest_step,cosmo_cap,internvid_vtime', sample_method='random', sample_ratio=0.1
dataset_name_list='qvhighlights,didemo,tacos,queryd,hirest_grounding,hirest_step,cosmo_cap,internvid_vtime'

# pass_k_original_eariest, pass_k_original_middle, pass_k_original_hardest
# center_number_middle
# pass_k_original_balanced_middle, pass_k_original_hardest
sample_method=${2}
sample_ratio=${3}

# bash sft_train.sh test multi_eq_0 0.1 83 88
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
RUN_NAME=sft_${1}_sample_method_${2}_sample_ratio_${sample_ratio}


echo "RUN_NAME=${RUN_NAME}--"

export LOG_PATH="${LOG_ROOT_PATH}/${RUN_NAME}.txt"

FAKE_NAME=python

# 0414, 137,9,28,34,98, 6, 40, 68

# 0417, shaojie 28, 24, 98(48)，6, 8

# cpus-per-tas
CPUS_PER_TASK=2


#######################
# dataset hypers
dataset_name_list='qvhighlights,didemo,tacos,queryd,hirest_grounding,hirest_step,cosmo_cap,internvid_vtime'

sample_method=${2}
sample_ratio=${3}


###########################
# new hypers
disturb_ratio=1
min_sub_video_duration=100
min_sub_video_ratio=0.5
disturb_video_type='iou<=0.3'
fine_to_coarse_warmup_ratio=0.5
# disturb_video_type='all'
sub_video_ratio_warmup_stride=0.25


OUTDIR=./outputs/${RUN_NAME}

mkdir -p ${OUTDIR}

srun -p videop1 \
    --gres=gpu:8 \
    --nodes=2 \
    --ntasks=16 \
    --ntasks-per-node=8 \
    --cpus-per-task=${CPUS_PER_TASK} \
    --kill-on-bad-exit=1 \
    --quotatype=reserved \
    -o $LOG_ROOT_PATH/$RUN_NAME \
    --async \
    python -u src/sft/sft_grounding_my_with_stride.py \
    --disturb_ratio ${disturb_ratio} \
    --min_sub_video_duration ${min_sub_video_duration} \
    --min_sub_video_ratio ${min_sub_video_ratio} \
    --disturb_video_type ${disturb_video_type} \
    --fine_to_coarse_warmup_ratio ${fine_to_coarse_warmup_ratio} \
    --sub_video_ratio_warmup_stride ${sub_video_ratio_warmup_stride} \
    --deepspeed ./zero3_offload.json \
    --model_name_or_path /mnt/petrelfs/share_data/videointern/Qwen2.5-VL-7B-Instruct \
    --train_data_path your_base_dir/NextGQA/nextgqa_val.json \
    --eval_data_path your_base_dir/NextGQA/nextgqa_test.json \
    --dataset_name_list=${dataset_name_list} \
    --sample_method=${sample_method} \
    --sample_ratio=${sample_ratio} \
    --dataset_name xxx \
    --learning_rate 2.0e-5 \
    --num_train_epochs 2 \
    --max_seq_length 8192 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --gradient_checkpointing \
    --bf16 \
    --torch_dtype bfloat16 \
    --logging_steps 5 \
    --eval_strategy no \
    --report_to tensorboard \
    --output_dir $OUTDIR \
    --save_steps 2000 \
    --save_total_limit 1 \
    --save_only_model true \
    2>&1 | tee -a ${work_path}/log_${RUN_NAME}.txt
