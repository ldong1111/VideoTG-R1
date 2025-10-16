work_path=$(dirname $0)


export WANDB_PROJECT=Video-GRPO


export PYTHONPATH=".:$PYTHONPATH"


export DEBUG_MODE="true"

# login wandb
# wandb login 94103c5510243939d30c373bfcc9393c9fdb7b9b



video_folder=sssd:s3://myBucket_donglu/Charades_v1_480_videos/

# phdd2
# video_folder=phdd2:s3://star/Charades_v1_480/


LOG_ROOT_PATH=./srun_videotg_r1_test

mkdir -p ${LOG_ROOT_PATH}

export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export MASTER_PORT=$((12000 + $RANDOM % 20000))
export TF_CPP_MIN_LOG_LEVEL=3



echo "MASTER_PORT=${MASTER_PORT}"

# # dataset_name_list='qvhighlights,didemo,tacos,queryd,hirest_grounding,hirest_step,cosmo_cap,internvid_vtime', sample_method='random', sample_ratio=0.1
dataset_name_list='qvhighlights,didemo,tacos,queryd,hirest_grounding,hirest_step,cosmo_cap,internvid_vtime'


sample_method=${2}
sample_ratio=0.1



RUN_NAME=videotg_r1_${1}_sample_method_${2}

echo "RUN_NAME=${RUN_NAME}--"

export LOG_PATH="${LOG_ROOT_PATH}/${RUN_NAME}.txt"

FAKE_NAME=python


CPUS_PER_TASK=1


###########################
# new hypers
disturb_ratio=1
min_sub_video_duration=100
min_sub_video_ratio=0.5
disturb_video_type='iou<=0.3'
fine_to_coarse_warmup_ratio=0.5
# disturb_video_type='all'
sub_video_ratio_warmup_stride=0.25


mkdir -p ./outputs

OUTDIR=./outputs/${RUN_NAME}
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
    python -u src/open_r1/grpo_videotg_r1.py \
    --disturb_ratio ${disturb_ratio} \
    --min_sub_video_duration ${min_sub_video_duration} \
    --min_sub_video_ratio ${min_sub_video_ratio} \
    --disturb_video_type ${disturb_video_type} \
    --fine_to_coarse_warmup_ratio ${fine_to_coarse_warmup_ratio} \
    --sub_video_ratio_warmup_stride ${sub_video_ratio_warmup_stride} \
    --deepspeed ./zero3_offload.json \
    --output_dir $OUTDIR \
    --model_name_or_path /mnt/petrelfs/share_data/videointern/Qwen2.5-VL-7B-Instruct \
    --train_data_path ./Charades/charades_annotation/train.json \
    --eval_data_path ./Charades/charades_annotation/val.json \
    --dataset_name_list=${dataset_name_list} \
    --sample_method=${sample_method} \
    --sample_ratio=${sample_ratio} \
    --video_folder ${video_folder} \
    --dataset_name xxx \
    --max_prompt_length 8192 \
    --max_completion_length 1024 \
    --num_generations 8 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --logging_steps 1 \
    --bf16 \
    --torch_dtype bfloat16 \
    --data_seed 42 \
    --gradient_checkpointing true \
    --attn_implementation flash_attention_2 \
    --num_train_epochs 2 \
    --run_name $RUN_NAME \
    --report_to none \
    --save_steps 2000 \
    --save_total_limit 1 \
    --save_only_model true \
    2>&1 | tee -a ${work_path}/log_${RUN_NAME}.txt
