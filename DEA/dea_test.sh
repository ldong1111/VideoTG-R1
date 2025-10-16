# source ~/.bashrc

# conda activate timezero

work_path=$(dirname $0)





LOG_ROOT_PATH=./srun_multi_dataset_eval_logs

mkdir -p ${LOG_ROOT_PATH}


use_cache=0
model_train_flag=0

text_before_video_flag=0


echo "model_base=${CEPH_PREFIX}${CKPT_STEP}"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7


echo " job_name=${RUN_NAME}, work_path=${work_path}"

model_base=${CEPH_PREFIX}${CKPT_STEP}

model_base=/mnt/petrelfs/share_data/videointern/Qwen2.5-VL-7B-Instruct


dataset_name=$1

base_dataset_size=$2
this_dataset_fold_index=$2=3

video_fps=2

RUN_NAME=text_after_video_zs_eval_video_fps_${video_fps}_${dataset_name}_fold_index_${this_dataset_fold_index}

echo "model_base=${model_base}, RUN_NAME=${RUN_NAME}"


# export CUDA_VISIBLE_DEVICES=1


python -u zs_num_generation.py \
    --model_base ${model_base} \
    --dataset ${dataset_name} \
    --exp_name ${RUN_NAME} \
    --use_cache=${use_cache} \
    --model_train_flag=${model_train_flag} \
    --text_before_video_flag=${text_before_video_flag} \
    --base_dataset_size=${base_dataset_size} \
    --video_fps=${video_fps} \
    --this_dataset_fold_index=${this_dataset_fold_index} \
    2>&1 | tee -a ${work_path}/log_${RUN_NAME}.txt
