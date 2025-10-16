# source ~/.bashrc

# conda activate timezero

work_path=$(dirname $0)



CEPH_PREFIX=$1
CKPT_STEP=''


video_dir_path=sssd:s3://myBucket_donglu/Charades_v1_480_videos/

use_cache=1


echo "model_base=${CEPH_PREFIX}${CKPT_STEP}"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7


CPU_PER_TASK=16


split="default"

dataset_name=${2}

# 根据 dataset 设置 dataset_name
if [ "$dataset_name" == "charades" ]; then
    dataset_name="charades"
    video_dir_path=sssd:s3://myBucket_donglu/Charades_v1_480_videos/

elif [ "$dataset_name" == "anet" ]; then
    dataset_name="activitynet"

    video_dir_path=phdd2:s3://anet/ANet_320p_fps30/val/

else
    echo "Unsupported dataset: $dataset_name"
    exit 1
fi

LOG_ROOT_PATH=./eval_logs

mkdir -p ${LOG_ROOT_PATH}

RUN_NAME=eval_dataset_${dataset_name}

python -u evaluate_video_grounding.py \
    --model_base ${CEPH_PREFIX}${CKPT_STEP} \
    --dataset ${dataset_name} \
    --exp_name ${RUN_NAME} \
    --split ${split} \
    --video_dir_path ${video_dir_path} \
    --use_cache=${use_cache} 
