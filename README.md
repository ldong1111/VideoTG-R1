

![xxxxxxxx](./figs/main.png) 

> **TL;DR:** Data-Efficient Video Temporal Grounding.

**VideoTG-R1**  is a multi-agent system for data-efficient video temporal grounding. It contains three modules: 1) Boundary Reflection Agent filters the training data by identifying and discarding partially annotated samples; 2) Difficulty Estimation Agent estimates the difficulty of each sample via zero-shot evaluation; and 3) Curriculum RL strategy dynamically masks the videos of hard-to-ground samples according to the training steps, to ease the training difficulty of hard-to-ground samples. VideoTG-R1 achieves state-of-the-art performance on Charades-STA and ActivityNet-Captions. Moreover, with only 10\% of the training samples and 21\% of the computational budget, VideoTG-R1 outperforms full-data counterparts under both group relative policy optimization (GRPO) and supervised fine-tuning (SFT).

![xx](./figs/BRA.png) 

![xx](./figs/curriculum_RL.png) 

## Code Environment Preparation

pip install requirements.txt



## Dataset Preparation

All training and evaluation datasets can be download in [VideoMind's huggingface](https://huggingface.co/datasets/yeliudev/VideoMind-Dataset/tree/main).



## Evaluation
1. video grounding

```
cd Eval

your_ckpt=xxx
dataset_name=charades # or anet

bash video_grounding.sh ${dataset_name}
```
2. grounded qa
```
cd Eval

your_ckpt=xxx
dataset_name=rextime # or nextgqa

bash grounded_qa.sh ${dataset_name}
```


## Fast Training
1. You should download the **intermediate_results**  in the huggingface first.
```
cd ./videotg_r1

bash grpo_train.sh
```

## Full Training
1. **boundary reflection agent**
    1. evaluate each dataset from 'qvhighlights,didemo,tacos,queryd,hirest_grounding,hirest_step,cosmo_cap,internvid_vtime'
    2. you can run the code with single/multiple gpus.
```
cd ./BRA

dataset_name=cosmo_cap  
each_fold_size=22000
fold_index=0

bash bra_test.sh ${dataset_name} ${each_fold_size} ${fold_index} 

```
2. **difficulty estimation agent**
   1. evaluate each dataset from 'qvhighlights,didemo,tacos,queryd,hirest_grounding,hirest_step,cosmo_cap,internvid_vtime'
    2. you can run the code with single/multiple gpus.
```


cd ./DEA

dataset_name=cosmo_cap  
each_fold_size=22000
fold_index=0

bash bra_test.sh ${dataset_name} ${each_fold_size} ${fold_index} 

```

3. **curriculum grpo**

```

cd ./videotg_r1

bash grpo_train.sh

```


## Acknowledgement
VideoTG-R1 is built with reference to the following projects: [VideoMind](https://github.com/yeliudev/VideoMind) and [VideoChat-R1](https://github.com/OpenGVLab/VideoChat-R1). Thanks for their work!
