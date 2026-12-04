#!/bin/bash
#SBATCH -J as_eval              # Your job name to be displayed by squeue
#SBATCH -o log/as_eval_%j.out   # path to write stdout, %j will be jobID
#SBATCH -e log/as_eval_%j.err   # path to write stderr, %j will be jobID
#SBATCH --qos=regular
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --partition=2080
#SBATCH --mem=16GB

## Set the python environment you want to use for your code
PYTHON_VIRTUAL_ENVIRONMENT=s3prl-a6-py39
CONDA_ROOT=/data/sls/r/u/hengjui/home/miniconda3
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate $PYTHON_VIRTUAL_ENVIRONMENT

# model_name=usad_base_scale_v2
# num_updates=$1
model_size=$1
if [ $model_size == "small" ]
then
  model_name=usad_small_scale_v3
  head_lr=100  # small models require larger head_lr
elif [ $model_size == "base" ]
then
  model_name=usad_base_scale_v2
  head_lr=1
elif [ $model_size == "medium" ]
then
  model_name=usad_medium_scale_v1
  head_lr=1
elif [ $model_size == "large" ]
then
  model_name=usad_large_scale_v1
  head_lr=1
else
  echo "Invalid model size. Please choose from small, base, medium, or large."
  exit 1
fi
num_updates=$2
pretrained_mdl_path=/data/sls/scratch/hengjui/exp/usad_exp/${model_name}/checkpoint_1_${num_updates}.pt
model_name=${model_name}_u${num_updates}
exp_dir=/data/sls/scratch/hengjui/exp/ssast_ft_exp

dataset=audioset
set=b  # b: balanced, f: full
dataset_mean=-4.2677393
dataset_std=4.5689974
target_length=1024
noise=False

task=ft_avgtok
# model_size=base
# head_lr=1  # small models require larger head_lr
warmup=True

if [ $set == b ]
then
  bal=none
  lr=5e-5
  epoch=25
  lr_sch_start=10
  lr_sch_step=5
  batch_size=12
  tr_data=/data/sls/scratch/yuangong/aed-pc/src/enhance_label/datafiles_local/balanced_train_data_type1_2_mean.json
  wa_start=6
  wa_end=25
elif [ $set == f ]
then
  bal=bal
  lr=5e-5
  epoch=5
  lr_sch_start=2
  lr_sch_step=1
  batch_size=80  # a5 * 4
  tr_data=/data/sls/scratch/yuangong/aed-pc/src/enhance_label/datafiles_local/whole_train_data.json
  wa_start=1
  wa_end=5
fi

te_data=/data/sls/scratch/yuangong/audioset/datafiles/eval_data.json
freqm=48
timem=192
mixup=0.5
fstride=10
tstride=10
fshape=16
tshape=16
exp_dir=${exp_dir}/${dataset}-${set}-b${batch_size}-lr${lr}-${task}-${model_name}-${head_lr}x-wu${warmup}

for wa_start in 9 12 15 18 21
do
    CUDA_CACHE_DISABLE=1 python -W ignore ../../run.py --dataset ${dataset} \
    --data-train ${tr_data} --data-val ${te_data} --exp-dir $exp_dir \
    --label-csv ./data/class_labels_indices.csv --n_class 527 \
    --lr $lr --n-epochs ${epoch} --batch-size $batch_size --save_model True \
    --freqm $freqm --timem $timem --mixup ${mixup} --bal ${bal} \
    --tstride $tstride --fstride $fstride --fshape ${fshape} --tshape ${tshape} --warmup ${warmup} --task ${task} \
    --model_size ${model_size} --adaptschedule False \
    --pretrained_mdl_type usad \
    --pretrained_mdl_path ${pretrained_mdl_path} \
    --dataset_mean ${dataset_mean} --dataset_std ${dataset_std} --target_length ${target_length} \
    --num_mel_bins 128 --head_lr ${head_lr} --noise ${noise} \
    --lrscheduler_start ${lr_sch_start} --lrscheduler_step ${lr_sch_step} --lrscheduler_decay 0.5 \
    --wa True --wa_start ${wa_start} --wa_end ${wa_end} \
    --loss BCE --metrics mAP \
    --skip_train True
done
