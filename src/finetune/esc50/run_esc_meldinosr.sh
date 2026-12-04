#!/bin/bash
#SBATCH -J esc_ft          # Your job name to be displayed by squeue
#SBATCH -o log/esc_ft_%j.out   # path to write stdout, %j will be jobID
#SBATCH -e log/esc_ft_%j.err   # path to write stderr, %j will be jobID
#SBATCH --qos=regular
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --partition=2080
#SBATCH --mem=32GB

## Set the python environment you want to use for your code
PYTHON_VIRTUAL_ENVIRONMENT=s3prl-a6-py39
CONDA_ROOT=/data/sls/r/u/hengjui/home/miniconda3
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate $PYTHON_VIRTUAL_ENVIRONMENT

# prep esc50 dataset and download the pretrained model
# if [ -e data/datafiles ]
# then
#     echo "esc-50 already downloaded and processed."
# else
#     python prep_esc50.py
# fi
# if [ -e SSAST-Base-Patch-400.pth ]
# then
#     echo "pretrained model already downloaded."
# else
#     wget https://www.dropbox.com/s/ewrzpco95n9jdz6/SSAST-Base-Patch-400.pth?dl=1 -O SSAST-Base-Patch-400.pth
# fi

# pretrain_exp=
# pretrain_model=SSAST-Base-Patch-400
# pretrain_path=./${pretrain_exp}/${pretrain_model}.pth
model_name=$1
pretrained_mdl_path=/data/sls/scratch/hengjui/exp/ast_exp/${model_name}/checkpoint_last.pt
exp_dir=/data/sls/scratch/hengjui/exp/ssast_ft_exp

dataset=esc50
dataset_mean=-6.6268077
dataset_std=5.358466
target_length=512
noise=True

bal=none
lr=1e-4
freqm=24
timem=96
mixup=0
epoch=50
batch_size=48
fshape=16
tshape=16
fstride=10
tstride=10

task=ft_avgtok
model_size=base
head_lr=1

# base_exp_dir=./exp/test01-${dataset}-f${fstride}-${fshape}-t${tstride}-${tshape}-b${batch_size}-lr${lr}-${task}-${model_size}-${pretrain_exp}-${pretrain_model}-${head_lr}x-noise${noise}
base_exp_dir=${exp_dir}/${dataset}-b${batch_size}-lr${lr}-${model_name}-${head_lr}x-noise${noise}

for((fold=1;fold<=5;fold++));
do
  echo 'now process fold'${fold}

  exp_dir=${base_exp_dir}/fold${fold}

  tr_data=./data/datafiles/esc_train_data_${fold}.json
  te_data=./data/datafiles/esc_eval_data_${fold}.json

  CUDA_CACHE_DISABLE=1 python -W ignore ../../run.py --dataset ${dataset} \
  --data-train ${tr_data} --data-val ${te_data} --exp-dir $exp_dir \
  --label-csv ./data/esc_class_labels_indices.csv --n_class 50 \
  --lr $lr --n-epochs ${epoch} --batch-size $batch_size --save_model False \
  --freqm $freqm --timem $timem --mixup ${mixup} --bal ${bal} \
  --tstride $tstride --fstride $fstride --fshape ${fshape} --tshape ${tshape} --warmup False --task ${task} \
  --model_size ${model_size} --adaptschedule False \
  --pretrained_mdl_type meldinosr \
  --pretrained_mdl_path ${pretrained_mdl_path} \
  --dataset_mean ${dataset_mean} --dataset_std ${dataset_std} --target_length ${target_length} \
  --num_mel_bins 128 --head_lr ${head_lr} --noise ${noise} \
  --lrscheduler_start 6 --lrscheduler_step 1 --lrscheduler_decay 0.85 --wa False --loss CE --metrics acc \
  || exit 1;
done

python ./get_esc_result.py --exp_path ${base_exp_dir}
