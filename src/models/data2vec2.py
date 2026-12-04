import sys

import torch
from torch import nn

sys.path.append("/data/sls/scratch/hengjui/fairseq-bestrq/fairseq/models")
from uas_kd.teacher import Data2Vec2Teacher


class Data2Vec2Wrapper(nn.Module):
    def __init__(
        self,
        label_dim=527,
        pretrain_stage=True,
        load_pretrained_mdl_path=None,
        **kwargs
    ):
        super().__init__()

        assert (
            pretrain_stage == False
        ), "Data2Vec2Wrapper only supports fine-tuning stage"
        self.model = Data2Vec2Teacher(
            load_pretrained_mdl_path,
            # mask_prob=0.2,
            # mask_length=5,
            # mask_channel_prob=0.15,
            # mask_channel_length=16,
            # freeze_local_encoder=False,
        )

        self.cfg = self.model.cfg
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(self.model.hidden_dim),
            nn.Linear(self.model.hidden_dim, label_dim),
        )

    def forward(self, x, task, cluster=True, mask_patch=400):
        # expect input x = (batch_size, time_frame_num), e.g., (12, 160000)
        result = self.model.forward(wavs=x, mask=self.training)

        x = result["hidden_states"][-1]
        x = x.mean(1)
        x = self.mlp_head(x)
        return x
