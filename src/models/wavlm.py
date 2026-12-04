import sys

import torch
from torch import nn

sys.path.append("/data/sls/scratch/hengjui/fairseq-bestrq/fairseq/models")
from uas_kd.teacher import WavLMTeacher


class WavLMWrapper(nn.Module):
    def __init__(
        self,
        label_dim=527,
        pretrain_stage=True,
        load_pretrained_mdl_path=None,
        **kwargs
    ):
        super().__init__()

        assert pretrain_stage == False, "WavLMWrapper only supports fine-tuning stage"
        self.model = WavLMTeacher(load_pretrained_mdl_path)

        self.cfg = self.model.cfg
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(self.model.hidden_dim),
            nn.Linear(self.model.hidden_dim, label_dim),
        )

    def forward(self, x, task, cluster=True, mask_patch=400):
        # expect input x = (batch_size, time_frame_num), e.g., (12, 160000)
        result = self.model.forward(x)

        x = result["hidden_states"][-1]
        x = x.mean(1)
        x = self.mlp_head(x)
        return x
