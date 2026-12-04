import sys

import torch
from torch import nn

sys.path.append("/data/sls/scratch/hengjui/fairseq-bestrq/fairseq/models")
from uas_kd import USADModel


class USADWrapper(nn.Module):
    def __init__(
        self,
        label_dim=527,
        pretrain_stage=True,
        load_pretrained_mdl_path=None,
        **kwargs
    ):
        super().__init__()

        assert pretrain_stage == False, "USADWrapper only supports fine-tuning stage"
        self.model = USADModel.load_from_checkpoint(load_pretrained_mdl_path).cuda()
        self.model.remove_pretraining_modules()
        self.model.set_dropout(0)

        self.cfg = self.model.cfg
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(self.cfg.encoder_dim),
            nn.Linear(self.cfg.encoder_dim, label_dim),
        )

    def forward(self, x, task, cluster=True, mask_patch=400):
        # expect input x = (batch_size, time_frame_num, frequency_bins), e.g., (12, 1024, 128)
        source = torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)
        result = self.model.forward(
            source,
            mel=x,
            mask=False,
            features_only=True,
            # get_pred_feats=False,
        )

        x = result["x"]
        x = x.mean(1)
        x = self.mlp_head(x)
        return x
