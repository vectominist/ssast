import sys

from torch import nn

sys.path.append("/data/sls/scratch/hengjui/s3prl")
from s3prl.nn import S3PRLUpstream


class S3prlWrapper(nn.Module):
    def __init__(
        self,
        label_dim=527,
        pretrain_stage=True,
        load_pretrained_mdl_path=None,
        upstream_name=None,
        **kwargs
    ):
        super().__init__()

        assert pretrain_stage == False, "S3prlWrapper only supports fine-tuning stage"
        self.model = S3PRLUpstream(name=upstream_name, path_or_url=load_pretrained_mdl_path)
        self.dim = self.model.hidden_sizes[-1]

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, label_dim),
        )

    def forward(self, x, task, cluster=True, mask_patch=400):
        # expect input x = (batch_size, time frames), e.g., (12, 160000)
        result = self.model.upstream(x)

        x = result["hidden_states"][-1]
        x = x.mean(1)
        x = self.mlp_head(x)
        return x
