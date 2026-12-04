import torch
from torch import nn

from .dphubert_modules.model import wav2vec2_model


class DpWavlmWrapper(nn.Module):
    def __init__(
        self,
        label_dim=527,
        pretrain_stage=True,
        load_pretrained_mdl_path=None,
        **kwargs,
    ):
        super().__init__()

        assert pretrain_stage == False, "DpWavlmWrapper only supports fine-tuning stage"
        ckpt = torch.load(load_pretrained_mdl_path)
        model = wav2vec2_model(**ckpt["config"])
        result = model.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"missing: {result.missing_keys}, unexpected: {result.unexpected_keys}")
        print(f"{sum(p.numel() for p in model.parameters())} params")
        self.model = model

        self.encoder_embed_dim = ckpt["config"]["encoder_embed_dim"]
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(self.encoder_embed_dim),
            nn.Linear(self.encoder_embed_dim, label_dim),
        )

    def forward(self, x, task, cluster=True, mask_patch=400):
        # expect input x = (batch_size, time_frame_num, frequency_bins), e.g., (12, 1024, 128)
        feat_list, lengths = self.model.extract_features(waveforms=x)

        x = feat_list[-1]
        x = x.mean(1)
        x = self.mlp_head(x)
        return x
