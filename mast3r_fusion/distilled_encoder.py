# From distillation/student.py of mast3r-slam-dune (the training script,
# distillation/distill_dune.py, stays there)
"""Small ViT that replaces the DUNE encoder: same patch size (14) and output (dict
of LayerNorm'ed tokens of the teacher dimension), so that it can be put in front
of the MASt3R decoder and the retrieval projector unchanged.

By default it is a grayscale network (in_chans=1). It still accepts the 3 channel
input of the DUNE encoder, which it converts to grayscale itself."""
import torch
import torch.nn as nn

# DUNE input normalization
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# Normalization of the grayscale input of the student
GRAY_MEAN, GRAY_STD = 0.449, 0.226
LUMA = (0.299, 0.587, 0.114)  # ITU-R 601, as PIL and torchvision


def _channels(values, x):
    return torch.tensor(values, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)


def rgb_to_gray(x):
    """DUNE normalized RGB (B, 3, H, W) to the normalized grayscale (B, 1, H, W)"""
    gray = ((x * _channels(STD, x) + _channels(MEAN, x)) * _channels(LUMA, x)).sum(1, keepdim=True)
    return (gray - GRAY_MEAN) / GRAY_STD


def gray_to_rgb(gray):
    """Normalized grayscale (B, 1, H, W) to DUNE normalized RGB with 3 equal channels"""
    gray = (gray * GRAY_STD + GRAY_MEAN).expand(-1, 3, -1, -1)
    return (gray - _channels(MEAN, gray)) / _channels(STD, gray)


class DistilledEncoder(nn.Module):
    def __init__(
        self, arch="vit_tiny", image_size=448, patch_size=14, out_dim=768, in_chans=1, head="mlp", qk_norm=True
    ):
        super().__init__()
        from realm.dune.dune import build_encoder

        assert in_chans in (1, 3), "Grayscale (1) or RGB (3) input"
        assert head in ("linear", "mlp")
        self.cfg = dict(
            arch=arch,
            image_size=image_size,
            patch_size=patch_size,
            out_dim=out_dim,
            in_chans=in_chans,
            head=head,
            qk_norm=qk_norm,
        )
        # Same options as the DUNE encoder (see realm.dune.options.EncoderOptions)
        self.vit = build_encoder(
            image_size,
            dict(
                arch=arch,
                patch_size=patch_size,
                num_register_tokens=0,
                in_chans=in_chans,
                # LayerNorm of the queries and keys: without it the attention logits of
                # the first blocks grow to 1e5 and more during the distillation (one hot
                # attention), block after block, and the training degrades
                qk_norm=qk_norm,
            ),
        )
        self.patch_size = patch_size
        self.in_chans = in_chans
        # To the teacher dimension. It predicts the teacher tokens standardized with
        # their per channel statistics (set before the training), which the output
        # undoes: the teacher tokens share a large common component that would
        # otherwise dominate the distillation loss
        # A linear layer limits the prediction to a subspace of the dimension of the
        # student (192 of 768 for the ViT-Tiny), the MLP does not
        dim = self.vit.embed_dim
        if head == "linear":
            self.proj = nn.Linear(dim, out_dim)
        else:
            self.proj = nn.Sequential(nn.Linear(dim, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))
        self.register_buffer("t_mean", torch.zeros(out_dim))
        self.register_buffer("t_std", torch.ones(out_dim))

    def forward(self, x, standardized=False):
        """x: DUNE normalized RGB (B, 3, H, W) or, for a grayscale student, also
        (B, 1, H, W) normalized with GRAY_MEAN and GRAY_STD"""
        if x.shape[1] != self.in_chans:
            if self.in_chans != 1:
                raise ValueError(f"Expected {self.in_chans} channels, got {x.shape[1]}")
            x = rgb_to_gray(x)
        f = self.vit.forward_features(x)
        tokens = torch.cat([f["x_norm_clstoken"][:, None], f["x_norm_patchtokens"]], 1)
        tokens = self.proj(tokens)
        if not standardized:
            tokens = tokens * self.t_std + self.t_mean
        return {"x_norm_clstoken": tokens[:, 0], "x_norm_patchtokens": tokens[:, 1:]}


def load_student(path, device="cpu"):
    """Distilled encoder from a checkpoint of distillation/distill_dune.py (mast3r-slam-dune)"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    # Checkpoints from before the grayscale student are RGB, the ones from before
    # the MLP head have a linear one, the first ones have no query and key norm
    model = DistilledEncoder(**{"in_chans": 3, "head": "linear", "qk_norm": False, **ckpt["student_cfg"]})
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()
