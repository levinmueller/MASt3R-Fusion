import torch.nn as nn

from mast3r_fusion.config import config


class RetrievalProjector(nn.Module):
    """Maps DUNE patch tokens to the MASt3R encoder space, so that the MASt3R
    retrieval model can be reused for loop closure and relocalization."""

    def __init__(self, projector, teacher_norm):
        super().__init__()
        self.projector = projector
        self.enc_embed_dim = projector.output_dim
        self.register_buffer("mean", teacher_norm.mean.clone())
        self.register_buffer("std", teacher_norm.std.clamp(min=teacher_norm.eps))

    def forward(self, feat):
        # The projector predicts standardized teacher features
        return self.projector(feat) * self.std + self.mean


class DuneMASt3R(nn.Module):
    """Exposes a REALM model (DUNE encoder + MASt3R decoder head) through the
    subset of the AsymmetricMASt3R interface used by mast3r_fusion."""

    def __init__(self, realm, retrieval_proj):
        super().__init__()
        assert realm.siamese, "REALM has to be built with the mast3r head"
        self.realm = realm
        self.retrieval_proj = retrieval_proj

    def _encode_image(self, img, true_shape):
        feat, pos, _ = self.realm._encode(img)
        return feat["x_norm_patchtokens"], pos, None

    def _decoder(self, feat1, pos1, feat2, pos2):
        return self.realm.head._decoder(feat1, pos1, feat2, pos2)

    def _downstream_head(self, head_num, decout, img_shape):
        return self.realm.head._downstream_head(head_num, decout, img_shape)


def load_dune(device="cuda"):
    try:
        from realm import REALM_creator
        from realm.dune.dune import load_dune_from_checkpoint
        from realm.model_factory import _resolve_path
    except ImportError as e:
        raise ImportError(
            "model.type: dune needs the REALM package "
            "(https://github.com/utiasSTARS/REALM), see the README"
        ) from e

    # Images only: without realm_checkpoint the event encoder is not built
    cfg = dict(config["model"]["realm"])
    cfg.pop("realm_checkpoint", None)
    realm = REALM_creator(cfg)

    # Distilled encoder (ViT-Tiny) in place of the DUNE one: it has the same input
    # and output, the decoder and the retrieval projector are unchanged
    student_ckpt = config["model"].get("student_checkpoint")
    if student_ckpt:
        from mast3r_fusion.distilled_encoder import load_student

        realm.encoder_rgb = load_student(student_ckpt)
        print(f"Encoder: distilled student {student_ckpt}")

    teacher = config["model"]["retrieval_projector"]
    dune = load_dune_from_checkpoint(str(_resolve_path(cfg["base_checkpoint"])))[0]
    retrieval_proj = RetrievalProjector(
        dune.projectors[teacher], dune.teacher_norms[teacher].normalizers["patch"]
    )

    model = DuneMASt3R(realm, retrieval_proj).to(device)
    model.eval()
    return model
