"""Split a merged DUNE-MASt3R checkpoint (DUNE encoder + MASt3R decoder, as in
dunemast3r_cvpr25_vitbase.pth with the encoder under dune_backbone.*) into the
encoder and head checkpoints that REALM loads from model.realm.dune_checkpoint
and model.realm.pretrained_head.

The merged model applies a LayerNorm (norm.*) to the DUNE tokens before the
decoder, which the REALM head does not have. Since it is an affine map of the
DUNE output, it is folded by default into the head layers that take the encoder
tokens (decoder_embed, and the first DPT hook / descriptor MLP of both heads).

    python scripts/split_dune_mast3r.py checkpoints/my_dune_model.pth
"""
import argparse
import pathlib

import torch

# Decoder parameters of the merged model that are not part of the REALM head
# (AsymmetricMASt3R built with enc_depth=0, the encoder is DUNE)
UNUSED_MAST3R = ["mask_token", "patch_embed.", "enc_norm."]


def split(sd, prefix):
    return {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}


def fold_norm(head, norm, dune_norm):
    """Fold norm into the layers that take the encoder tokens. With the DUNE output
    x = gd * n(x0) + bd, norm(x0) = g * n(x0) + b = scale * x + shift per channel,
    so each layer W @ norm(x0) + c becomes (W * scale) @ x + (c + W @ shift)."""
    g, b = norm["weight"].double(), norm["bias"].double()
    gd, bd = dune_norm["weight"].double(), dune_norm["bias"].double()
    scale = g / gd
    shift = b - scale * bd
    n = scale.numel()
    # The decoder input, and the encoder tokens given to the heads directly: the
    # first DPT hook (hooks_idx[0] == 0) and the descriptor MLP (concatenated with
    # the decoder tokens)
    targets = [("decoder_embed", slice(None))]
    for i in [1, 2]:
        targets += [
            (f"downstream_head{i}.dpt.act_postprocess.0.0", slice(None)),
            (f"downstream_head{i}.head_local_features.fc1", slice(0, n)),
        ]
    for name, cols in targets:
        W, c = head[f"{name}.weight"], head[f"{name}.bias"]
        dtype = W.dtype
        W, c = W.double().clone(), c.double()
        Wc = W[:, cols]
        assert Wc.shape[1] == n and Wc[0, 0].numel() == 1, f"{name}: {tuple(W.shape)}"
        c = c + Wc.reshape(Wc.shape[0], n) @ shift
        W[:, cols] = Wc * scale.view(1, n, *[1] * (W.ndim - 2))
        head[f"{name}.weight"], head[f"{name}.bias"] = W.to(dtype), c.to(dtype)
    return head


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", help="Merged DUNE-MASt3R checkpoint")
    parser.add_argument(
        "--dune-template",
        default="checkpoints/dune_vitbase14_448_paper.pth",
        help="DUNE checkpoint of the same architecture, providing the training "
        "args, projectors and teacher norms that load_dune_from_checkpoint needs",
    )
    parser.add_argument("--out-dir", help="Defaults to the folder of the checkpoint")
    parser.add_argument(
        "--no-fold-norm",
        action="store_true",
        help="Drop the LayerNorm between encoder and decoder instead of folding it",
    )
    args = parser.parse_args()

    ckpt_path = pathlib.Path(args.checkpoint)
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    print(f"{ckpt_path}: format {ckpt.get('format')}, DUNE {ckpt.get('dune_backbone_name')}")

    # Encoder: the template with its encoder replaced
    encoder = split(sd, "dune_backbone.")
    if not encoder:
        raise ValueError(
            "No dune_backbone.* weights in the checkpoint, the encoder is not included"
        )
    template = torch.load(args.dune_template, map_location="cpu", weights_only=False)
    tsd = template["model"]
    t_encoder = split(tsd, "encoder.")
    if set(encoder) != set(t_encoder):
        raise ValueError(
            f"The encoder does not match {args.dune_template}: missing "
            f"{sorted(set(t_encoder) - set(encoder))[:5]}, unexpected "
            f"{sorted(set(encoder) - set(t_encoder))[:5]}"
        )
    for k, v in encoder.items():
        if v.shape != t_encoder[k].shape:
            raise ValueError(f"encoder.{k}: {tuple(v.shape)} vs {tuple(t_encoder[k].shape)}")
    if all(torch.equal(v, t_encoder[k]) for k, v in encoder.items()):
        print(f"The encoder is identical to the one of {args.dune_template}")
    else:
        print(
            f"[Warning] The encoder differs from {args.dune_template}: its projectors "
            "(used for retrieval, model.realm.base_checkpoint) may not match it"
        )
    dune_sd = {k: v for k, v in tsd.items() if not k.startswith("encoder.")}
    dune_sd.update({f"encoder.{k}": v for k, v in encoder.items()})
    encoder_path = out_dir / f"{ckpt_path.stem}_encoder.pth"
    torch.save({"model": dune_sd, "args": template["args"]}, encoder_path)
    print(f"Encoder saved to {encoder_path}")

    # Head
    head = {
        k: v
        for k, v in split(sd, "mast3r.").items()
        if not any(k.startswith(p) for p in UNUSED_MAST3R)
    }
    norm = split(sd, "norm.")
    if norm and not args.no_fold_norm:
        head = fold_norm(head, norm, split(encoder, "norm."))
        print("Encoder-decoder LayerNorm folded into the head")
    elif norm:
        print("[Warning] Encoder-decoder LayerNorm dropped")
    head_path = out_dir / f"{ckpt_path.stem}_head.pth"
    torch.save(
        {
            "model_state_dict": head,
            "head_state_dict": head,
            "head_str": ckpt.get("mast3r_model_str", ""),
        },
        head_path,
    )
    print(f"Head saved to {head_path}")
    print(f"MASt3R model: {ckpt.get('mast3r_model_str')}")
    print(
        "\nIn the config (the head settings in model.realm.head have to match the "
        "MASt3R model above):\n"
        "model:\n  realm:\n"
        f'    dune_checkpoint: "{encoder_path}"\n'
        f'    pretrained_head: "{head_path}"'
    )


if __name__ == "__main__":
    main()
