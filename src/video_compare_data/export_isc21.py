"""Export the upstream ISC21 v107 checkpoint to the service's TorchScript format."""
from __future__ import annotations

from argparse import ArgumentParser, Namespace
from pathlib import Path


def export(checkpoint_path: Path, output: Path) -> None:
    import timm
    import torch
    from torch import nn
    from torch.nn.functional import normalize

    class Descriptor(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model("tf_efficientnetv2_m.in21k_ft_in1k", features_only=True, pretrained=False)
            self.fc = nn.Linear(self.backbone.feature_info.channels()[-1], 256, bias=False)
            self.bn = nn.BatchNorm1d(256)

        def forward(self, pixels):
            pooled = self.backbone(pixels)[-1].clamp_min(1e-6).mean(dim=(-2, -1))
            return normalize(self.bn(self.fc(pooled)))

    with torch.serialization.safe_globals([Namespace]):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["arch"] != "tf_efficientnetv2_m_in21ft1k" or checkpoint["args"].input_size != 512:
        raise ValueError("Expected the upstream ISC21 v107 EfficientNetV2-M checkpoint at 512 pixels")
    model = Descriptor().eval()
    model.load_state_dict({key.removeprefix("module."): value for key, value in checkpoint["state_dict"].items()})
    example = torch.zeros((1, 3, 512, 512), dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(model, example, check_trace=False)
        batch = torch.cat((example, torch.ones_like(example)))
        torch.testing.assert_close(traced(batch), model(batch), atol=1e-5, rtol=1e-5)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    try:
        torch.jit.save(traced, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
