import argparse
import os

import torch
import torch.nn as nn
import torchvision.models as models

from only_train_once import OTO


def build_resnet18_cifar10(device: torch.device) -> nn.Module:
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model.to(device)


def parse_args():
    parser = argparse.ArgumentParser(description="GPU smoke test for only_train_once")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--run-oto", action="store_true", help="Also run OTO prune/compress smoke flow")
    parser.add_argument("--sparsity", type=float, default=0.1, help="Random zero-group sparsity for OTO smoke flow")
    parser.add_argument("--out-dir", default="./artifacts/smoke")
    return parser.parse_args()


def run_train_step(model: nn.Module, device: torch.device, batch_size: int) -> float:
    model.train()
    inputs = torch.randn(batch_size, 3, 32, 32, device=device)
    labels = torch.randint(0, 10, (batch_size,), device=device)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    optimizer.zero_grad(set_to_none=True)
    outputs = model(inputs)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    return float(loss.item())


def run_oto_step(model: nn.Module, device: torch.device, out_dir: str, sparsity: float) -> str:
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    dummy_input = torch.randn(1, 3, 32, 32, device=device)

    oto = OTO(model, dummy_input)
    oto.random_set_zero_groups(target_group_sparsity=sparsity)
    oto.construct_subnet(out_dir=out_dir, save_full_group_sparse_model=False)

    if not oto.compressed_model_path or not os.path.exists(oto.compressed_model_path):
        raise RuntimeError("OTO did not generate a compressed model file.")

    try:
        compressed_model = torch.load(oto.compressed_model_path, map_location=device, weights_only=False)
    except TypeError:
        compressed_model = torch.load(oto.compressed_model_path, map_location=device)

    compressed_model.eval()
    with torch.no_grad():
        _ = compressed_model(dummy_input)

    return oto.compressed_model_path


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type != "cuda":
        raise RuntimeError("CUDA is not available. This smoke test requires GPU.")

    print(f"[smoke] torch={torch.__version__} cuda={torch.version.cuda}")
    print(f"[smoke] gpu={torch.cuda.get_device_name(0)}")

    model = build_resnet18_cifar10(device)
    loss = run_train_step(model, device, args.batch_size)
    print(f"[smoke] one-step train loss={loss:.6f}")

    if args.run_oto:
        compressed_path = run_oto_step(model, device, args.out_dir, args.sparsity)
        print(f"[smoke] oto compressed model={compressed_path}")

    print("[smoke] success")


if __name__ == "__main__":
    main()
