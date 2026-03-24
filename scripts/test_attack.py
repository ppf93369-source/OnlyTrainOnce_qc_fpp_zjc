import argparse
import torch
import torch.nn as nn
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchattacks import FGSM, PGD


def get_resnet18_cifar10(device: torch.device) -> nn.Module:
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model.to(device)


def load_state_dict_compat(path: str, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def build_attack(name: str, model: nn.Module, eps: float):
    name = name.lower()
    if name == "fgsm":
        return FGSM(model, eps=eps)
    if name == "pgd":
        return PGD(model, eps=eps, alpha=eps / 4, steps=10)
    raise ValueError(f"Unsupported attack: {name}")


def eval_attack_accuracy(model: nn.Module, loader: DataLoader, attack, device: torch.device) -> float:
    correct = 0
    total = 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        adv_inputs = attack(inputs, labels)
        with torch.no_grad():
            outputs = model(adv_inputs)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return correct / max(total, 1)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate model robustness on CIFAR-10 with FGSM/PGD")
    parser.add_argument("--model", required=True, help="Path to model state_dict")
    parser.add_argument("--attack", default="fgsm", choices=["fgsm", "pgd"])
    parser.add_argument("--eps", type=float, default=8 / 255)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", default="./data")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = get_resnet18_cifar10(device)
    model.load_state_dict(load_state_dict_compat(args.model, device))
    model.eval()

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )

    test_set = torchvision.datasets.CIFAR10(
        root=args.data_dir, train=False, download=True, transform=transform
    )
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    attack = build_attack(args.attack, model, args.eps)
    acc = eval_attack_accuracy(model, test_loader, attack, device)
    print(f"attack={args.attack.upper()} eps={args.eps:.6f} accuracy={acc:.4f}")


if __name__ == "__main__":
    main()
