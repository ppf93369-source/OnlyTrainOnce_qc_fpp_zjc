import subprocess
import sys
from datetime import datetime
import os

# 配置区（按需修改）
# SCRIPT_PATH = "C:/Users/86138/Desktop/大创 (2)/only_train_once-main/scripts/prune_robust.py"
# SCRIPT_PATH = "C:/Users/86138/Desktop/大创 (2)/only_train_once-main/scripts/model_size_analyzer.py"
SCRIPT_PATH = os.path.join("scripts", "prune_robust.py")
LOG_DIR = "./logger/train"  # 日志文件输出目录
PARAM_SETS = [
    # ["--original", "pretrained/resnet18_train_lr0.1.pth", "--pruned", "pruned_models\cifar-10\pruned_cifar-10_0.10_raw.pth", "--finetuned", "pruned_models/cifar-10/pruned_cifar-10_0.10_finetuned.pth", "--dataset", "cifar-10", "--sparsity", "0.1"],
    # ["--original", "pretrained/resnet18_train_lr0.1.pth", "--pruned", "pruned_models/cifar-10/pruned_cifar-10_0.20_raw.pth", "--finetuned", "pruned_models\cifar-10\pruned_cifar-10_0.20_finetuned.pth", "--dataset", "cifar-10", "--sparsity", "0.2"],
    # ["--original", "pretrained/resnet18_train_lr0.1.pth", "--pruned", "pruned_models/cifar-10/pruned_cifar-10_0.30_raw.pth", "--finetuned", "pruned_models\cifar-10\pruned_cifar-10_0.30_finetuned.pth", "--dataset", "cifar-10", "--sparsity", "0.3"],
    # ["--original", "pretrained/resnet18_train_lr0.1.pth", "--pruned", "pruned_models/cifar-10/pruned_cifar-10_0.40_raw.pth", "--finetuned", "pruned_models\cifar-10\pruned_cifar-10_0.40_finetuned.pth", "--dataset", "cifar-10", "--sparsity", "0.4"],
    # ["--original", "pretrained/resnet18_train_lr0.1.pth", "--pruned", "pruned_models/cifar-10/pruned_cifar-10_0.50_raw.pth", "--finetuned", "pruned_models\cifar-10\pruned_cifar-10_0.50_finetuned.pth", "--dataset", "cifar-10", "--sparsity", "0.5"],
    # ["--original", "pretrained/resnet18_train_lr0.1.pth", "--pruned", "pruned_models/cifar-10/pruned_cifar-10_0.60_raw.pth", "--finetuned", "pruned_models\cifar-10\pruned_cifar-10_0.60_finetuned.pth", "--dataset", "cifar-10", "--sparsity", "0.6"],
    # ["--original", "pretrained/resnet18_train_lr0.1.pth", "--pruned", "pruned_models/cifar-10/pruned_cifar-10_0.70_raw.pth", "--finetuned", "pruned_models\cifar-10\pruned_cifar-10_0.70_finetuned.pth", "--dataset", "cifar-10", "--sparsity", "0.7"],
    # ["--original", "pretrained/resnet18_train_lr0.1.pth", "--pruned", "pruned_models/cifar-10/pruned_cifar-10_0.80_raw.pth", "--finetuned", "pruned_models\cifar-10\pruned_cifar-10_0.80_finetuned.pth", "--dataset", "cifar-10", "--sparsity", "0.8"],
    # ["--original", "pretrained/resnet18_train_lr0.1.pth", "--pruned", "pruned_models/cifar-10/pruned_cifar-10_0.90_raw.pth", "--finetuned", "pruned_models\cifar-10\pruned_cifar-10_0.90_finetuned.pth", "--dataset", "cifar-10", "--sparsity", "0.9"],


    # ["--original", "pretrained/resnet18_SVHN_train_lr0.05_50e.pth", "--pruned", "pruned_models\SVHN\pruned_SVHN_0.10_raw.pth", "--finetuned", "pruned_models\SVHN\pruned_SVHN_0.10_finetuned.pth", "--dataset", "SVHN", "--sparsity", "0.1"],
    # ["--original", "pretrained/resnet18_SVHN_train_lr0.05_50e.pth", "--pruned", "pruned_models\SVHN\pruned_SVHN_0.20_raw.pth", "--finetuned", "pruned_models\SVHN\pruned_SVHN_0.20_finetuned.pth", "--dataset", "SVHN", "--sparsity", "0.2"],
    # ["--original", "pretrained/resnet18_SVHN_train_lr0.05_50e.pth", "--pruned", "pruned_models\SVHN\pruned_SVHN_0.30_raw.pth", "--finetuned", "pruned_models\SVHN\pruned_SVHN_0.30_finetuned.pth", "--dataset", "SVHN", "--sparsity", "0.3"],
    # ["--original", "pretrained/resnet18_SVHN_train_lr0.05_50e.pth", "--pruned", "pruned_models\SVHN\pruned_SVHN_0.40_raw.pth", "--finetuned", "pruned_models\SVHN\pruned_SVHN_0.40_finetuned.pth", "--dataset", "SVHN", "--sparsity", "0.4"],
    # ["--original", "pretrained/resnet18_SVHN_train_lr0.05_50e.pth", "--pruned", "pruned_models\SVHN\pruned_SVHN_0.50_raw.pth", "--finetuned", "pruned_models\SVHN\pruned_SVHN_0.50_finetuned.pth", "--dataset", "SVHN", "--sparsity", "0.5"],
    # ["--original", "pretrained/resnet18_SVHN_train_lr0.05_50e.pth", "--pruned", "pruned_models\SVHN\pruned_SVHN_0.60_raw.pth", "--finetuned", "pruned_models\SVHN\pruned_SVHN_0.60_finetuned.pth", "--dataset", "SVHN", "--sparsity", "0.6"],
    # ["--original", "pretrained/resnet18_SVHN_train_lr0.05_50e.pth", "--pruned", "pruned_models\SVHN\pruned_SVHN_0.70_raw.pth", "--finetuned", "pruned_models\SVHN\pruned_SVHN_0.70_finetuned.pth", "--dataset", "SVHN", "--sparsity", "0.7"],
    # ["--original", "pretrained/resnet18_SVHN_train_lr0.05_50e.pth", "--pruned", "pruned_models\SVHN\pruned_SVHN_0.80_raw.pth", "--finetuned", "pruned_models\SVHN\pruned_SVHN_0.80_finetuned.pth", "--dataset", "SVHN", "--sparsity", "0.8"],
    # ["--original", "pretrained/resnet18_SVHN_train_lr0.05_50e.pth", "--pruned", "pruned_models\SVHN\pruned_SVHN_0.90_raw.pth", "--finetuned", "pruned_models\SVHN\pruned_SVHN_0.90_finetuned.pth", "--dataset", "SVHN", "--sparsity", "0.9"],

    # ["--sparsity", "0.1", "--dataset", "cifar-10", '--model_path', "pretrained/resnet18_train_lr0.1.pth"],
    # ["--sparsity", "0.2", "--dataset", "cifar-10", '--model_path', "pretrained/resnet18_train_lr0.1.pth"],
    # ["--sparsity", "0.3", "--dataset", "cifar-10", '--model_path', "pretrained/resnet18_train_lr0.1.pth"],
    ["--sparsity", "0.4", "--dataset", "cifar-10", '--model_path', "pretrained/resnet18_train_lr0.1.pth"],
    # ["--sparsity", "0.5", "--dataset", "cifar-10", '--model_path', "pretrained/resnet18_train_lr0.1.pth"],
    # ["--sparsity", "0.6", "--dataset", "cifar-10", '--model_path', "pretrained/resnet18_train_lr0.1.pth"],
    # ["--sparsity", "0.7", "--dataset", "cifar-10", '--model_path', "pretrained/resnet18_train_lr0.1.pth"],
    # ["--sparsity", "0.8", "--dataset", "cifar-10", '--model_path', "pretrained/resnet18_train_lr0.1.pth"],
    # ["--sparsity", "0.9", "--dataset", "cifar-10", '--model_path', "pretrained/resnet18_train_lr0.1.pth"],

    # ["--sparsity", "0.1", "--dataset", "SVHN"],
    # ["--sparsity", "0.2", "--dataset", "SVHN"],
    # ["--sparsity", "0.3", "--dataset", "SVHN"],
    # ["--sparsity", "0.4", "--dataset", "SVHN"],
    # ["--sparsity", "0.5", "--dataset", "SVHN"],
    # ["--sparsity", "0.6", "--dataset", "SVHN"],
    # ["--sparsity", "0.7", "--dataset", "SVHN"],
    # ["--sparsity", "0.8", "--dataset", "SVHN"],
    # ["--sparsity", "0.9", "--dataset", "SVHN"]
    
]

def run_experiment(args):
    # 提取 lr 和 dataset
    lr_value = None
    dataset_value = None
    gamma = None
    
    # 遍历 args 找到 --lr 和 --dataset 的值
    for i in range(len(args)):
        if args[i] == "--lr" and i + 1 < len(args):
            lr_value = args[i + 1]
        # if args[i] == "--dataset" and i + 1 < len(args):
        #     dataset_value = args[i + 1]
        # if args[i] == "--epsilon" and i + 1 < len(args):
        #     gamma = args[i + 1]
    if lr_value is None or dataset_value is None:
        lr_value = 0.0
        dataset_value = "none"
        gamma = "0.00"

    file_path = f"r18_train_lr-{lr_value}.txt"
    cmd = [sys.executable, SCRIPT_PATH] + args
    
    try:
        with open(file_path, 'w') as f:
            subprocess.run(
                cmd,
                # stdout=f,
                # stderr=subprocess.STDOUT,
                text=True,
                check=True
            )
        print(f"[SUCCESS] 参数组合 {args} \n日志文件 => {file_path}")
    except subprocess.CalledProcessError as e:
        print(f"[FAILED] 错误码 {e.returncode} \n日志文件 => {file_path}")

if __name__ == "__main__":
    for param_set in PARAM_SETS:
        run_experiment(param_set)
