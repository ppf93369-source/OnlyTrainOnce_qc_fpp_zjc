# evaluate_pruned_model.py
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from only_train_once import OTO
import os
import logging
from datetime import datetime
import torchvision.transforms as transforms
import torchvision
import torchvision.models as models
from torch.serialization import add_safe_globals
import builtins

import os

# 配置日志系统
def setup_logger(model_name, args):
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    log_name = f"eval_{args.dataset}_prune-{args.sparsity}.log"
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y/%m/%d %H:%M:%S')
    
    file_handler = logging.FileHandler(log_name)
    file_handler.setFormatter(formatter)
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def iter_limited(loader, max_batches=0):
    if max_batches is None or max_batches <= 0:
        yield from loader
        return
    for idx, batch in enumerate(loader):
        if idx >= max_batches:
            break
        yield batch

def get_resnet18_cifar():
    """定义与训练时完全一致的模型结构"""
    model = models.resnet18(pretrained=False, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model

# 修改数据加载函数
def load_svhn_data(data_dir, batch_size):
    """加载SVHN数据集"""
    # SVHN专用归一化参数
    svhn_mean = [0.4377, 0.4438, 0.4728]
    svhn_std = [0.1980, 0.2010, 0.1970]
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(svhn_mean, svhn_std)
    ])
    
    # 训练集（用于微调）
    train_set = torchvision.datasets.SVHN(
        root=data_dir, split='train',
        download=True, transform=transform
    )
    train_loader = DataLoader(
        train_set, 
        batch_size=batch_size, 
        shuffle=True
    )
    
    # 测试集
    test_set = torchvision.datasets.SVHN(
        root=data_dir, split='test',
        download=True, transform=transform
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False
    )
    
    return train_loader, test_loader

# 修改模型定义（保持与SVHN训练时一致的结构）
def get_resnet18_svhn():
    """定义与SVHN训练一致的模型结构"""
    model = models.resnet18(pretrained=False, num_classes=10)
    # 调整第一层卷积（保持32x32输入适配）
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    # 移除第一个池化层
    model.maxpool = nn.Identity()
    return model

def load_model(model_path, device, args):
    """加载预训练模型"""
    if args.dataset == "cifar-10":
        model = get_resnet18_cifar() # cifar-10
    elif args.dataset == "SVHN":
        model = get_resnet18_svhn()  # SVHN
    else:
        print("dataset error")
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    return model.to(device)

def importance_pruning(model, target_sparsity):
    """基于L1范数的重要性剪枝（替换随机剪枝）"""
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            # 计算卷积核重要性（绝对值求和）
            importance = torch.sum(torch.abs(module.weight.data), dim=(1,2,3))
            num_prune = int(target_sparsity * len(importance))
            
            if num_prune > 0:
                # 找到重要性最低的索引
                _, prune_indices = torch.topk(-importance, num_prune, largest=True)
                
                # 将不重要通道置零
                module.weight.data[prune_indices] = 0.0
    return model

def fine_tune(model, train_loader, epochs=5, device='cuda', max_batches=0):
    """剪枝后微调"""
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        for images, labels in iter_limited(train_loader, max_batches=max_batches):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    return model

def prune_model(args, model, target_sparsity, dummy_input_size=(1,3,32,32), prune_dir='./pruned_models'):
    """结构化剪枝流程"""
    device = next(model.parameters()).device
    
    # 步骤1：重要性剪枝（替代随机剪枝）
    model = importance_pruning(model, target_sparsity=target_sparsity)
    
    # 步骤2：初始化OTO并生成剪枝模型
    dummy_input = torch.rand(dummy_input_size).to(device)
    oto = OTO(model, dummy_input)
    oto.construct_subnet(out_dir=prune_dir)
    
    # 加载剪枝后的压缩模型
    try:
        pruned_model = torch.load(oto.compressed_model_path, map_location=device, weights_only=False)
    except TypeError:
        pruned_model = torch.load(oto.compressed_model_path, map_location=device)

    # 保存剪枝后未微调的模型
    pruned_path = os.path.join(prune_dir, f"pruned_{args.dataset}_{target_sparsity:.2f}_raw.pth")
    torch.save(pruned_model.state_dict(), pruned_path)
    return pruned_model

# ============== 新增对抗攻击方法 ==============
def fgsm_attack(model, images, labels, epsilon, device='cuda'):
    """FGSM攻击"""
    images.requires_grad = True
    outputs = model(images)
    loss = nn.CrossEntropyLoss()(outputs, labels)
    model.zero_grad()
    loss.backward()
    
    perturbed = torch.clamp(images + epsilon * images.grad.sign(), 0, 1)
    return perturbed.detach()

def bim_attack(model, images, labels, epsilon, alpha, iterations, device='cuda'):
    """BIM攻击"""
    perturbed = images.clone().detach()
    for _ in range(iterations):
        perturbed.requires_grad = True
        outputs = model(perturbed)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        model.zero_grad()
        loss.backward()
        
        grad_sign = perturbed.grad.sign()
        perturbed = perturbed.detach() + alpha * grad_sign
        perturbed = torch.min(torch.max(perturbed, images - epsilon), images + epsilon)
        perturbed = torch.clamp(perturbed, 0, 1)
    return perturbed.detach()

def pgd_attack(model, images, labels, epsilon, alpha, iterations, device='cuda'):
    """PGD攻击（带随机初始化）"""
    noise = torch.zeros_like(images).uniform_(-epsilon, epsilon)
    perturbed = torch.clamp(images + noise, 0, 1)
    
    for _ in range(iterations):
        perturbed.requires_grad = True
        outputs = model(perturbed)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        model.zero_grad()
        loss.backward()
        
        grad_sign = perturbed.grad.sign()
        perturbed = perturbed.detach() + alpha * grad_sign
        perturbed = torch.min(torch.max(perturbed, images - epsilon), images + epsilon)
        perturbed = torch.clamp(perturbed, 0, 1)
    return perturbed.detach()

def mim_attack(model, images, labels, epsilon, alpha, iterations, decay, device='cuda'):
    """MIM攻击"""
    perturbed = images.clone().detach()
    momentum = torch.zeros_like(images)
    
    for _ in range(iterations):
        perturbed.requires_grad = True
        outputs = model(perturbed)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        model.zero_grad()
        loss.backward()
        
        grad = perturbed.grad
        momentum = decay * momentum + grad / grad.norm(p=1)
        grad_sign = momentum.sign()
        
        perturbed = perturbed.detach() + alpha * grad_sign
        perturbed = torch.min(torch.max(perturbed, images - epsilon), images + epsilon)
        perturbed = torch.clamp(perturbed, 0, 1)
    return perturbed.detach()

def evaluate_robustness(model, test_loader, attack_config, device='cuda', max_batches=0):
    """多攻击模式评估"""
    model.eval()
    results = {'clean_acc': 0.0}
    
    # 评估干净样本
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in iter_limited(test_loader, max_batches=max_batches):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    results['clean_acc'] = correct / total
    attack_methods = {
        'FGSM': fgsm_attack,
        'BIM': bim_attack,
        'PGD': pgd_attack,
        'MIM': mim_attack
    }
    # 评估对抗样本
    for attack_name, params in attack_config.items():
        correct, total = 0, 0
        attack_method = attack_methods[attack_name]  # 从独立字典获取方法
        
        for images, labels in iter_limited(test_loader, max_batches=max_batches):
            images, labels = images.to(device), labels.to(device)
            perturbed = attack_method(model, images, labels, **params)
            
            with torch.no_grad():
                outputs = model(perturbed)
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
        
        results[attack_name] = {
            'acc': correct / total,
            'params': params.copy()
        }
    
    return results

def main():
    parser = argparse.ArgumentParser(description='结构化剪枝评估')
    parser.add_argument('--model_path', type=str, help='预训练模型路径', default="pretrained/resnet18_SVHN_train_lr0.05_50e.pth")
    parser.add_argument('--data_dir', type=str, default='./data', help='数据集路径')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--prune_dir', type=str, default='./pruned_models')
    parser.add_argument('--sparsity', type=float, default=0.4, help='目标剪枝比例')
    parser.add_argument('--epsilon', type=float, default=8/255, help='对抗攻击强度 (默认:8/255)')
    parser.add_argument('--dataset', default='cifar-10', help='数据集名') # cifar-10 SVHN
    parser.add_argument('--finetune_epochs', type=int, default=5, help='剪枝后微调 epoch')
    parser.add_argument('--attack_iterations', type=int, default=10, help='BIM/PGD/MIM 迭代步数')
    parser.add_argument('--max_train_batches', type=int, default=0, help='每个微调 epoch 最多训练 batch 数，0 表示不限制')
    parser.add_argument('--max_test_batches', type=int, default=0, help='评估时最多使用的测试 batch 数，0 表示不限制')
    args = parser.parse_args()

    # 安全加载设置
    add_safe_globals([models.resnet.ResNet, builtins.set])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = setup_logger(os.path.basename(args.model_path).split('.')[0], args)

    # 加载数据（添加训练集用于微调）
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    if args.dataset == "cifar-10":
        logger.info("Loading cifar-10 dataset...")
        # cifar-10
        testset = torchvision.datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=transform)
        test_loader = DataLoader(testset, batch_size=args.batch_size, shuffle=False)
        # 训练集（用于微调）
        trainset = torchvision.datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=transform)
        train_loader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
    elif args.dataset == "SVHN":
        # 新SVHN代码：
        logger.info("Loading SVHN dataset...")
        train_loader, test_loader = load_svhn_data(
            args.data_dir, 
            args.batch_size
        )
    else:
        logger.info("dataset error")

    # 加载原始模型
    logger.info(f"Loading model: {args.model_path}")
    original_model = load_model(args.model_path, device, args)

    
    attack_config = {
        'FGSM': {'epsilon': args.epsilon},
        'BIM': {'epsilon': args.epsilon, 'alpha': args.epsilon/10, 'iterations': args.attack_iterations},
        'PGD': {'epsilon': args.epsilon, 'alpha': args.epsilon/10, 'iterations': args.attack_iterations},
        'MIM': {'epsilon': args.epsilon, 'alpha': args.epsilon/10, 'iterations': args.attack_iterations, 'decay': 1.0}
    }
    
    # 阶段1：评估原始模型
    logger.info("=== Phase 1: Evaluating Original Model ===")
    orig_results = evaluate_robustness(
        original_model,
        test_loader,
        attack_config,
        device,
        max_batches=args.max_test_batches,
    )
    logger.info(f"[Original] Clean Accuracy: {orig_results['clean_acc']:.4f}")
    for attack_name in attack_config:
        logger.info(f"{attack_name} Accuracy: {orig_results[attack_name]['acc']:.4f}")
    
    # 剪枝流程
    logger.info("\n=== Phase 2: Pruning Model ===")
    logger.info(f"Pruning with sparsity {args.sparsity:.1%}...")
    pruned_model = prune_model(
        args,
        original_model,
        dummy_input_size=(1,3,32,32),
        prune_dir=args.prune_dir,
        target_sparsity=args.sparsity
    )
    

    # 阶段2评估：剪枝后未微调的模型
    logger.info("Evaluating pruned model (before fine-tuning)...")
    pruned_before_finetune = evaluate_robustness(
        pruned_model,
        test_loader,
        attack_config,
        device,
        max_batches=args.max_test_batches,
    )
    logger.info(f"[Pruned] Clean Accuracy: {pruned_before_finetune['clean_acc']:.4f}")
    for attack_name in attack_config:
        logger.info(f"{attack_name} Accuracy: {pruned_before_finetune[attack_name]['acc']:.4f}")
    
     # 阶段3：微调剪枝模型
    logger.info("\n=== Phase 3: Fine-tuning Pruned Model ===")
    logger.info("Fine-tuning pruned model...")
    finetuned_model = fine_tune(
        pruned_model,
        train_loader,
        epochs=args.finetune_epochs,
        device=device,
        max_batches=args.max_train_batches,
    )

    # 保存微调后的模型
    finetuned_path = os.path.join(
        args.prune_dir,
        f"pruned_{args.dataset}_{args.sparsity:.2f}_finetuned.pth"
    )

    # 确保目录存在
    os.makedirs(args.prune_dir, exist_ok=True)
    torch.save(finetuned_model.state_dict(), finetuned_path)
    logger.info(f"==Saved finetuned model==: {finetuned_path}")

    # 阶段3评估：微调后的模型
    logger.info("Evaluating fine-tuned model...")
    finetuned_results = evaluate_robustness(
        finetuned_model,
        test_loader,
        attack_config,
        device,
        max_batches=args.max_test_batches,
    )
    logger.info(f"[Fine-tuned] Clean Accuracy: {finetuned_results['clean_acc']:.4f}")
    for attack_name in attack_config:
        logger.info(f"{attack_name} Accuracy: {finetuned_results[attack_name]['acc']:.4f}")
    
    # ============== 结果格式化输出 ==============
    def format_results(results):
        msg = f"Clean Acc: {results['clean_acc']:.4f}\n"
        for attack in attack_config.keys():
            acc = results[attack]['acc']
            params = ', '.join([f"{k}={v}" for k, v in results[attack]['params'].items() if k != 'method'])
            msg += f"{attack} ({params}) Acc: {acc:.4f}\n"
        return msg
    
    logger.info("\n=== Original Model ===")
    logger.info(format_results(orig_results))
    
    logger.info("\n=== Pruned Model (Before Finetuning) ===")
    logger.info(format_results(pruned_before_finetune))
    
    logger.info("\n=== Pruned Model (After Finetuning) ===")
    logger.info(format_results(finetuned_results))

if __name__ == "__main__":
    main()
