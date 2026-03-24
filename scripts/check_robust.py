
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from only_train_once import OTO
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import torch
import torchvision.models as models
import os
import logging
from datetime import datetime
import sys
import torch.nn as nn
from torch import optim
from torch.nn import CrossEntropyLoss

class PrintRedirector:
    def __init__(self, logger, level=logging.INFO):
        self.logger = logger
        self.level = level
        self.buffer = []
        self.original_stdout = sys.__stdout__  # 保存原始标准输出

    def write(self, message):
        if message.strip():  # 过滤空行
            self.buffer.append(message.rstrip())
            # 同时写入原始标准输出（确保子进程能捕获）
            self.original_stdout.write(message)  # 注意保留原始消息格式
            
    def flush(self):
        if self.buffer:
            full_message = '\n'.join(self.buffer)
            self.logger.log(self.level, full_message)
            self.buffer = []
        self.original_stdout.flush()  # 确保原始输出的缓冲被刷新


def setup_logger(args, enable_redirect=True):
    # 创建日志对象
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    # 生成参数化日志文件名（含学习率和时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_name = f"logger/train_{args.dataset}_lr{args.lr}_{timestamp}.log"

    # 统一时间格式
    log_format = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y/%m/%d %H:%M:%S'
    )

    # 文件处理器（带参数化文件名）
    file_handler = logging.FileHandler(log_name)
    file_handler.setFormatter(log_format)

    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_format)

    # 添加处理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    if enable_redirect:
        sys.stdout = PrintRedirector(logger, logging.INFO)
        sys.stderr = PrintRedirector(logger, logging.ERROR)

    # 添加自动刷新钩子
    import atexit
    atexit.register(sys.stdout.flush)
    atexit.register(sys.stderr.flush)

    # 记录启动参数
    logger.info("======== train args ========")
    for arg in vars(args):
        logger.info(f"{arg:15}: {getattr(args, arg)}")

    return logger

def load_cifar10_data(args):
    # 更新后的transform
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465), 
            (0.2023, 0.1994, 0.2010)
        )
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2023, 0.1994, 0.2010)
        )
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root=args.data_dir, train=True, 
        download=False, transform=transform_train)
    
    test_dataset = torchvision.datasets.CIFAR10(
        root=args.data_dir, train=False,
        download=False, transform=transform_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,  # 使用参数中的batch_size
        shuffle=True,
        num_workers=args.num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    return train_loader, test_loader

def load_svhn_data(args):
    # 数据增强与归一化（使用SVHN统计参数）
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4377, 0.4438, 0.4728], 
            std=[0.1980, 0.2010, 0.1970]
        )
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4377, 0.4438, 0.4728],
            std=[0.1980, 0.2010, 0.1970]
        )
    ])

    # 加载SVHN数据集
    train_dataset = torchvision.datasets.SVHN(
        root=args.data_dir, split='train', 
        download=True, transform=transform_train)
    
    test_dataset = torchvision.datasets.SVHN(
        root=args.data_dir, split='test',
        download=True, transform=transform_test)

    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    return train_loader, test_loader

def get_resnet18_cifar():
    model = models.resnet18(pretrained=False, num_classes=10)
    # 调整第一层卷积
    model.conv1 = nn.Conv2d(
        3, 64, kernel_size=3, 
        stride=1, padding=1, bias=False
    )
    # 移除第一个最大池化层
    model.maxpool = nn.Identity()
    return model

def init_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

def calculate_metrics(y_true, y_pred, average='macro'):
    # 计算准确率
    accuracy = accuracy_score(y_true, y_pred)
    # 计算精确率
    precision = precision_score(y_true, y_pred, average=average)
    # 计算召回率
    recall = recall_score(y_true, y_pred, average=average)
    # 计算F1分数
    f1 = f1_score(y_true, y_pred, average=average)
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm
    }

def fgsm_attack(model, images, labels, epsilon=0.01, device='cuda'):
    # 将模型设置为评估模式
    model.eval()

    # 将图像和标签移动到设备上
    images = images.to(device)
    labels = labels.to(device)

    # 确保图像需要梯度
    images.requires_grad = True

    # 前向传播
    outputs = model(images)
    # 计算损失
    loss = torch.nn.CrossEntropyLoss()(outputs, labels)
    # 反向传播
    model.zero_grad()
    loss.backward()

    # 收集数据梯度
    data_grad = images.grad.data
    # 通过梯度符号创建对抗样本
    perturbed_images = images + epsilon * data_grad.sign()
    # 将对抗样本限制在有效范围内
    perturbed_images = torch.clamp(perturbed_images, 0, 1)

    return perturbed_images

def evaluate_robustness(model, test_loader, epsilon=0.01, device='cuda'):
    model.to(device)
    model.eval()

    correct = 0
    total = 0
    y_true = []
    y_pred = []

    # 暂停梯度传播
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            # 正常测试
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    # 计算正常情况下的指标
    normal_metrics = calculate_metrics(y_true, y_pred)

    # 对抗测试
    y_true_adv = []
    y_pred_adv = []
    correct_adv = 0

    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        # 生成对抗样本
        perturbed_images = fgsm_attack(model, images, labels, epsilon=epsilon)

        # 测试对抗样本
        outputs = model(perturbed_images)
        _, predicted = torch.max(outputs.data, 1)

        correct_adv += (predicted == labels).sum().item()
        y_true_adv.extend(labels.cpu().numpy())
        y_pred_adv.extend(predicted.cpu().numpy())

    # 计算对抗情况下的指标
    adv_metrics = calculate_metrics(y_true_adv, y_pred_adv)

    return {
        'normal': normal_metrics,
        'adversarial': adv_metrics,
        'epsilon': epsilon
    }

def train_model(model, train_loader, test_loader, args, device='cuda'):
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay
    )
    # 改进学习率调度
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, 
        # milestones=[100, 150], 
        milestones= args.milestones,
        gamma=0.1
    )
    criterion = CrossEntropyLoss()
    
    # 训练日志记录
    writer = SummaryWriter()

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0

        # 训练阶段
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            # 每100个batch记录一次
            if i % 100 == 99:
                writer.add_scalar('training_loss', running_loss / 100, epoch * len(train_loader) + i)
                running_loss = 0.0

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_acc = correct / total
        writer.add_scalar('val_accuracy', val_acc, epoch)
        print(f'Epoch [{epoch + 1}/{args.epochs}], Val Acc: {val_acc:.4f}')

        scheduler.step()

    # sys.stdout = original_stdout
    writer.close()
    # 动态生成模型文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"resnet18_{args.dataset}_train_lr{args.lr}_{timestamp}.pth"
    save_path = os.path.join("pretrained", model_name)

    # 确保目录存在
    os.makedirs("pretrained", exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"==Saved==: {save_path}")
    return model

import argparse
def parse_args():
    parser = argparse.ArgumentParser(description='模型训练与剪枝参数设置')

    # 训练参数
    parser.add_argument('--lr', type=float, default=0.1)    # cifar-10 -0.1 SVHN - 0.05
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--num_workers', type=int, default=0)

    # 对抗训练参数组
    adv_group = parser.add_argument_group('对抗训练参数')
    adv_group.add_argument('--epsilon', type=float, default=8/255,
                           help='FGSM攻击强度 (默认: 0.01)')

    parser.add_argument('--log_dir', default='./logs', help='日志文件目录')
    parser.add_argument('--model_prefix', default='model', help='模型名前缀')
    parser.add_argument('--dataset', default='SVHN', help='数据集名') # cifar10 SVHN
    parser.add_argument('--milestones', default='80,120', help='训练周期') # cifar-10 [100,150] SVHN [80,120]

    args = parser.parse_args()
    if isinstance(args.milestones, str):
        milestones_text = args.milestones.strip().strip('[]')
        args.milestones = [int(m.strip()) for m in milestones_text.split(',') if m.strip()]

    dataset_text = args.dataset.strip().lower()
    if dataset_text in {"cifar10", "cifar-10"}:
        args.dataset = "cifar10"
    elif dataset_text == "svhn":
        args.dataset = "SVHN"
    else:
        raise ValueError("Unsupported dataset. Use one of: cifar10, cifar-10, SVHN")

    return args

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = parse_args()  # 解析命令行参数
    logger = setup_logger(args, enable_redirect=False)
    args.data_dir = 'data'


    # 加载数据
    if args.dataset == "cifar10":
        train_loader, test_loader = load_cifar10_data(args)
    elif args.dataset == "SVHN":
        train_loader, test_loader = load_svhn_data(args)

    model = get_resnet18_cifar()
    model.apply(init_weights)
    model.fc = torch.nn.Linear(model.fc.in_features, 10)  # 修改最后一层

    # 训练模型（传递args参数）
    trained_model = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        args=args
    )

    # 鲁棒性评估（使用参数中的epsilon）
    original_robustness = evaluate_robustness(
        trained_model,
        test_loader,
        epsilon=args.epsilon
    )

    # 记录最终性能
    logger.info("\n======== model accuracy eval ========")
    logger.info("original model robust:")
    logger.info(f"normal accuracy: {original_robustness['normal']['accuracy']:.4f}")
    logger.info(f"adversival accuracy: {original_robustness['adversarial']['accuracy']:.4f}")


if __name__ == "__main__":
    main()
