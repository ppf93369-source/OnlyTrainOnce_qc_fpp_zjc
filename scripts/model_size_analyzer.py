
# model_size_analyzer.py
import os
import torch
import torch.nn as nn
import argparse
import logging
from datetime import datetime
import torchvision.models as models

def setup_logger(args):
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    log_name = f"model_comparison_{args.dataset}_prune-{args.sparsity}.log"
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y/%m/%d %H:%M:%S')
    
    file_handler = logging.FileHandler(log_name, encoding='utf-8')
    file_handler.setFormatter(formatter)
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

def get_model_size(model_path):
    """获取模型文件物理大小（MB）"""
    return os.path.getsize(model_path) / (1024 * 1024)

def count_parameters(model):
    """统计模型总参数量（百万级）"""
    return sum(p.numel() for p in model.parameters()) / 1e6

def count_nonzero_parameters(model):
    """统计非零参数量（百万级）"""
    return sum((p != 0).sum().item() for p in model.parameters()) / 1e6

def get_resnet18_model():
    """定义标准ResNet-18结构（与训练时一致）"""
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model

def analyze_single_model(model_path):
    """分析单个模型"""
    try:
        model = get_resnet18_model()
        try:
            state_dict = torch.load(model_path, weights_only=True)
        except TypeError:
            state_dict = torch.load(model_path)
        model.load_state_dict(state_dict)
        
        return {
            'size_mb': get_model_size(model_path),
            'total_params': count_parameters(model),
            'nonzero_params': count_nonzero_parameters(model)
        }
    except Exception as e:
        logging.error(f"分析模型 {model_path} 失败: {str(e)}")
        return None

def compare_three_models(original_path, pruned_path, finetuned_path):
    """对比三个模型"""
    logger = logging.getLogger(__name__)
    
    # 分析三个模型
    models_info = [
        ('原始模型', original_path),
        ('剪枝模型', pruned_path),
        ('微调模型', finetuned_path)
    ]
    
    results = {}
    for name, path in models_info:
        logger.info(f"[{name}] 正在分析: {path}")
        results[name] = analyze_single_model(path)
        if not results[name]:
            return

    # 计算对比指标
    orig = results['原始模型']
    pruned = results['剪枝模型']
    finetuned = results['微调模型']
    
    # 压缩率计算
    size_reduction_pruned = 1 - pruned['size_mb'] / orig['size_mb']
    size_reduction_ft = 1 - finetuned['size_mb'] / orig['size_mb']
    
    # 稀疏率计算
    sparsity_pruned = 1 - pruned['nonzero_params'] / orig['nonzero_params']
    sparsity_ft = 1 - finetuned['nonzero_params'] / orig['nonzero_params']

    # 生成对比表格
    logger.info("\n=== 模型对比分析结果 ===")
    header = f"{'指标':<15} | {'原始模型':^12} | {'剪枝模型':^12} | {'微调模型':^12} | {'剪枝→微调变化':^10}"
    separator = '-' * 80
    logger.info(header)
    logger.info(separator)
    
    # 文件大小
    size_line = (
        f"{'文件大小(MB)':<15} | "
        f"{orig['size_mb']:>10.2f} | "
        f"{pruned['size_mb']:>10.2f} ({size_reduction_pruned:.1%}) | "
        f"{finetuned['size_mb']:>10.2f} ({size_reduction_ft:.1%}) | "
        f"{(finetuned['size_mb']-pruned['size_mb']):+.2f}"
    )
    logger.info(size_line)
    
    # 参数量
    params_line = (
        f"{'总参数量(M)':<15} | "
        f"{orig['total_params']:>10.2f} | "
        f"{pruned['total_params']:>10.2f} | "
        f"{finetuned['total_params']:>10.2f} | "
        f"{'—':^10}"
    )
    logger.info(params_line)
    
    # 非零参数量
    nz_params_line = (
        f"{'非零参数量(M)':<15} | "
        f"{orig['nonzero_params']:>10.2f} | "
        f"{pruned['nonzero_params']:>10.2f} ({sparsity_pruned:.1%}) | "
        f"{finetuned['nonzero_params']:>10.2f} ({sparsity_ft:.1%}) | "
        f"{(finetuned['nonzero_params']-pruned['nonzero_params']):+.2f}"
    )
    logger.info(nz_params_line)



if __name__ == "__main__":

    # 配置参数解析
    parser = argparse.ArgumentParser(description='三模型对比分析工具')
    parser.add_argument('--original', type=str, required=True, help='原始模型路径')
    parser.add_argument('--pruned', type=str, required=True, help='剪枝模型路径')
    parser.add_argument('--finetuned', type=str, required=True, help='微调模型路径')
    
    parser.add_argument('--dataset', type=str, help='dataset', default="cifar-10") # cifar-10  SVHN
    parser.add_argument('--sparsity', type=str, help='sparsity', default="0.5")
    args = parser.parse_args()
    # 初始化日志系统
    logger = setup_logger(args)
    
    # 解析参数
    args = parser.parse_args()
    
    # 执行对比分析
    compare_three_models(
        original_path=args.original,
        pruned_path=args.pruned,
        finetuned_path=args.finetuned
    )
