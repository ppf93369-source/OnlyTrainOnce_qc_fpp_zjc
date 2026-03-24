import torch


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