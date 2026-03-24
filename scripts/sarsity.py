import matplotlib.pyplot as plt
import numpy as np

# 设置数据
datasets = [
    {
        "name": "CIFAR-10",
        "sparsity": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        "No_Zero": [0.048, 0.111, 0.189, 0.274, 0.371, 0.475, 0.589, 0.707, 0.832],
        # Prune
        "HR@10": [0.9440, 0.9161, 0.8181, 0.4111, 0.1001, 0.1001, 0.1001, 0.1001, 0.1001],
        "Robust HR@10":[0.4481, 0.3801, 0.2928, 0.1588, 0.1000, 0.1000, 0.1000, 0.1000, 0.1000],

        # FT
        "FT_Acc":[0.9483, 0.9472, 0.9439, 0.9399, 0.9346, 0.9262, 0.9117, 0.8751, 0.7930],
        "FT_Robust":[0.4802, 0.4825, 0.4861, 0.4923, 0.4629, 0.4473, 0.4081, 0.3724, 0.2935],

        # Pure
        "Acc":[0.9518, 0.9518, 0.9518, 0.9518, 0.9518, 0.9518, 0.9518, 0.9518, 0.9518],
        "Robust_Acc":[0.4765, 0.4765, 0.4765, 0.4765, 0.4765, 0.4765, 0.4765, 0.4765, 0.4765]
    },
    {
        "name": "SVHN",
        "sparsity": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        "No_Zero": [0.048, 0.111, 0.189, 0.274, 0.371, 0.475, 0.589, 0.707, 0.832],
        "HR@10": [0.9477, 0.9059, 0.6404, 0.2071, 0.1959, 0.1959, 0.1959, 0.1959, 0.1959],
        "Robust HR@10":[0.5988, 0.5179, 0.3522, 0.1963, 0.1959, 0.1959, 0.1959, 0.1959, 0.1959],

        # Pure
        "Acc":[0.9512, 0.9512, 0.9512, 0.9512, 0.9512, 0.9512, 0.9512, 0.9512, 0.9512],
        "Robust_Acc":[0.6112, 0.6112, 0.6112, 0.6112, 0.6112, 0.6112, 0.6112, 0.6112, 0.6112],

        # FT
        "FT_Acc":[0.9686, 0.9671, 0.9668, 0.9660, 0.9644, 0.9613, 0.9627, 0.9537, 0.9425],
        "FT_Robust":[0.6768, 0.6785, 0.6797, 0.6890, 0.6890, 0.6608, 0.6703, 0.6618, 0.6234]
    },
]

# 设置图形
# plt.style.use('seaborn-v0_8-whitegrid')
plt.style.use('seaborn-whitegrid')  # 替换为正确的样式名称
fig, axes = plt.subplots(1, 2, figsize=(20, 5))

# 设置颜色
colors = {
    "HR@10": "#4370B4",
    "FT_Acc": "#4370B4",
    "Robust HR@10": "#549F9A",
    "FT_Robust": "#549F9A"
}

# 绘制每个数据集的堆叠柱状图
for i, dataset in enumerate(datasets):
    ax = axes[i]
    
    # 设置x轴位置
    # x = np.arange(len(dataset["sparsity"]))
    x = np.arange(len(dataset["No_Zero"]))
    
    # 绘制堆叠柱状图
    # ax.bar(x, dataset["Robust HR@10"], width=0.6, label='Robust HR@10', color=colors["Robust HR@10"])
    # ax.bar(x, dataset["HR@10"], width=0.6, label='HR@10', color=colors["HR@10"])
    # ax.bar(x, dataset["FT_Acc"], width=0.6, label='FT_Acc', color=colors["FT_Acc"])
    ax.bar(x, dataset["FT_Robust"], width=0.6, label='FT_Robust', color=colors["FT_Robust"])
    
    # 设置标题和标签
    ax.set_title(dataset["name"], fontsize=12, fontfamily='sans-serif')
    # ax.set_xlabel('sparsity', fontsize=10, fontfamily='sans-serif')
    ax.set_xlabel('No_Zero', fontsize=10, fontfamily='sans-serif')
    # ax.set_ylabel('HR@10', fontsize=10, fontfamily='sans-serif')
    
    # 设置x轴刻度
    ax.set_xticks(x)
    # ax.set_xticklabels([str(lr) for lr in dataset["sparsity"]], rotation=45, fontsize=9)
    ax.set_xticklabels([str(lr) for lr in dataset["No_Zero"]], rotation=45, fontsize=9)
    
    # 添加图例
    # ax.legend(loc='upper right', fontsize=9)
    
    # 添加网格线
    ax.grid(True, linestyle='--', alpha=0.7)

# 手动调整子图间距
plt.subplots_adjust(wspace=0.1)  # 设置柱状图之间的宽度间距

# 调整布局
plt.tight_layout()

# 保存图形
plt.show()