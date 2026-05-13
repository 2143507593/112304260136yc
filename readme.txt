# 交通标志检测实验项目说明
## 项目概述
本项目基于YOLOv8实现交通标志检测任务，包含两个核心实验（YOLOv8n基线训练、YOLOv8s增强训练），并提供结果后处理、模型集成、指标评估等功能，最终生成可提交的检测结果文件。

## 项目结构
- run_two_experiments.py ：执行模型训练，包含两个实验的配置与训练流程
- build_improved_submissions.py ：结果后处理（NMS、前缀修正、集成）、mAP计算、最优参数搜索、生成提交文件
- 实验报告.md ：实验二（YOLOv8s增强训练）的详细分析报告
- dataset_package/ ：数据集目录（需自行放置，包含train/val/test子目录，分别存放images和labels）
- runs/ ：训练输出目录（自动生成，包含模型权重、训练曲线、评估指标等）
- *_pred_exp*.csv ：模型预测结果文件（训练后生成）
- submission_*.csv ：最终处理后的提交文件（后处理脚本生成）

## 环境要求
- 操作系统：Windows
- Python 3.12.6
- 依赖库：
  - ultralytics==8.4.49
  - torch==2.12.0+cu126
  - pandas>=2.0
  - numpy>=1.24
  - scipy>=1.10

## 快速开始
### 1. 环境配置
安装依赖：
pip install ultralytics==8.4.49 torch==2.12.0+cu126 pandas numpy scipy

### 2. 数据集准备
将交通标志数据集放入dataset_package目录，目录结构要求：
dataset_package/
├── train/
│   ├── images/  # 训练集图片（.jpg等格式）
│   └── labels/  # 训练集标注（.txt，YOLO格式）
├── val/
│   ├── images/  # 验证集图片
│   └── labels/  # 验证集标注
└── test/
    └── images/  # 测试集图片（无标注）

### 3. 模型训练
执行训练脚本，自动运行两个实验：
python run_two_experiments.py
- 实验1：YOLOv8n基线模型，416分辨率，基础训练配置
- 实验2：YOLOv8s增强模型，416分辨率，AdamW优化器+余弦学习率+数据增强

### 4. 结果后处理与提交文件生成
执行后处理脚本，自动搜索最优参数、集成模型结果、生成提交文件：
python build_improved_submissions.py
- 输出文件：
  - submission_new1_ensemble_prefix_t08.csv：双模型集成+前缀修正的提交文件
  - submission_new2_exp1_prefix_t08_top5.csv：单模型（实验1）+前缀修正的提交文件

## 核心功能说明
1. 训练模块（run_two_experiments.py）
   - 自动生成训练配置文件（_data_for_training.yaml）
   - 支持自定义训练参数（epochs、batch、优化器、数据增强等）
   - 训练结果保存至runs目录，包含权重、损失曲线、混淆矩阵等

2. 后处理模块（build_improved_submissions.py）
   - 非极大值抑制（NMS）：过滤重复检测框
   - 前缀修正：根据图片ID前缀修正限速标志类别
   - 模型集成：加权融合两个模型的预测结果
   - mAP50计算：验证集评估检测性能
   - 最优参数搜索：遍历置信度、前缀修正、TopK等参数，选择最优组合

## 关键参数说明
- 置信度阈值（conf）：过滤低置信度预测框，默认最优值0.08
- NMS IoU阈值：0.55，过滤重叠检测框
- 前缀修正（use_prefix）：是否根据图片ID前缀强制修正限速标志类别（推荐开启）
- TopK（topk_non_prefix）：非前缀类别的最大检测框数量（最优值8/5）

## 实验结果
- 实验1（YOLOv8n）：召回率较高，适合小目标检测
- 实验2（YOLOv8s）：精度较高，误检更少但召回略降
- 集成结果：兼顾精度与召回，是主要推荐的提交版本

## 注意事项
1. 确保数据集路径与脚本中ROOT/DATASET变量匹配
2. 训练时需保证GPU显存充足（YOLOv8s batch=8需约8GB显存）
3. 若需调整训练参数，可修改run_two_experiments.py中的EXPERIMENTS配置
4. 若需调整后处理参数，可修改build_improved_submissions.py中的tune()/build_outputs()函数