# 作品安装说明

## 1. 作品概述

本作品面向农业场景遥感影像中的道路提取与路网拓扑分析任务，基于多种开源深度学习框架与科学计算组件开发。系统整体采用 PyTorch 作为核心深度学习框架，使用 PyTorch Lightning 构建训练与验证流程，结合 TorchMetrics 完成模型精度评估；网络结构部分融合自定义`Spatial Transformer`、拉普拉斯金字塔高低频特征分解等模块，实现农业遥感图像中的道路分割建模。数据处理与推理部分依赖 NumPy、SciPy、OpenCV、Pillow、tifffile 与 rtree 等组件，实现影像读取、滑窗推理、结果拼接以及路网拓扑恢复。项目已保留相关开源组件版权与许可信息，并按照开源协议规范使用。

根据当前代码内容，作品主要包含以下两部分：

- 训练模块：以 `train_comparison.py` 为入口，完成农业遥感图像道路分割模型训练。
- 推理模块：以 `inferencer.ipynb` 为入口，完成大幅影像滑窗推理、结果可视化与整图拼接。

## 2. 运行环境要求

### 2.1 硬件环境

- 操作系统：Windows 10/11 或 Linux
- 处理器：x86_64 架构 CPU
- 内存：建议 16 GB 及以上
- 显卡：建议 NVIDIA GPU，显存 8 GB 及以上
- CUDA：如使用 GPU，请安装与 PyTorch 对应版本的 CUDA 驱动

### 2.2 软件环境

推荐环境如下：

- Python `3.10` 或 `3.11`
- PyTorch `2.x`
- CUDA `11.8` 或与本机环境匹配的版本
- Jupyter Notebook 或 JupyterLab

根据当前仓库源码，项目可见依赖主要包括：

- `torch`
- `torchvision`
- `torchaudio`
- `pytorch-lightning`
- `torchmetrics`
- `timm`
- `numpy`
- `scipy`
- `opencv-python`
- `pillow`
- `tifffile`
- `pyyaml`
- `addict`
- `rtree`
- `wandb`
- `tqdm`

## 3. 项目目录说明

当前仓库主要文件如下：

- `train_comparison.py`
  训练入口脚本，负责读取配置、创建数据集与启动训练。
- `dataset_agri.py`
  数据集加载脚本，负责农业数据集目录解析、样本读取与图结构标签采样。
- `pl_wrapper_new.py`
  PyTorch Lightning 封装脚本，负责损失函数、指标统计与训练验证流程。
- `model.py`
  主模型定义文件，当前可见模型为 `LFINet`。
- `Encoder.py`
  编码器结构文件，融合高频分支与低频 Transformer 分支。
- `PPB.py`
  拉普拉斯金字塔分解模块。
- `Spatial_Transformer.py`
  低频特征提取模块。
- `layers.py`
  Transformer 基础层定义文件。
- `inferencer.ipynb`
  推理与整图拼接 notebook。
- `config/256_agri_epoch100.yaml`
  当前可见配置文件。
- `20260104_140808_ewlfip_LFINet_best_epoch=099_val_iou=0.8262.ckpt`
  已训练完成的模型权重文件。

## 4. 环境安装步骤

### 4.1 创建虚拟环境

推荐使用 Conda 创建独立运行环境：

```bash
conda create -n lfinet python=3.10 -y
conda activate lfinet
```

### 4.2 安装 PyTorch

请根据本机 CUDA 版本安装对应的 PyTorch。以下以 CUDA 11.8 为例：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

若仅使用 CPU，可执行：

```bash
pip install torch torchvision torchaudio
```

### 4.3 安装其余依赖

```bash
pip install pytorch-lightning torchmetrics timm numpy scipy opencv-python pillow tifffile pyyaml addict rtree wandb tqdm notebook jupyterlab
```

## 5. 运行方法

### 5.1 模型训练

训练命令示例如下：

```bash
python train_comparison.py --model LFINet --config config/256_agri_epoch100.yaml
```

训练日志与权重默认输出到：

```text
lightning_logs/comparison/<model_name>/<train_id>/
```

其中包含：

- `all_ckpt/`：周期性保存的 checkpoint
- `best_ckpt/`：验证集指标最优的 checkpoint

### 5.2 模型推理

当前推理流程写在 `inferencer.ipynb` 中，建议使用 Jupyter Notebook 打开并运行。

推理阶段主要涉及以下参数：

- `--checkpoint`：模型权重路径
- `--config`：配置文件路径
- `--data_root`：大图推理数据根目录
- `--output_dir`：推理结果输出目录

推理输出结果默认包括：

- `output_dir/tiles/`
  每个切片对应的可视化结果图
- `output_dir/final_full_compressed.jpg`
  所有切片拼接后的整图结果
