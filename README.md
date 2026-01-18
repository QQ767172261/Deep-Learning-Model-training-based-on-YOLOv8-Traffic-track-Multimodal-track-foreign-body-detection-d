基于 YOLOv8 进行模型训练交通轨道多模态轨道异物检测数据集通过训练出的铁轨轨道行人车辆检测数据集权重推理检测识别 人、车、自行车
@[toc]

yolo多模态目标检测数据集-交通轨道多模态

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ac506b4264f2417b88734c8f9e85326b.png)



### 深度学习YOLO多模态目标检测数据集 - 交通轨道多模态，轨道异物检测数据集

| 项目 | 描述 |
|------|------|
| **数据集名称** | YOLO多模态目标检测数据集 - 交通轨道多模态 |
| **适用模型** | YOLOv5-v11, RT-DET通用 |
| **图像分辨率** | 960x540 |
| **标注工具** | labelImg |
| **应用场景** | 轨道交通环境感知，特别是针对轨道附近的人、车、自行车等对象的检测 |


在这里插入图片描述

#### 数据分布（按光照和天气条件）

| 环境条件 | 图像数量 | 备注 |
|----------|-----------|------|
| 强光     | 214张     |      |
| 弱光     | 1,650张   |      |
| 下雨     | 537张     |      |
| 日落     | 110张     |      |
| 明亮夜晚（有灯光） | 1,005张 |      |

#### 数据场景多样性

| 场景类型 | 描述 |
|----------|------|
| 单直道   |      |
| 多条道   |      |
| 曲率较大直道 |    |
| 曲率较小直道 |    |
| 两轨道交叉 |     |
| 多轨道交叉 |     |

### 数据集概述
- **应用目的**：该数据集旨在为轨道交通环境下的目标检测提供训练资源，特别关注不同光照条件和复杂场景下的人、车、自行车识别。
- **图像来源**：全部图像由无人机拍摄，覆盖了多种不同的环境条件和道路布局。
- **多样性**：包括强光、弱光、下雨、日落及明亮夜晚等多种光照条件；同时涵盖了单直道、多条道、曲率较大的直道、曲率较小的直道、两轨道交叉以及多轨道交叉等复杂场景。




 **交通轨道多模态目标检测数据集**，基于 YOLOv8 进行模型训练、推理及评估。数据集不同光照条件（强光、弱光、下雨、日落、夜晚）下的图像，这为模型的鲁棒性提供了良好的测试平台。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/640e565e17474b7c928ea574dae0d11b.png)

### 一、环境搭建

#### 1. 安装 CUDA 驱动和 Anaconda

确保 GPU 支持 CUDA，并安装最新驱动。然后下载并安装 [Anaconda](https://www.anaconda.com/products/distribution)。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6dc31cbd2c1d4e108dd80e57bd496b80.png)

#### 2. 创建 Python 虚拟环境

```bash
conda create -n rail_yolo python=3.8
conda activate rail_yolo
```

#### 3. 安装 PyTorch 和其他依赖

根据CUDA 版本选择合适的 PyTorch 安装命令：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
pip install ultralytics opencv-python matplotlib numpy tqdm tensorboard scikit-learn
```

验证安装是否成功：

```python
python -c "import torch; print(torch.cuda.is_available())"
```

应输出 `True`。

---

### 二、数据准备

假设同学的数据集结构如下：

```
rail_track_dataset/
├── images/
│   ├── strong_light/
│   ├── weak_light/
│   ├── rainy/
│   ├── sunset/
│   └── bright_night/
├── labels/
│   ├── strong_light/
│   ├── weak_light/
│   ├── rainy/
│   ├── sunset/
│   └── bright_night/
└── data.yaml
```

同时，创建一个 `data.yaml` 文件来描述数据集的路径和类别信息：

```yaml
# data.yaml
train: ./rail_track_dataset/images/train
val: ./rail_track_dataset/images/val

nc: 4
names: ['person', 'car', 'bicycle'truck]
```

请确保每个子文件夹内的图像和标签文件名一一对应，且已经按照 `train` 和 `val` 分割好。

---

### 三、模型训练

#### 1. 加载预训练模型

从 Ultralytics 加载 YOLOv8 的一个预训练模型作为起点：

```python
from ultralytics import YOLO

model = YOLO('yolov8s.pt')  # 或者选择其他尺寸的模型
```

#### 2. 开始训练

使用您的数据集对模型进行微调：

```python
results = model.train(
    data='path/to/data.yaml',  # 替换为您的 data.yaml 文件路径
    epochs=200,                # 根据需要调整
    batch=16,                  # 调整以适应 GPU 内存
    imgsz=640,                 # 图像大小
    project='runs/detect/rail_track',
    name='yolov8s_rail_track'
)
```

---

### 四、模型推理

#### 1. 推理单张图片

加载训练好的模型并对新图像进行预测：

```python
from ultralytics import YOLO
import cv2
from PIL import Image

model = YOLO('runs/detect/rail_track/yolov8s_rail_track/weights/best.pt')
results = model('path/to/new_image.jpg')

# 显示结果
for r in results:
    im_array = r.plot()  # 绘制边界框和标签
    im = Image.fromarray(im_array[..., ::-1])  # RGB PIL image
    im.show()
```

#### 2. 批量推理

可以编写脚本来遍历整个文件夹中的所有图像，并应用上述推理步骤。以下是简单的批量推理示例：

```python
import os

source_dir = 'path/to/test_images'  # 测试图像所在目录
output_dir = 'runs/detect/output'

os.makedirs(output_dir, exist_ok=True)

for filename in os.listdir(source_dir):
    if filename.endswith('.jpg') or filename.endswith('.png'):
        img_path = os.path.join(source_dir, filename)
        results = model(img_path)
        
        for r in results:
            im_array = r.plot()
            im = Image.fromarray(im_array[..., ::-1])
            output_path = os.path.join(output_dir, filename)
            im.save(output_path)
            print(f"Saved {output_path}")
```

---

### 五、模型评估

在验证集上评估模型性能：

```python
metrics = model.val(data='path/to/data.yaml', split='val')
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
```

---


