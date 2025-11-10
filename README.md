# RK3588-YOLO

该项目旨在将YOLOv8模型部署到瑞芯微（Rockchip）RK3588芯片上，并提供目标检测和计数的功能。

## 项目结构

```
/
├── 1010-v8n_fp16.rknn       # FP16量化的YOLOv8n模型
├── 1010-v8n_int8.rknn        # INT8量化的YOLOv8n模型
├── 1016-v8n-relu.rknn        # 使用ReLU激活函数的YOLOv8n模型
├── bytetrack.yaml            # ByteTrack追踪算法配置文件
├── onnx_to_rknn.py           # ONNX转RKNN模型的脚本
├── rknn_yolo_head.py         # YOLO模型RKNN后处理脚本
├── run.py                    # 主运行脚本，用于推理
└── tools/                    # 工具脚本目录
    ├── coco_utils.py         # COCO数据集工具
    ├── rknn_executor.py      # RKNN模型执行器
    └── single_class_tool.py  # 主要的YOLO RKNN推理类
```

## 环境依赖

- rknn-toolkit2 (用于模型转换)
- rknnlite_api (用于模型部署)
- numpy
- opencv-python

## 使用方法

### 1. 模型转换 (ONNX -> RKNN)

`onnx_to_rknn.py` 脚本用于将 `.onnx` 格式的模型转换为瑞芯微平台支持的 `.rknn` 格式。

**步骤:**

1.  修改 `onnx_to_rknn.py` 文件中的以下变量：
    *   `ONNX_PATH`: 你的 ONNX 模型文件路径。
    *   `DATASET_PATH`: 用于量化的校准数据集文件路径（一个包含图片路径的 `txt` 文件）。
    *   `OUTPUT_PATH`: 输出的 RKNN 模型文件路径。
    *   `PLATFORM`: 目标平台，本项目中为 `rk3588`。
    *   `DO_QUANT`: 是否进行量化。

2.  执行脚本:
    ```bash
    python onnx_to_rknn.py
    ```

### 2. 运行推理

`run.py` 是项目的主入口，用于在RK3588设备上进行目标检测和计数。

**步骤:**

1.  修改 `run.py` 文件：
    *   修改 `YOLORK` 初始化时的模型路径，指向你的 `.rknn` 模型文件。
    *   根据你的需求，调用 `model.image()`, `model.video()` 或 `model.count()` 方法，并传入正确的媒体文件路径。

2.  执行脚本:
    ```bash
    python run.py
    ```

**注意:** `run.py` 中的文件路径是硬编码的，请根据你自己的文件存放位置进行修改。
