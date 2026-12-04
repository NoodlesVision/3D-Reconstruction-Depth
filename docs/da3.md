# 从三张原照推理 DA3-LARGE

环境就绪后，可使用[项目入口](../README.md#从原照重建)从三张原照生成带纹理的网格。

## 准备独立的 CUDA 环境

参考组合为 Linux、Python 3.9、可运行 CUDA 的 PyTorch 2.1.2 + torchvision 0.16.2；本案例使用过 Quadro P6000。选与机器驱动相容的 PyTorch 构建，不要因生成纹理而在共享环境升级显卡驱动。以下命令从工程根目录运行，默认新建本地 CUDA 环境；已有兼容环境可跳过创建及已满足的安装。

```bash
python3.9 -m venv .venv-da3
source .venv-da3/bin/activate
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt -r requirements-da3.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
```

## 取官方代码和权重（只需一次）

代码：[Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4)。权重：[DA3-LARGE 指定修订](https://huggingface.co/depth-anything/DA3-LARGE/tree/c54c26b16ec04d218e8d584ecf4bce082a9fcc20)。权重模型卡标明 **CC BY-NC 4.0**，与代码许可不同，商用前需另行确认授权。工程不捆绑权重，也不在运行时自动下载。

把下述依赖目录放在不对外提供 HTTP 服务的位置，下载权重约 1.64 GB：

```bash
DEPS="$HOME/.cache/3d-reconstruct-depth"
mkdir -p "$DEPS/checkpoint"
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git "$DEPS/da3"
git -C "$DEPS/da3" switch --detach 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
HF=https://huggingface.co/depth-anything/DA3-LARGE/resolve/c54c26b16ec04d218e8d584ecf4bce082a9fcc20
curl -fL "$HF/config.json" -o "$DEPS/checkpoint/config.json"
curl -fL "$HF/model.safetensors" -o "$DEPS/checkpoint/model.safetensors"
export PYTHONPATH="$DEPS/da3/src"
```

[估深入口](../src/whole_image_depth.py) 在加载前校验这两个官方文件的 SHA-256，不接受同名其他权重，不需要手写 `revision` 文件。用源码目录而不是安装整个上游应用，是因为 V5 只用网络、输入和输出处理器，不需要训练、演示网页或 3DGS 导出栈。

## 批量入口所需的头部掩膜和特征点

```bash
curl -fL https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx \
  -o "$DEPS/face-parsing.onnx"

# 可选：MediaPipe FaceMesh ONNX，只有传 --face-mesh 才使用
curl -fL https://github.com/yakhyo/mediapipe-face-mesh-onnx/releases/download/weights/face_mesh_Nx3x192x192.onnx \
  -o "$DEPS/face_mesh_Nx3x192x192.onnx"
```

| 文件 | 期望 SHA-256 |
|---|---|
| `face-parsing.onnx` | `0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f` |
| `face_mesh_Nx3x192x192.onnx` | `3ca77cf59c18e4da0eccb46695bf604683fa564253e3385892981a5c274fb10f` |

`face-alignment` 首次使用会下载上游的 S3FD 与 2DFAN 权重到本地 PyTorch 缓存。离线运行前须预热这两份缓存；下载依赖不上传照片。权重许可及用途限制请以各模型上游为准。完成后运行[批量重建命令](../README.md#从原照重建)。
