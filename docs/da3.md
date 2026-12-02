# 可选：从三张原照重新推理 DA3-LARGE

这里是从照片而**不读深度缓存**的环境指南。[主文档](../README.md)介绍批量运行和浏览器预览。原照始终在本机推理，不发往模型托管网站。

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

`face-alignment` 首次使用会下载上游的 S3FD 与 2DFAN 权重到本地 PyTorch 缓存。离线运行前须预热这两份缓存；下载依赖不上传照片。权重许可及用途限制请以各模型上游为准。完成后运行[批量重建命令](../README.md#2-从原照重建)。

## 持有授权数据时：历史个案复现

**完整重建**（项目根目录；从原照到可查看的 OBJ，不读取 `case9/depth`）：

```bash
python run_v5.py --checkpoint "$DEPS/checkpoint" --output runs/case9-from-photos
```

如果后段烘焙和 GPU 推理分别在两个环境，用 CPU 环境运行入口，并传 `--depth-python /绝对路径/到/CUDA环境/bin/python`。该子进程需能导入上面的 DA3 源码和推理依赖。加 `--with-photo-lighting` 可一起导出可选光色。若跨 GPU、驱动或数值库，浮点结果及文件指纹可能有差异；复核参考材质需要原有的私有缓存，本仓库不包含该缓存。

**只保存预测供研究**（新目录；不会覆盖交付的深度缓存）：

```bash
python src/whole_image_depth.py \
  --source case9/photos --checkpoint "$DEPS/checkpoint" \
  --resolution 896 --side-pitch -0.684685 0.324631 \
  --output runs/da3-depth
```

每个 `F/L/R.npz` 含 `depth`、`confidence`、`valid`、`intrinsics`、`predicted_world_to_camera`、微调后的 `world_to_camera`、`native_to_frame` 和原图尺寸；`report.json` 记录权重修订、图像指纹、尺寸与单位。两侧俯仰量和分辨率是本案例的复现参数，不是其他采集装置的通用标定。
