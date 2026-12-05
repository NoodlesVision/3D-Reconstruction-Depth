# DA3-GIANT-1.1 原生 CUDA 连续 UV 流程

新实现使用 CUDA C++、cuBLAS 和 cuDNN，直接读取官方 FP32 Safetensors。正面、左侧、右侧一次联合推理，输出相对深度、置信度和内外参。注意力按查询区块计算，每个查询仍覆盖全部键。代码从原 Python 连续 UV 流程及 DA3 上游实现重新移植。

## 构建

需要 Linux、CMake 3.18+、支持 C++17 的宿主编译器、CUDA 工具链和 cuDNN 开发库。已验证的组合为 CUDA 12.2、cuDNN 9、OpenCV 4.10 和 Quadro P6000。`DA3_CUDA_ARCH=61` 对应这块显卡，其他 GPU 可传入其计算能力。先安装适配显卡和驱动的 CUDA Toolkit 与 cuDNN。[CUDA Linux 安装说明](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html) · [cuDNN 安装说明](https://docs.nvidia.com/deeplearning/cudnn/installation/latest/linux.html)

Ubuntu 22.04 或 24.04 可用以下包安装其余构建依赖。OpenCV 需包含 `core`、`imgproc`、`imgcodecs`、`stitching`、`dnn`、`calib3d` 和 `video`。模型下载和校验使用 Bash、`curl` 和 GNU coreutils。

```bash
sudo apt-get install build-essential cmake curl libarchive-dev libssl-dev \
  libopencv-dev nlohmann-json3-dev
```

```bash
cmake -S native -B build/giant-native -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DDA3_CUDA_ARCH=61
cmake --build build/giant-native --parallel
```

系统的开发库安装在自定义路径时，通过 `CMAKE_PREFIX_PATH` 指定其所在前缀。依赖声明见 [CMakeLists.txt](../native/CMakeLists.txt)。

## 权重

Git 仓库包含下载地址、修订和 SHA-256。DA3 检查点与 BiSeNet ONNX 从上游下载，合计约 5.5 GB。DA3 权重采用 CC BY-NC 4.0，原生 DA3 实现附 [Apache 2.0 代码许可](../native/LICENSE-DA3)。[模型锁定清单](../native/models.lock) · [DA3 权重](https://huggingface.co/depth-anything/DA3-GIANT-1.1/tree/72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19) · [BiSeNet 发布页](https://github.com/yakhyo/face-parsing/releases/tag/weights)

```bash
DEPS="$HOME/.cache/3d-reconstruct-depth"
bash native/fetch-models.sh runtime "$DEPS"
```

2DFAN4 和 S3FD 在运行时由 OpenCV DNN 加载。部署到无 Python 的服务器时，将已验证的 `landmarks-onnx/` 复制到 `$DEPS`。本验证服务器的四项运行权重已放在上述默认目录。

```bash
bash native/fetch-models.sh verify "$DEPS"
```

从上游重新制备这两个 ONNX 时，在单独的打包环境运行一次导出。下列命令通过 CPU 版 PyTorch 导出，并校验结果与已验证模型一致。完成后可将两份 ONNX 复制到部署服务器。构建、原照预处理和重建都无需该打包环境。[Face Alignment 上游](https://github.com/1adrianb/face-alignment/tree/c94dd024b1f5410ef160ff82a8423141e2bbb6b4)

```bash
bash native/fetch-models.sh export-inputs "$DEPS"
python3.13 -m venv .venv-landmark-export
.venv-landmark-export/bin/python -m pip install -r native/tools/requirements-landmark-export.txt
.venv-landmark-export/bin/python native/tools/export_landmarks.py "$DEPS"
```

FAN 输入为 `1×3×256×256`，输出名为 `heatmaps`。S3FD 接受可变宽高的 NCHW BGR 输入，六级输出命名为 `scores0`、`offsets0` 至 `scores5`、`offsets5`。完整权重缓存可离线复制，重建从本地路径加载权重。

## 从原照运行

下面以原照 `front.jpg`、`left.jpg` 和 `right.jpg` 为例。将路径换成同一次采集的三张照片，并指定新的成品目录。

```bash
DEPS="$HOME/.cache/3d-reconstruct-depth"
BIN="$PWD/build/giant-native"
WORK=$(mktemp -d)
FRONT="$PWD/front.jpg"
LEFT="$PWD/left.jpg"
RIGHT="$PWD/right.jpg"

"$BIN/head-prepare" "$DEPS/face-parsing.onnx" \
  "$DEPS/landmarks-onnx/s3fd.onnx" "$DEPS/landmarks-onnx/fan68.onnx" \
  "$WORK/prepared" "$FRONT" "$LEFT" "$RIGHT"

"$BIN/da3-depth" "$DEPS/checkpoint-giant-1.1/model.safetensors" \
  "$WORK/depth" "$FRONT" "$LEFT" "$RIGHT"

"$BIN/head-fuse" "$WORK/prepared" "$WORK/depth" "$PWD/web" results/giant-example
```

如有与这三张原照绑定的采集轮廓复核，可在 `head-prepare` 命令末尾追加 `outline_review.json 11`；默认使用自动轮廓。测试原照和本机轮廓复核文件由采集方提供。

`head-fuse` 使用 FAN 68 带深度的重投影复核、径向融合、实测下颌保留、头顶拟合及有留出样本复核的五官和照片投影配准。贴图使用原照像素和连续矩形 UV。GraphCut 选择细节来源，屏蔽泊松和多尺度调色平顺处理重叠区，并依据可靠的正面观测限制调色幅度。补采样检查遮挡、深度连续性和置信度。输出包含 `face_textured.zip`、`capture_comparison.png`、`texture_sources.jpg`、`quality.json`、`texture_report.json` 和 `viewer.html`。

`head-bake` 可在指定网格、机位、掩膜和影像下单独验证贴图。原 Python 流程作为相同样本的对照，保存在项目中。

从项目根目录用本地 HTTP 服务查看刚生成的结果。

```bash
busybox httpd -f -p 127.0.0.1:8793 -c "$PWD/web/httpd.conf" \
  -h "$PWD/results/giant-example"
```

打开 [Viewer](http://127.0.0.1:8793/viewer.html)。远程访问时转发 8793 端口。

## 验证

0–6 号和 11 号均从原照运行，经网格连通性、UV 内部重叠抽查、ZIP 解包和浏览器交互验证。每组输出约 17.7 万至 17.8 万个顶点。11 号右机位的耳部覆盖仍偏低。耳缘、下巴的局部形变候选及发际线精修与 Python 版还有差异。

在本服务器上转发 8792 端口后，可打开[批测 Viewer](http://127.0.0.1:8792/giant-native-cpp/index.html)。每组均有原照机位、重投影对照、纹理来源和质量记录。
