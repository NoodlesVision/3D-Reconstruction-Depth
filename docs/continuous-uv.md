# Python 连续 UV 三视重建

`feature/continuous-uv-head` 基于 `main` 的 V5 提交 `62fd080`，新增 [`src/beining_complete.py`](../src/beining_complete.py) 用于生成连续 UV 版。当前分支也可以按 README 用 [`run_beining.py`](../run_beining.py) 运行 V5。

本文记录原 Python 实现与测试数据。使用原生 CUDA C++ 时，按 [C++ 构建和运行说明](giant-cuda.md) 准备依赖并执行。

## 与 `main` 的异同

两版都用 DA3 对正、左、右三张 RGB 原照联合估深并预测相机。有效深度反投影到统一坐标系后，按置信度、观测角度及轮廓距离将同一方向的采样融合为一个半径，再连接角度网格生成三角面。两版都使用径向 UV，并从三张原照直接采样纹理。[V5 算法流程](algorithm.md)

| 环节 | `main` 的 V5 | 连续 UV 版 |
| --- | --- | --- |
| 建网密度 | 初始约 15 万顶点，后续修形和轮廓重采样决定最终数量 | 约 17.8 万顶点，按有效角度网格调整采样密度 |
| 头顶 | 保留中央发区，沿平顺的上缘裁边 | 用已有头顶观测拟合低曲率半径场，平滑补齐部分遮挡区 |
| 脸颊、下颌与耳缘 | 展示修形后单独恢复并修整脸颊、下颌和耳缘 | 保护有原照和连续深度支撑的下颌，成网后按原照重投影及局部网格指标验证耳缘和下巴修形 |
| 纹理与输出 | 原照烘焙后还有正面细节保护、重叠区修整和边缘补烘焙，输出 `head.png` | 按原照投影密度计算连续 UV 图尺寸，使用 GraphCut 和局部梯度校正处理交界，并对有可见性证据的脸部缺口重新取样，输出 `face_texture.png` |
| 浏览入口 | 批次 `index.html` 和各组 `viewer.html` | 每组独立的 `viewer.html`，支持原照、纹理、灰模及自由旋转 |

本机已用 0–6 和 11 号验证连续 UV 流程，最终顶点数在 177,195–178,636 之间。以 4 号为例，保存的 V5 结果有 113,940 个顶点，连续 UV 结果有 177,997 个顶点。测试照片、轮廓复核和生成结果保存在本机。

深度使用相对尺度。头顶补全区的几何和颜色沿邻近观测延续。下颌背面和后脑保留开放边缘，遮挡区域仍可能有轮廓缺失或补色拉伸。

11 号在 DA3-GIANT-1.1 生成的同一网格和相机上验证了侧脸原照补采样及下颌接缝修整。UV 原照覆盖由 72.1% 提升到 81.9%。`texture_report.json` 记录各机位新增原照纹素数与下颌过渡修整量。`texture_sources.jpg` 可用于查看各处纹理来源。

## 从原照复现

先按 [DA3 环境说明](da3.md) 准备 CUDA 环境、模型代码和权重。以 `beining-test/4` 中的三张 Cross 原照为例，在项目根目录运行。

```bash
DEPS="$HOME/.cache/3d-reconstruct-depth"
WORK=$(mktemp -d)

python src/beining_inputs.py \
  --source beining-test --case 4 --work "$WORK/inputs" \
  --parser "$DEPS/face-parsing.onnx"

PYTHONPATH="$DEPS/da3/src:$DEPS/da3-deps" python src/whole_image_depth.py \
  --source "$WORK/inputs/4/photos" --output "$WORK/inputs/4/depth" \
  --checkpoint "$DEPS/checkpoint" --resolution 896 --side-pitch 0 0

python src/beining_complete.py \
  --inputs "$WORK/inputs/4" --output results/continuous-uv/4
```

本机验证使用了与原照绑定的轮廓复核，并提供 FaceMesh 权重供困难机位配准使用。复现同一采集条件时，可分别给准备入口传入 `--outline-review outline_review.json`，给重建入口传入 `--face-mesh "$DEPS/face_mesh_Nx3x192x192.onnx"`。

输出目录须尚不存在。目录中包含 `face_textured.zip`、`mesh.npz`、`camera.json`、三机位原照对照、俯视图和质量报告。从项目根目录用本地 HTTP 服务打开 Viewer。

```bash
busybox httpd -f -p 127.0.0.1:8790 -c "$PWD/web/httpd.conf" \
  -h "$PWD/results/continuous-uv/4"
```

打开 [Viewer](http://127.0.0.1:8790/viewer.html)。
