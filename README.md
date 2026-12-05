# 三视图人脸重建

用同一次采集的正面、左侧和右侧照片估计深度与相机，将有效深度融合成头部网格，再用三张原照烘焙纹理。当前保留 V5 平滑轮廓版，并附有下颌与耳缘的白模对照。

本分支的连续 UV 重建入口用 SDK190 V3 完成烘焙中的接缝校正。两个流程共享三视估深、径向融合和原照烘焙的基础代码。编译 V3 组件和运行连续 UV 版的步骤见[连续 UV 重建](docs/continuous-uv.md)。

## 查看已有结果

打开 [0–6 号和 11 号测试结果](http://127.0.0.1:8780/index.html)。远程 VS Code 转发服务器的 8780 端口即可查看。服务未启动时，可从项目根目录用下面的命令启动。

```bash
busybox httpd -f -p 127.0.0.1:8780 -c "$PWD/web/httpd.conf" \
  -h "$PWD/results/beining-test-v5-cheek-final"
```

每组 Viewer 支持原照机位、原照叠加、自由旋转、俯视和白模。导入 OBJ 时，将下载包内的 OBJ、MTL、PNG 解压到同一目录。

## 从原照重建

在 [CUDA 和模型环境](docs/da3.md)就绪后，从项目根目录运行。默认输入根目录为 `beining-test`。每组使用数字子目录，标准文件名为 `F_img_cross.jpg`、`L_img_cross.jpg` 和 `R_img_cross.jpg`。

```bash
DEPS="$HOME/.cache/3d-reconstruct-depth"
PYTHONPATH="$DEPS/da3/src:$DEPS/da3-deps" python run_beining.py \
  --case 0 --case 1 --case 2 --case 3 --case 4 --case 5 --case 6 --case 11 \
  --checkpoint "$DEPS/checkpoint" --parser "$DEPS/face-parsing.onnx" \
  --outline-review outline_review.json --output results/new-run
```

- `--case` 可重复指定。如省略，则处理输入目录中的数字组。
- `--source` 指定其他输入根目录。使用独立照片时，传入一个 `--case` 和 `--photos 正面照片 左侧照片 右侧照片`。
- `--output` 指向照片目录之外尚不存在的新目录。处理完所有指定组后发布结果，计算中间文件保存在临时目录中。
- `--face-mesh` 可传入本地 MediaPipe FaceMesh ONNX，辅助困难视图的配准。
- `--outline-review` 可提供采集夹具的人工轮廓复核。没有本地轮廓复核文件时可省略该参数，流程会使用自动轮廓。

| 输出 | 内容 |
|---|---|
| `index.html`、`viewer.html` | 批次入口和交互查看器 |
| `head_textured.zip`、`camera.json` | OBJ、MTL、PNG 与原照机位 |
| `outlines.jpg`、`capture_comparison.png` | 输入轮廓及三机位下的原照、渲染、叠加对照 |
| `rim_comparison.jpg`、`crown_view.jpg` | 头顶和下颌修整对照及头顶俯视 |
| `quality.json`、`rim_report.json` | 轮廓覆盖率、颜色误差、网格和边缘验证 |

### 轮廓复核文件

按组号填写 `crown_occluded` 和 `views`。在 `views.F`、`views.L`、`views.R` 中分别记录原照的 `sha256` 和 `polygon_260x330`。多边形使用缩放至 260×330 后的像素坐标，表示可用区域。项目根目录的 `outline_review.json` 是本机对现有照片的复现标注。

处理流程和各阶段的验证范围见 [算法说明](docs/algorithm.md)。已安装依赖时，运行 `python -m unittest discover -s src -p 'test_*.py'` 执行测试。Viewer 附带 [Three.js 的 MIT 许可](web/vendor/THREE-LICENSE.txt)。
