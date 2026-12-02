# 三视图深度头部重建 · V5

输入同一次采集的正、左、右三张交叉偏振照片，在本机生成带静态照片纹理的 OBJ。相机绕头转和人头转向两种拍法都使用头部相对坐标；不把背景或支架当成配准依据。默认保留重建出的**原始头顶轮廓和缺口**，不削平、不补面、不补发纹。

本仓库只提供源码、测试和离线查看器，不提供原照、个体标注、深度缓存、生成结果或模型权重。使用有权处理的照片，保持输入目录及输出目录私有。输出的对照和叠加也包含人像。

## 1. 准备输入与环境

每组放在一个数字子目录中。每张图应只有一张脸；同组三张照片应尺寸一致、头部视野重叠、表情尽量稳定，且应移除可能挡住额头或下颌的夹具。

```text
beining-test/
  0/
    F_img_cross.jpg
    L_img_cross.jpg
    R_img_cross.jpg
  1/
    ...
```

使用 Linux、Python 3.9、CUDA，按 [DA3 安装指南](docs/da3.md) 安装 PyTorch、DA3 代码与依赖，下载本地 DA3-LARGE 权重及 BiSeNet ResNet-18 分割模型。使用 `--face-mesh` 前还需取得指定的可选 ONNX 模型，安装指南列出了来源及指纹。

## 2. 从原照重建

在仓库根目录运行：

```bash
DEPS="$HOME/.cache/3d-reconstruct-depth"
export PYTHONPATH="$DEPS/da3/src"
python run_beining.py --source beining-test --output runs/heads \
  --checkpoint "$DEPS/checkpoint" --parser "$DEPS/face-parsing.onnx"
```

- 新增 `--face-mesh "$DEPS/face_mesh_Nx3x192x192.onnx"` 后，FAN 配准仍有明显误差时才尝试 MediaPipe 468 点作为备选。默认相机仍由 DA3 估计。
- 默认使用自动轮廓。若分割误把夹具当成头部，核对输出的 `outlines.jpg`；有现场标注时可用 `--outline-review /path/to/outline_review.json`。该文件按照片 SHA-256 绑定，不能跨照片复用；[格式在下方](#轮廓复核文件)。
- 默认不加工头顶。`--trim-top` 可使用历史平整开放上缘（仅裁切，不封口）；`--no-refine-display` 是历史摄影基线，跳过眼鼻与纹理复核，也不保证不推断补顶。
- 每组独立估深与烘焙，不混用不同组的照片或缓存。`--output` 必须是输入目录外尚不存在的路径；全部通过检查后才发布。原尺寸贴图可能超过一亿纹素，请预留数 GB 工作内存和磁盘空间。

### 浏览器预览与导出

在结果仍为私有时，只监听本机回环地址，不要把原照输入目录作为 Web 根目录：

```bash
python -m http.server 8766 --bind 127.0.0.1 --directory runs/heads
```

打开 [http://127.0.0.1:8766/index.html](http://127.0.0.1:8766/index.html)。远程 VS Code 可用私有端口转发。不要双击 HTML 用 `file://` 打开；浏览器需要 WebGL，但不需要外部 CDN。

每组可切换 F/L/R 原照机位、原照叠加、自由观察和俯视。**原照机位**使用估计内外参重现照片的投影；拖动时离开该机位，转为自由观察。也可在 Blender 等软件中解压并导入 `head_textured.zip`：OBJ、MTL 和 PNG 应留在同一目录。

| 输出 | 作用 |
|---|---|
| `mesh.npz`、`camera.json`、`depth/` | 网格和 UV、相机、深度及原始估计 |
| `alignment_report.json` | 分侧记录相机/几何候选及检查结果 |
| `capture_comparison.png`、`crown_view.jpg` | 原照、真实模型渲染、叠加与实际俯视 |
| `fusion_comparison.jpg`、`fusion_validation.json` | 同一原照边界的纹理前后对照 |
| `quality.json`、`batch.json`、`fusion_audit.json` | 网格、覆盖率、导出包指纹和多视图汇总 |

### 轮廓复核文件

顶层以组目录名为键。每条包含 `crown_occluded`（布尔）和 `views`；后者必须包含 `F`、`L`、`R`，分别填写原文件 `sha256` 和 `polygon_260x330`（在缩放为 260×330 的原照上按像素标记应保留的区域，至少三个顶点）。多边形与自动掩膜取交集。没有列入文件的组继续使用自动轮廓。标注与指纹保留在本地，不要提交。

## 3. 方法与局限

1. **相对相机与几何。** DA3-LARGE 对 F/L/R 整图联合推理，输入长边 896，输出相对相机 Z 深度以及内外参。将每张图掩膜内的深度反投影到同一个头部相对坐标系，融合为单层径向表面。双向 FAN、眼鼻局部检查与留出的原照细节决定是否接受侧机位或局部深度修正；不以两两 ICP 为默认流程。
2. **静态纹理。** 按原照投影密度建立图集，先检查轮廓、朝向、遮挡与深度，再用 GraphCut 选择连续细节来源。高频细节和低频曝光分开；可见眼睑、鼻翼优先保护原照结构。曝光与细节修正存在独立留出检查，结果写入同一张 PNG，而不是浏览器换图。
3. **交付验证。** 对比三机位真实渲染与照片，在两版共同可见的语义脸区、固定的旧来源边界附近统计 RGB、条带及细节；缺失和背景不计入。默认导出网格与展示修正前的未裁网格一致。

详细见 [算法原理、数据流与验证](docs/algorithm.md)。照片看不到后脑就不能恢复真实后脑；遮挡、反光、表情变化和双侧重叠不足都可能降低质量。相对深度不是毫米级测量。共享算法会为每组三张图独立估计参数，但没有在未见数据上建立免人工复核的成功率。

## 4. 测试与历史复现

仅运行合成数据测试时不需要私有数据、DA3 权重或显卡：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s src -p 'test_*.py'
```

`run_v5.py` 是独立的历史个案入口，不是通用输入接口。若已有授权的 `case9/` 原照、标注和对应深度缓存，可用 `python run_v5.py --output runs/case9` 在 CPU 上复现；若没有该私有样例，使用上面的批量入口。浏览器内置 Three.js，保留其 [MIT 许可](web/vendor/THREE-LICENSE.txt)；第三方模型代码和权重适用各自条款，参见 [依赖说明](docs/da3.md)。
