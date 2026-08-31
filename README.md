# SGyolo-一体化工具（SGyolo-tool）

一站式本地 YOLO 训练工具：**截图采集 → 手动/自动标注 → 数据集生成 → 训练 → 推理/导出**。

全程离线运行 · 绿色免安装 · 明暗双主题 · 自带 Python 运行环境。

**源码仓库**：https://github.com/YEGUIPU/SGyolo-tool（AGPL-3.0 开源）

---

## 功能

| 模块 | 说明 |
|---|---|
| 截图采集 | 本机全屏 / 框选区域 / 连续定时截图；ADB 连接真机或模拟器取图 |
| 标注 | 矩形与多边形手动画布、类别管理、快捷键；自动标注（YOLO 出框 + SAM2 精确分割） |
| 训练 | 支持 YOLOv8 / YOLO11 / YOLO26 的 n/s/m，可调 epochs / batch / imgsz / device，支持续训 |
| 推理导出 | 本地图片与目录推理；导出 `.pt` / `.onnx` / `ncnn` |

---

## 下载

本仓库**只包含源码**。完整可运行的绿色包（内含 Python 运行环境，数 GB）不适合放进 Git 仓库，
请从 Release 附件或网盘获取。

## 自行搭建环境

需要 Python 3.10（x64）：

```bash
python -m venv envs310
envs310\Scripts\activate
pip install PySide6 torch torchvision --index-url https://pypi.org/simple
pip install ultralytics opencv-python pillow numpy dxcam onnx onnxruntime-gpu onnxslim sam2
python src\run.py
```

> 依赖较多，且 GPU 版 torch 体积大。若只是想用工具，更建议直接下载绿色包。

## 目录结构

```
src/          源码（GUI 主程序 + 各功能引擎脚本，引擎以子进程独立运行）
assets/       内置资源（赞助码、SAM2 权重位、模型位）
licenses/     第三方许可证全文与书面要约
workspace/    用户数据（采集图片、标注、数据集、训练产物）— 不入库
envs310/      Python 运行环境 — 不入库
```

---

## 许可证

- **本工具自身代码（`src/` 下全部 `.py`）：GNU AGPL-3.0**，见 [LICENSE.txt](LICENSE.txt)
- 第三方组件分别遵守各自许可证，全文见 [licenses/THIRD-PARTY-LICENSES.txt](licenses/THIRD-PARTY-LICENSES.txt)

**重要说明**：本工具**已内置** `ultralytics`（AGPL-3.0）及其 YOLO 官方预训练权重
（`assets/models/` 下 V8/V11/V26 的 n/s/m），作为 AGPL-3.0 组件与主程序合并分发，
整个作品按 **AGPL-3.0** 授权。本工具本地离线运行，不提供网络服务，不触发 AGPL 第 13 条网络条款。
基于本工具产生的衍生作品（含训练产出的模型）同样受 AGPL-3.0 约束，再分发时须一并开源。

---

## 赞助

如果本工具帮到了你，欢迎通过软件「关于」页面的收款码自愿赞助支持开发。

赞助纯属自愿，不影响任何功能——本工具永久免费、功能无任何限制。

---

## 声明

本工具为本地离线工具，不提供任何网络服务。使用时请遵守各第三方组件的许可证。

本工具及 “SGyolo” 品牌与 Ultralytics 及其 YOLO 商标无任何隶属、赞助或授权关系。本工具使用的 ultralytics 代码与 YOLO 预训练权重均按其官方 AGPL-3.0 许可使用。
