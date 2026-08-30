SGyolo-一体化工具（SGyolo-tool）
==============================
一站式 YOLO 训练工具：截图采集 → 手动/自动标注 → 生成数据集 → 训练 → 推理/导出。
绿色免安装、全流程离线、支持明暗双主题。

启动方式
--------
双击「启动工具.bat」即可（工具自带运行环境，无需额外安装任何依赖）。

界面页签
--------
截图采集 / 标注 / 训练 / 推理 四个页签；右上方为常驻项目栏（点「创建数据集」生成数据集）。

1) 截图采集
   - 本机：全屏 / 框选区域 截图，连续截图（定时），图片自动存入工作区 images 目录。
   - 设备：ADB 连接真机/模拟器截屏；也支持 scrcpy 投屏后用「窗口截屏」采集画面。
2) 标注
   - 手动画布：矩形 / 多边形、类别选择、上一张/下一张、删除、实时预览、复制粘贴。
   - 快捷键：W 矩形 · E 多边形 · DEL/X 删除选中 · A/D 上一张/下一张 · 空格 跳到下一张未标注。
   - 标签写入工作区 labels 目录（每张图同名 .txt）。
   - 自动标注：fast 用 YOLO 出框（一秒数张），seg 叠加 SAM2 精确分割，把 images 批量打标签。
3) 训练
   - 选数据集(data.yaml)、基础模型(yolo5/8/11/26 的 n/s/m)、epochs/batch/imgsz/device，可续训。
4) 推理
   - 本地图片/目录推理；真机实时/单次识别（选窗口后由本机直接叠加检测框）；
   - 模型导出：.pt / .onnx → onnx | ncnn；TRT 引导（需本机 CUDA）。

关键路径（工具自带工作区，无需手动新建项目）
---------------------------------------------
所有数据集中在 工具目录\workspace\ 下，目录固定，程序自动创建：

  workspace\images\              采集/导入的原始图片
  workspace\labels\              与 images 同名的标注 .txt（每行: 类ID cx cy w h  或 多边形点）
  workspace\classes.txt          类别清单（类ID 从 0 开始连续，不能跳号）
  workspace\datasets\            生成的数据集
      └─ dataset_001, dataset_002, …         每次生成自动递增编号，绝不覆盖旧数据集
            └─ images\train|val · labels\train|val · data.yaml
  workspace\models\              训练产物（生成的模型）
      └─ Train_001, Train_002, …             每次训练自动递增编号
            └─ train\weights\best.pt         训练输出权重（best.pt）

预训练权重的路径
----------------
基础预训练模型统一放在以下目录（yolo5/8/11/26 的 n/s/m 等），程序下拉框会自动列出：
  工具目录\assets\models\
训练生成在 workspace\models\ 下的 best.pt 不会自动混入预训练下拉；需要复训或
用作推理时，在对应下拉框里手动选择该 best.pt 路径即可。

如何使用（最短链路）
--------------------
1) 截图采集页：采集或导入图片（进入 workspace\images）。
2) 标注页：手动框出目标并选择类别；或直接点「开始自动标注」批量打标。
3) 训练页：点右上「创建数据集」生成 dataset_001；选好基础模型与参数后点「开始训练」。
4) 推理页：选刚训练好的最佳模型进行推理；也可导出为 ncnn / onnx 部署。

技术说明
--------
- 界面：PySide6（Qt for Python，LGPL v3）。
- 引擎脚本以子进程独立运行：annotate_engine.py / data_factory.py /
  train_engine.py / convert_engine.py / infer_engine.py / screenshot.py。
- SAM2 权重自动定位（优先内置 sam2.1_hiera_small.pt）。
- 主题、上次使用的权重等参数会自动记忆（settings.json）。

开源声明
--------
本工具自身代码（src/ 下全部 .py）按 GNU Affero General Public License v3.0（AGPL-3.0）
授权（见 LICENSE.txt）。使用/修改/再分发本工具或基于其生成的作品，必须同样以
AGPL-3.0 开源。许可全文见包内 LICENSE.txt 与 licenses/AGPL-3.0.txt。
本工具为真·离线一体化：已内置 ultralytics 训练/推理库及各 YOLO 官方预训练权重
（V8/V11/V26 的 n/s/m），用户无需联网下载。内置 SAM2 权重遵循其官方 Apache-2.0 许可。
本工具不提供任何网络服务，也不含任何需要额外授权的闭源成果。如果它帮到了你，
欢迎通过「关于」页面的收款码自愿赞助支持开发——赞助纯自愿，不影响任何功能。
集成了以下开源项目（分别遵守各自的许可证）：
- PySide6（Qt for Python，LGPL v3；GUI 基于此构建，与 AGPL 聚合分发）
- ncnn / pnnx（Tencent ncnn 团队，BSD-3-Clause）
- PyTorch（BSD-3-Clause）
- ultralytics（AGPL-3.0；已内置，与主程序同为 AGPL-3.0 组件合并分发）
- SAM2（facebookresearch，Apache-2.0；内置权重）
- scrcpy（Genymobile，Apache-2.0；已内置 V4.1，随包分发）
请在使用与再分发时遵守各自许可证。

商标声明
--------
本工具及 “SGyolo” 品牌与 Ultralytics 及其 YOLO 商标无任何隶属、赞助或授权关系。
本工具使用的 ultralytics 代码与 YOLO 预训练权重均按其官方 AGPL-3.0 许可使用。