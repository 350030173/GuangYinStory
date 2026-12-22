# 光阴的故事

从一堆照片里找出**同一个人**从小到大的照片，按时间排好，合成一段成长视频。

Windows 桌面应用，Python + PySide6 + OpenCV（YuNet 检测 / SFace 识别 / LBF 68 点）+ ffmpeg。
所有处理都在本机完成，不上传照片。

## 功能

- **两种找人方式**（界面分开）
  - 参考照片匹配：选 1~5 张目标人物的照片，自动找出全库中同一人。
  - 自动聚类：先按人脸相似度把全库人物分组，再从下拉框里选“人物 1 / 人物 2 …”。
- **三种画面范围**
  - **整张照片（face-movie 风格，叠加式，默认）**：新照片叠在上一次的对齐合成图上，背景/身体逐步累积，最接近 face-movie 的 daniel demo，过渡最顺滑。
  - **整张照片（逐张）**：每张独立显示，背景直接溶解。
  - **人脸特写**：只保留 512×512 的脸部特写。
- **排序依据**：智能（文件名 → EXIF → 修改时间）、文件名日期、EXIF 拍摄时间、文件创建时间、文件修改时间。
- **去重粒度**：不去重 / 同一天 / 同一周 / 同一月 / 同一季 / 同一年；同一时段只保留质量最高的一张。
- **两种视频效果**：face-movie 风格人脸形变（68 点 + 8 个画面锚点、肤色归一化、轻度锐化）、平均脸结尾。
- **CPU / GPU 编码**：生成按钮旁可选“自动 / CPU / GPU”；自动检测 NVENC/QSV/AMF，没有就用 CPU。
- **历史记录 + 增量分析**：分析结果保存在 SQLite；下次打开或重新选择文件夹时检查新增/变化/删除的照片，有新增时提示“增量分析 / 全部重新分析 / 稍后”。
- 序列可手动 **上移 / 下移 / 移除**，视频严格按列表顺序生成。
- 视频中可显示日期（默认开启）和照片文件名（默认关闭）；支持停留时长、过渡时长调节。
- **分析多线程**：自动按 CPU 核心数开 6 个线程并行检测/提特征，大图库明显更快。
- 进度条显示大号深色百分比。
- 内置 ffmpeg，生成 mp4（H.264 / yuv420p），无需额外安装。
- 递归扫描 jpg / jpeg / png / webp / bmp / tif / tiff。

## 目录结构

```
app/
  main.py                 程序入口
  config.py               路径、常量、内置 ffmpeg 查找
  core/
    types.py              Face / Photo / SequenceItem
    dates.py              文件名 / EXIF / 文件时间解析
    quality.py            人脸质量评分（清晰度为主）
    engine.py             YuNet + SFace + LBF 68 点
    morph.py              相似变换、画面锚点、LAB 肤色归一化、锐化
    clustering.py         贪心聚类 + 质心合并
    selection.py          参考匹配 / 聚类选片 / 排序 / 去重
    cache.py              分析结果 SQLite 缓存（增量分析）
    render.py             对齐、Delaunay 形变、交叉溶解、ffmpeg 管道
  ui/
    main_window.py        主界面
    workers.py            QThread 后台任务
    theme.py              暖米色主题
models/                   YuNet / SFace / LBF 模型
bin/ffmpeg.exe            内置 ffmpeg（可选；没有则用 PATH 里的）
testdata/face-movie-demo/ face-movie 的 daniel demo（12 张，仅本地测试）
tools/smoke_demo.py       无界面全链路冒烟脚本
tests/                    单元测试
pytest.ini                测试只收集 tests/
guangyin_onefile.spec     单文件打包配置
guangyin.spec             文件夹打包配置
build.bat                 一键打包单文件 exe
build_onedir.bat          打包文件夹版
GuangYinStory_data/       打包后首次运行自动创建（设置、缓存、输出）
```

## 安装（依赖装在 D:\Python313，不用虚拟环境）

依赖已经装进 `D:\Python313`：

```bat
D:\Python313\python.exe -m pip install -r requirements.txt
```

核对：

```bat
D:\Python313\python.exe -c "import cv2, PySide6, PIL, numpy; print('ok')"
```

源码运行直接双击 `run.bat`（内部使用 `D:\Python313\python.exe`）。

需要的模型（已放在 `models/`）：

| 文件 | 用途 | 来源 |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` | 人脸检测 | OpenCV Zoo |
| `face_recognition_sface_2021dec.onnx` | 128 维人脸特征 | OpenCV Zoo |
| `lbfmodel.yaml` | 68 点关键点（形变用） | OpenCV contrib / GSOC2017 |

如果重新获取，GitHub 直连不通时可走本机代理：

```bat
curl -L -x http://127.0.0.1:7897 -o models\face_detection_yunet_2023mar.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -L -x http://127.0.0.1:7897 -o models\face_recognition_sface_2021dec.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
curl -L -x http://127.0.0.1:7897 -o models\lbfmodel.yaml https://github.com/kurnianggoro/GSOC2017/raw/master/data/lbfmodel.yaml
```

## 运行

双击 `run.bat`，或：

```bat
D:\Python313\python.exe -m app.main
```

## 使用流程

1. 选择照片文件夹。如果有历史记录会先加载；发现新照片时弹出
   “增量分析 / 全部重新分析 / 稍后”。
2. 参考照片模式：先选参考照片（建议 2~5 张，覆盖小时候和成年后的正脸）。
   自动聚类模式：分析后从“人物”下拉框里选一个。
3. 选择排序依据和去重粒度（天 / 周 / 月 / 季 / 年）。
4. 选择画面范围（整张照片叠加式 / 人脸特写）和编码方式；
   按需勾选“在视频中显示日期”（默认开）或“在视频中显示文件名”（默认关）。
5. 点击 **生成视频**；完成后可直接打开视频或输出文件夹。

## 输出文件名与手动换照片

- 默认文件名：`文件夹_YYYYMMDD_序号.mp4`，例如 `daniel_20261027_007.mp4`。
- 切换参考/聚类、排序、去重、画面范围、编码、显示日期/文件名时，序号自动 +1，
  保证不会覆盖已有文件。
- 手动改过输出路径后不再自动改名；换文件夹会恢复自动命名。
- 照片序列里**右键**某张照片 → **换一张…**：
  - 列出同一个人的其他照片，包括被去重过滤掉的同一天/同一周照片；
  - 选中后只替换当前位置，序列顺序不变，视频使用新照片；
  - 也可以右键“打开原图”或“从序列移除”。
- 再次更改排序/去重/模式会重新生成序列，手动替换会被重置。

## 画面范围、视频效果与编码

- **画面范围**
  - 整张照片（face-movie 风格，叠加式，默认）：1280×720；新照片叠在上一次的对齐合成图上，周围保留之前照片，并加一圈白边。
  - 整张照片（逐张）：1280×720，每张独立显示，背景直接溶解。
  - 人脸特写：512×512。
- **视频效果**
  - **人脸形变（face-movie 风格）**：
    - 对齐只用**两只眼睛**做相似变换（缩放 + 旋转 + 平移）：眼睛不会随笑容变化，
      比把嘴角也放进对齐稳定得多；瞳孔位置在每一帧都落在画布同一坐标上；
    - Delaunay 三角剖分使用 **68 点 + 8 个画面锚点**（四角 + 四边中点，
      和 face-movie 的 `get_boundary_points` 一致），让背景/身体跟着脸一起形变，
      而不是只在脸凸包里形变、凸包外硬交叉溶解（那样会出现重影和硬边）；
    - 三角蒙版用 float + `cv2.LINE_AA` 抗锯齿羽化混合（face-movie 的原版做法），
      不再硬贴三角形，避免“碎片/锯齿”；
    - 整段序列先做**人脸肤色归一化**（LAB 空间 Reinhard 迁移到序列中位数，
      只作用于人脸凸包附近），不同年代照片的亮度和色温不会一帧一帧跳；
    - 过渡帧加轻微高斯模糊后再**轻度锐化**（Unsharp Mask），压住重影又找回细节；
    - 叠加式模式下，形变只在下一张照片覆盖的区域生效，其余保留已经累积的背景，
      避免整幅画面变成半透明重影。
  - **平均脸结尾 average**：正常播放后，叠化到所有对齐照片的平均图并停留 2 秒。
  - 只保留以上两种，不再提供淡入淡出/推近/擦除。
- **编码方式**（生成按钮旁）
  - **自动（默认）**：探测 NVENC / QSV / AMF，有可用硬件编码就用 GPU，否则 CPU。
  - **CPU**：libx264，文件通常更小。
  - **GPU**：强制硬件编码；没有可用编码器会明确报错。
  - 注意：人脸检测、对齐和形变计算本身仍用 CPU；GPU 只加速最后一步 H.264 编码。
  - 本机实测编码（3 张、1280×720 短片段）：CPU 约 0.75 秒，GPU 约 0.64 秒；差距不大，因为形变/对齐是 CPU。GPU 文件通常更大，追求小文件可选 CPU。
  - 内置 `bin/ffmpeg.exe` 是 6.1.1 full build，兼容 GTX 960 + 560 驱动；系统里的 ffmpeg 9.0 要求更新的 NVENC API，无法在这台机器上用 GPU。
- **开始分析（找脸/特征）：多线程 CPU**
  - 界面“开始分析”旁边显示“CPU 多线程（推荐）”；GPU 项保留但禁用。
  - 每张照片的检测/提特征互相独立，现在用 6 个线程并行处理（每个线程独立的 FaceDetectorYN/SFace 实例）。大图库约 1.5 倍加速；十几张的小批量会自动退化为单线程，避免多载入几次模型的固定开销。
  - 本机实测：1030 张演示图库（含聚类/日期）约 50 秒；12 张约 0.7 秒。
  - 为什么不用 GPU：当前 OpenCV 预编译版不是 CUDA 版；虽然检测到 GTX 960 支持 OpenCL，但 OpenCV 的 OpenCL 卷积 kernel 在这张卡上编译失败（`-cl-no-subgroup-ifp` 不支持），`DNN_TARGET_OPENCL` 反而更慢。真要走 GPU 需要换 CUDA 版 OpenCV 或 ONNX Runtime GPU，并重写检测管线。
  - GPU 在“生成视频”阶段是有用的：形变在 CPU 上算，H.264 编码走 NVENC，两者通过管道并行。

## 形变质量：复现 face-movie，并补上它观感上最关键的几点

face-movie 的流程是：`align.py` 用 dlib 68 点的眉毛/眼睛/鼻子/嘴角做 Procrustes
对齐，`main.py` 再取 **68 点 + 8 个画面锚点**（四角 + 四边中点）做 Delaunay 形变。
本项目复现了这些做法，并针对“过渡帧两张脸对不齐、重影、肤色跳变”补了几点：

1. **只用两只眼睛做相似变换**：眼睛的位置和角度不随笑容变化，嘴角、鼻尖会。
   把它们放进对齐会让每张脸的缩放/旋转轻微抖动，形变时眼睛边上出现重影。
   现在瞳孔中心、眼距在每一帧都落在画布同一坐标上，鼻尖/嘴角交给 68 点形变去对齐。
2. **68 点 + 8 个画面锚点**：只在脸凸包里形变、凸包外交叉溶解，会在凸包边缘
   留下硬边和头发的重影。加上画面锚点后，整个画面跟着脸一起平滑形变
   （face-movie 原版就是这么做的，之前的版本漏了）。
3. **人脸肤色归一化**：在 LAB 空间把每张脸的颜色向序列中位数靠拢
   （只作用在人脸凸包附近，背景不动）。不同年代、不同光源的照片，
   过渡时不会一帧偏黄一帧偏蓝。
4. **叠加式过渡只在新照片区域形变**：形变结果只覆盖下一张照片的有效区域，
   其余部分保留已经累积的背景，避免整幅画面被交叉溶解成半透明。
5. **模糊 + 轻度锐化**：过渡帧先做轻微高斯模糊压住重影，再做 Unsharp Mask
   找回被重采样磨掉的细节，比单纯糊或单纯锐化都更接近 face-movie 的观感。

推荐设置：画面范围 = 整张照片（face-movie 风格，叠加式），
停留 = 0.2~0.8 秒，过渡 = **1.0~1.5 秒**，编码 = 自动。
新 demo `output/demo_morph_v2.mp4` 就是用这套管线生成的。

> 过渡不是越长越好：2 秒以上的交叉溶解会让两张脸的重影持续很久。
> 除了调短过渡时长，把侧脸、模糊、夸张表情的照片从序列里移除，效果最明显。

还可以再进一步（未实现，按收益排序）：

- **换 68 点模型**：`lbfmodel.yaml` 是比较老的模型，侧脸/小脸会抖。换 dlib 68 点、
  InsightFace 106 点或 MediaPipe FaceMesh，对应点会稳定很多；
- **稠密光流**：头发、肩膀用 DIS/Farneback 光流形变，而不是纯交叉溶解；
- **人脸分割**：用分割掩膜把脸/脖子单独融合，背景彻底不参与溶解。

## 历史记录与增量分析

- 分析结果保存在 `analysis_cache.db`（SQLite），**按文件夹分别记录**。
  - 源码运行：项目根目录。
  - 打包版：`GuangYinStory.exe` 旁边的 `GuangYinStory_data\analysis_cache.db`。
- 下次打开程序（自动检查上次文件夹）或重新选择文件夹时：
  - 路径不在缓存中 → **新照片**；
  - 修改时间或文件大小变化 → **有变化**，重新检测；
  - 文件已删除 → 从缓存清理。
- 发现新照片/变化时提示：
  - **增量分析**：只检测新增/变化的照片，旧照片直接复用。
  - **全部重新分析**：忽略缓存重新检测全部（也可用菜单“文件 → 全部重新分析”）。
  - **稍后**：先展示历史结果；之后点“开始分析”仍会增量检测。
- 每次点“开始分析”都会重新扫描文件夹，所以应用打开期间新增的照片也能发现。
- 缓存保存人脸框、5 点、128 维特征、质量分和日期信息，不上传；删除 `analysis_cache.db` 即可清空历史。
- 算法结构变化时会自动作废旧缓存（`CACHE_VERSION`）。

## 排序与去重规则

- 每条照片记录日期、来源、精度（day / month / year）。
- 排序按日期升序；日期未知的排在最后。
- 去重粒度（单选）：
  - **同一天**：只有日期精确到日才参与；只有年/月的照片保持原样。
  - **同一周**：ISO 周（周一到周日），需要精确到日。
  - **同一月**：日期精确到日或月即可。
  - **同一季**：1-3 / 4-6 / 7-9 / 10-12 月，需要精确到日或月。
  - **同一年**：任何已知年份都参与。
  - **不去重**：全部保留。
- 日期精度不足以判断所选粒度时，这张照片不会被合并（避免误删）。
- 同一时段里按质量分选一张：
  - 45% 人脸清晰度（对齐后 112×112 的 Laplacian 方差）
  - 25% 人脸面积占比
  - 15% 检测置信度
  - 15% 正脸程度（滚转角 + 鼻尖偏移）
- 如果文件名里的日期和 EXIF 冲突，按你选的“排序依据”优先；缺失时自动往后回退。

## 阈值怎么调

- **匹配阈值**（参考照片模式）：SFace 余弦相似度，默认 `0.60`。同一个人跨年龄相似度会下降；匹配不到时降到 `0.50`，误配多时升到 `0.65`。
- **聚类阈值**（自动模式）：默认 `0.60`。越低越容易把同一个人不同年龄合成一组，也越容易误合并其他人。
- 参考照片只用一张时，小时候和成年后的照片可能匹配不上；**建议两张以上**（例如一张童年 + 一张成年）。

## 测试

```bat
D:\Python313\python.exe -m pytest -q
D:\Python313\python.exe tools\smoke_demo.py          :: 冒烟测试
D:\Python313\python.exe tools\smoke_demo.py --morph  :: 额外测试 3 张形变
```

- 单元测试包括：日期解析、天/周/月/季/年去重、日期精度不足时不误合并、聚类、SQLite 缓存往返。
- 已生成的 demo：`output/demo_morph_v2.mp4`（整张照片叠加式 + 68点/8锚点形变 + 肤色归一化 + 羽化/锐化，1280×720，12 张、11 段形变、24.4 秒（停留0.2/过渡2.0），face-movie 风格）。
  - 旧版对照：`output/demo_morph_full.mp4`。
- 抖音展示视频：`promo/光阴的故事_抖音展示_1080x1920.mp4`（33.2 秒，1080×1920，无音频；发布时加背景音乐）。
  - 演示图库：`promo/demo_library`（1030 张合成演示图库）。
  - 分镜/截图/片段：`promo/scenes`、`promo/shots`、`promo/clips`。
  - 演示图库是合成的，发布前请换成自己拍摄/有授权的照片。
- demo 的原始文件名含有 Windows 不允许的 `:`（如 `2000:01.jpg`），已提取并改名为 `2000_01.jpg`，排序不变。

## 打包成 exe

### 单文件（推荐给别人用）

双击 `build.bat`，或命令行运行：

```bat
build.bat
```

- 使用 `D:\Python313\python.exe`，安装依赖后由 PyInstaller 输出到
  `dist_single\GuangYinStory.exe`。
- 这个目录最终只有 `GuangYinStory.exe` 一个文件；分发时只复制这个 exe。
- 首次运行会在 exe 旁边自动创建 `GuangYinStory_data\`：
  - `app_settings.ini`：设置；
  - `analysis_cache.db`：历史记录；
  - `output\`：生成的视频。
- 单文件每次启动会把内置资源解压到临时目录，首次启动比文件夹版慢几秒；
  exe 体积也较大。
- 自检：
  ```bat
  dist_single\GuangYinStory.exe --smoke-test
  ```
  成功返回 0；失败会在 exe 旁生成 `smoke_error.txt`。

### 文件夹版

双击 `build_onedir.bat`：

- 输出 `dist\GuangYinStory\`，分发时要复制**整个目录**（含 `_internal`）。
- 数据同样在 exe 旁的 `GuangYinStory_data\`。
- 启动比单文件快。

### 要复制什么给别人？

- **单文件版**：只复制 `GuangYinStory.exe`。
- **文件夹版**：复制整个 `dist\GuangYinStory` 目录。
- 两种版本都不需要额外带模型 / ffmpeg；已打包进去。
- 把 exe 放在可写目录（如 `D:\光阴的故事\` 或桌面），不要放
  `Program Files` 下，否则 `GuangYinStory_data` 可能写不进去。

## 技术说明与限制

- **不使用 dlib / face_recognition**：Python 3.13 Windows 没有 dlib 轮子，需要 VS 编译；改用 OpenCV 的 YuNet + SFace + FacemarkLBF。
- **中文路径**：OpenCV 在 Windows 上无法直接用中文绝对路径加载 ONNX。程序启动时切到资源目录，模型始终用 ASCII 相对路径 `models/xxx.onnx`；ffmpeg 输出先写 ASCII 临时名，再重命名为中文名。
- 形变需要 68 点；LBF 检测失败、或关键点几何明显不合理（眼距太小、鼻子/嘴跑到眼睛上方）的那一对会自动回退为淡入淡出。
- **整张照片模式的分辨率固定为 1280×720**，人脸特写为 512×512。
- 性能参考：整张照片（叠加式）12 张、停留 0.2 秒 / 过渡 2.0 秒，视频时长 24.4 秒；本机 CPU 形变 + GPU 编码约 **20 秒**（旧版约 2.5 分钟）。提速来自三处：每段过渡只构建一次稠密坐标图、逐帧改用 `cv2.remap`；叠加混合改用 `cv2.blendLinear`；分析改为 6 线程。人脸特写（512×512）会更快。
- 超大照片：已解除 Pillow 默认的 1.79 亿像素限制，JPEG 会在解码阶段先降采样；单张损坏/超过 6 亿像素的图片会被跳过并在分析结束后提示，不会中断整批分析。
- **历史缓存按文件夹记录**：照片修改时间或文件大小变化会触发重新检测；想强制全部重来用“文件 → 全部重新分析”。删除 `analysis_cache.db` 可清空所有历史（打包版在 `GuangYinStory_data\` 里）。
- GPU 只加速 H.264 编码；人脸检测、对齐、形变仍然用 CPU。当前 OpenCV 预编译包不是 CUDA 版，所以做不到全流程 GPU。
- 自动聚类对上千张照片会偏慢（贪心 O(人脸数 × 簇数)）。超大图库建议先用参考照片模式，或后续接入向量索引。
- 不估计年龄，只按照片日期排序；照片日期不准时，请用“文件名日期”或手动上移/下移。
- 一张照片里有多张脸时，参考模式选“最像参考照片”的那张；聚类模式选“该人物中质量最高”的那张。

## 许可与隐私

- 本项目的代码为原创实现。参考了 [face-movie](https://github.com/andrewdcampbell/face-movie)（GPL-3.0）的形变思路和 [myPhotos](https://github.com/ancaferro/myPhotos)（无 LICENSE）的桌面应用思路，**未复制其代码**。
- `testdata/face-movie-demo/` 来自 face-movie 仓库，仅用于本地演示/测试；对外分发时请遵守其 GPL-3.0 许可。
- `bin/ffmpeg.exe` 是 Gyan.dev 的 **6.1.1 full build**（GPLv3），选它是因为兼容 GTX 960 的 560 驱动；系统里的 ffmpeg 9.0 要求更新的 NVENC API。对外分发时请附带 ffmpeg 的许可与源码获取方式，或替换成 LGPL 构建；仅自己使用则不受影响。
- 所有照片与人脸特征只在本机内存中处理，不联网、不上传。

## 双平台同步（Gitee + GitHub）

本仓库同时推送到两个平台：

| 平台 | remote | 地址 |
| --- | --- | --- |
| Gitee | `origin` | https://gitee.com/wesleyxu123/guang-yin-story |
| GitHub | `github` | https://github.com/350030173/GuangYinStory |

两个平台的 `main` 与 `master` 分支始终保持同一个提交。

### 日常使用

- **上传.bat** —— 提交本地改动并推送，**先 Gitee 再 GitHub**。双击后按提示输入本次更新说明即可。
- **下载.bat** —— 拉取远端更新，**先 Gitee 再 GitHub**，合并到当前分支。
- **发布.bat** —— 把 `dist_single\GuangYinStory.exe` 发布到两边的 Release（exe 不进 Git 仓库）。

底层逻辑在 `tools/sync_push.py`、`tools/sync_pull.py`、`tools/publish_release.py`，
`.bat` 只负责定位 Python 并调用它们（优先用 `D:\Python313\python.exe`，否则用 PATH 里的 python）。

### 大文件说明

GitHub 单文件硬限制 100 MB，Git LFS 免费额度 10 GiB（超出即按量计费）。因此：

- **代码、模型走 Git 仓库**：`models/lbfmodel.yaml`（53.8 MB）在 GitHub 允许范围内，
  只是会有一条超过 50 MB 的警告，不影响推送。
- **exe 走 Release**：GitHub Release 资产上限 2 GiB 且不占 LFS 配额；
  Gitee 发行版单附件上限 100 MB、仓库附件总量 1 GB，所以 Gitee 侧自动拆成
  `GuangYinStory.exe.001/.002/...` 分卷，合并命令写在发行说明里。
- `dist_single/`、`build_single/`、`bin/ffmpeg.exe` 已在 `.gitignore` 中，不进仓库。
  历史里曾经误提交过这些大文件，已用 `git filter-branch` 重写历史清除
  （仓库体积 603 MB → 84 MB），两个平台都做了强制推送。

### 发布 exe 需要令牌

Gitee 和 GitHub 的 Release 都要用 API 上传，需要各自的访问令牌。
在项目根目录建 `release_token.txt`（已被 `.gitignore` 忽略，不会提交）：

```
GITEE_TOKEN=你的gitee私人令牌
GITHUB_TOKEN=你的github令牌
```

- Gitee 令牌：https://gitee.com/profile/personal_access_tokens ，勾选 `projects` 权限
- GitHub 令牌：https://github.com/settings/tokens ，勾选 `repo` 权限

也可以用环境变量 `GITEE_TOKEN` / `GITHUB_TOKEN` 代替文件。

---

## 目录结构补充

```
tools/sync_push.py       上传：提交 + 先 Gitee 后 GitHub 推送
tools/sync_pull.py       下载：先 Gitee 后 GitHub 拉取合并
tools/publish_release.py 发布 exe 到两平台 Release（Gitee 侧自动分卷）
上传.bat / 下载.bat / 发布.bat   双击入口
```
