# 异形货物装箱工作台

用于扫描异形货物、重建三维模型并规划装箱和装柜的桌面应用。可以使用内置模拟示例体验装箱流程，也可以通过 Record3D 采集 RGB-D 数据。

## 启动

在项目根目录打开 Windows PowerShell，创建 Python 3.10 环境并启动工作台。

```powershell
conda create -n packing-studio python=3.10
conda run -n packing-studio python -m pip install -r requirements.txt
conda run --no-capture-output -n packing-studio python -m packing_studio
```

设置好 Conda 环境后，在资源管理器中双击 `异形货物装箱工作台.lnk` 或 `启动工作台.cmd` 即可启动。请把两者放在项目根目录。启动脚本会优先使用已有的 `learning3d` 环境，否则使用 `packing-studio`。

内置模拟示例可以直接运行。实拍分割需要在项目根目录创建 `weights/` 并将 MobileSAM 权重保存为 `weights/mobile_sam.pt`。文件的 SHA-256 为 `6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f`。[下载 MobileSAM 权重](https://github.com/ChaoningZhang/MobileSAM/raw/f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights/mobile_sam.pt)

MobileSAM 自动选择 PyTorch 可用的 CUDA 或 Intel XPU 设备，也支持 CPU。配置 Intel XPU 时，可从官方 XPU 索引安装对应的 PyTorch 和 TorchVision，例如 `conda run -n packing-studio python -m pip install torch==2.9.1+xpu torchvision==0.24.1+xpu --index-url https://download.pytorch.org/whl/xpu`。Windows 下使用上面的 `conda run` 启动命令加载环境内的 SYCL 运行库。

启用 Cutie 预览跟踪时，安装以下依赖并将权重保存为 `weights/cutie-small-mega.pth`。[下载 Cutie Small Mega 权重](https://github.com/hkchengrex/Cutie/releases/download/v1.0/cutie-small-mega.pth)

```powershell
conda run -n packing-studio python -m pip install "hydra-core>=1.3.2,<1.4" "einops>=0.6,<1"
conda run -n packing-studio python -m pip install --no-deps "cutie @ git+https://github.com/hkchengrex/Cutie.git@ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a"
```

## 使用手机扫描

1. 用数据线连接 iPhone，解锁手机并信任电脑。在 Record3D 设置中开启 USB Streaming。
2. 将货物稳放在平整桌面上，让碗口、拱口和通孔保持可见。连接 Record3D USB 后，在左侧画面拖框包住物体或直接点选主体。Shift 点击可补选漏掉的部位，Ctrl 点击可减选识别出的部位，Ctrl 拖框可直接减去框内区域。检查高亮轮廓后点击“确认目标”，也可点击“换一帧”重新选取。
3. 保持货物静止，手持手机环绕拍摄。至少两个视角应看见物体底部及其周围桌面。取景宽度以点选位置为中心，应覆盖整件货物并留出一些桌面。左侧默认叠加相机帧的目标网格，可用“网格叠加”开关切回原始画面。Cutie 从首帧掩膜开始跟踪，接收精细建模中通过校验的 MobileSAM 掩膜作为校正。跟踪丢失时暂时显示相机原图。右侧显示多视角融合后的网格，随建模更新。
4. 点击“完成扫描并保存”。每件货物保存在 `data/` 下，包含彩色 PLY 和可回放的 RGB-D 关键帧。完成曲面拟合后会一并保存贴图网格和三维材料体素。使用 `--data-dir` 可指定另一个目录。

实扫点云使用 iPhone 同一帧拍到的 RGB。装箱预览按规划姿态显示闭合贴图网格。尚无三维材料体素的旧货物仍以点云显示。

扫描期间相机采集、MobileSAM 图像编码、精细分割、配准和 TSDF 融合交叠运行。点击“完成扫描并保存”后，程序处理剩余关键帧、检查回环并拟合闭合曲面。回环校正改变位姿时，程序按校正后的位姿重新融合。实测网格贴图与闭合曲面拟合可同时进行。贴图根据每个三角面可见的关键帧投影，USB 新扫描会在所存关键帧中保留原图分辨率的 JPEG。旧录像用已有的 RGB。

离线建模按深度支持度和三角簇面积清理碎片。工作台默认显示实测贴图 `observed.obj`，可切换到闭合网格检查拟合曲面。原始深度保护已看到的碗腔、拱下空间和通孔，桌面高度约束拟合结果的最低位置。通过闭合检查的网格写入 `model.obj`，同一网格的三维材料占用保存在 `material.npz`。融合体素默认 3 mm。参考 [Open3D 曲面重建](https://www.open3d.org/docs/release/tutorial/geometry/surface_reconstruction.html) 和 [VTK Flying Edges](https://vtk.org/doc/nightly/html/classvtkFlyingEdges3D.html)。

“建模质量”提供快速（最多 48 帧）、均衡（最多 80 帧）和完整（全部关键帧）。快速和均衡档会将精细分割分散到扫描过程，实拍留一部分额度在停扫后补选末段视角，已知长度的录像按时间均匀选帧。原始录像仍可完整回放。扫描期间进度条显示已处理和已存档帧数。停扫后显示精分割与融合、回环、曲面拟合、贴图和保存的阶段进度。无线接收所用的浏览器临时文件放在项目数据目录的 `.runtime` 中。

TSDF 融合在支持 CUDA 的 Open3D 构建上使用 CUDA，否则由 CPU 执行。MobileSAM 和大批量装箱碰撞计算可通过 PyTorch 使用 Intel XPU。

### Wi-Fi 连接

1. 在 iPhone 上使用 Record3D 1.11 或更新版本，并启用其 Wi-Fi Streaming 扩展。让手机和电脑连接到能互相通信的同一个局域网。
2. 在 Record3D 的 Settings → Live RGBD Video Streaming 中选择 Wi-Fi，回到录制页面点红色录制键，记下手机显示的局域网地址。一个无线流一次可由一个接收端打开。
3. 在工作台选择「iPhone 实拍 · Record3D Wi-Fi」，填写手机地址，点击「无线连接并扫描」。再在左侧画面点选并确认目标。

电脑需要 Edge 或 Chrome 以接收 WebRTC。手机端的 Wi-Fi 流使用有损深度编码，测量尺寸优先使用 USB。参见 [Record3D Wi-Fi 文档](https://github.com/marek-simonik/record3d-simple-wifi-streaming-demo)。

在 3D 视窗可实时调整点大小、显示密度和圆点／方点。开始或回放扫描前可设置 TSDF 融合体素和深度一致性。更小的体素可保留更细的几何，同时需要更多计算和内存；更严格的一致性会过滤更多散点，也可能减少稀疏区域。USB 回调、相机预览和重建速率分别统计，直播融合优先处理最新可用帧，录像回放逐帧处理。

### 重建已有扫描

选中货物，将采集来源切换为“回放所选货物的扫描”，点击“开始回放”并点选确认目标。重建将以新货物保存。工作台会提示桌面验证失败，并将底面异常的旧模型标为“需重建”。MobileSAM 跟踪已确认的目标，Open3D 将保留的深度和 RGB 融合进 TSDF 体积，再根据多视角的深度一致性过滤散点。参考 [iPhone + Open3D 重建项目](https://github.com/ylabo0717/iPhone-3D-Reconstruction) 和 [Open3D TSDF 集成示例](https://www.open3d.org/docs/release/tutorial/t_reconstruction_system/integration.html)。

### 删除货物

在货物列表中选中一项，点击“删除货物”。确认后，模型和扫描帧会一起移到项目数据目录下的 `.trash`，已有装箱结果需要重新计算。要恢复货物，退出程序后将该货物目录移回数据目录，再重新打开工作台。

## 运行示例

依次扫描 L 形货物和小货物两个模拟示例，再切换到“装箱”。在容器内尺寸为 260 × 230 × 180 mm 时，预计两件都能装入。点击“计算装箱方案”查看货物在容器中的最终位置和姿态。结果可以导出为 JSON。

在“装箱”页设置每种货物的数量，填 0 可跳过。计算完毕后点击“播放装入动画”，按规划顺序查看每件货物沿平移路径进入箱子。导出的 JSON 包含各件货物的最终姿态和平移动画偏移量。

点“碰撞阈值”可设置全局重叠容差，或取消某种货物的“跟随全局”并给它单独设值。两件货物允许的重叠体素数等于较小件的占用体素数乘以两者中较大的百分比后向下取整。默认 0%。阈值同时用于摆放和入箱路径检查，箱壁仍按原尺寸检查。设置保存在当前项目数据目录，并随装箱结果导出。

### 标准集装箱

1. 在“装箱”计算一个打包方案，点击“保存为装柜箱型”，填写箱体外尺寸。箱型和箱内货物布局会保存在项目数据目录的 `cartons.json`，重开工作台后可继续选择。
2. 在“集装箱”页选择 20GP、40GP、40HC 或 45HC，并设置各箱型的数量。界面显示所采用的参考内尺寸。
3. 点击“计算装柜方案”，查看箱体摆放、已装和未装数量及容积利用率。“查看箱内货物”可按装入编号透视查看一箱的内容。也可播放装柜动画或导出包含两级摆放坐标的 JSON。

装柜按毫米计算直角摆放和堆叠，比较多种分区与填充顺序，选取已装体积最大的结果。集装箱动画采用开顶视角，展示堆叠顺序。

装箱页搜索货物的三维位置和旋转姿态，用三维材料体素检查重叠，并检查每件货物能否保持目标朝向从箱口沿体素网格移入。这个检查允许在三轴上改变平移方向，精度取决于装箱网格。导出的 `placements` 按放入顺序列出货物，`origin_mm` 和 `rotation_matrix` 把货物本地坐标变换到箱内坐标。已有货物可回放重建以生成三维材料体素。

点击“自动生成最小箱子”时，程序先构造一个能容纳全部有效货物的可行箱体，再尝试多种长宽高比例，并对候选布局执行两件货物联合重排。程序保留找到的最小可行方案，三边尺寸会回填到容器尺寸输入框，可继续手动调整后重新规划。

装箱用 Numba 编译旋转姿态的体素化计算。三件及以上货物的搜索可用最多四个 CPU 线程并行评估同一层的摆放分支，共用体素频谱缓存。小批次碰撞计算在 CPU 上进行，达到体素规模及批量门槛时自动调用 PyTorch 的 CUDA 或 Intel XPU。搜索接受的摆放仍用布尔占用网格复核重叠并验证入箱路径。装箱进度条显示姿态筛选、摆放搜索和入箱路径生成等阶段，装柜进度条显示已比较的分区与堆叠方案。

保存或加载旧模型时，工作台会按 4 mm 体素聚类保留最大三维连通主体，游离点不会参与预览、尺寸网格和装箱计算。彩色 PLY 和贴图网格仍保留原始颜色。实物验证时应考虑扫描和离散化带来的尺寸误差。
