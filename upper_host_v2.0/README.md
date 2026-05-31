# OrbbecUpperHost

独立上位机原型，不修改现有 Orbbec 示例程序和源代码。

## 当前第一版

- 可扫描 K4A/Femto Bolt 相机，并启动实时 depth 点云预览。
- 实时点云会尝试读取 `rotated_new.txt`，按相机序列号显示旋转/平移后的合并点云。
- 可打开 `.pcd` 点云文件并做轻量预览。
- 提供旋转、缩放、重置视角。
- 预留设备控制区、滤波参数区、标点/裁剪流程区和日志区。
- 后续可以把实时相机采集、滤波标点、ICP/旋转配准逐步封装进来。

## 构建

```powershell
cd E:\Orbbec\OrbbecUpperHost
.\scripts\build.ps1
```

生成程序一般位于：

```text
E:\Orbbec\OrbbecUpperHost\build_live\Release\OrbbecUpperHost.exe
```

如果直接运行 exe 提示缺 Qt DLL，可以用：

```powershell
cd E:\Orbbec\OrbbecUpperHost
.\scripts\run.ps1
```

## 建议路线 A 迭代

1. 先把离线 PCD 可视化做好，用来检查三视角旋转、ICP 前后和 merged 后的点云。
2. 加入 picking list 标点面板，做到点云上直接选点并保存阈值文件。
3. 把现有滤波逻辑封装成独立模块，GUI 改参数后可以一键预览结果。
4. 接入 Orbbec/K4A 实时预览，只读 SDK，不改旧拍摄程序。
5. 最后做发布版打包，把 Qt 运行库、配置文件和新上位机一起拷走。
