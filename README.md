# 课堂行为分析工具

课堂监控视频的**抽帧、双视角对齐、坐姿/行为标注**工具。后端 Python（Flask），界面是本地网页（模板在 `templates/`，直接用浏览器打开本地端口）。

标注结果用于训练「多视角学生行为时序识别模型」。操作细节见 **[使用说明.md](使用说明.md)**，本文件只讲怎么跑起来和代码怎么改。

---

## 1. 环境准备

**Python 3.9 及以上**（开发环境为 3.12）。

```bash
pip install -r requirements.txt
```

依赖只有四个：`flask`、`opencv-python`、`pillow`、`numpy`。

**Python 必须带 Tk**，`main.py` 用 Tk 弹控制台窗口。先验一下：

```bash
python -c "import tkinter; print('ok')"
```

报 `ModuleNotFoundError: No module named 'tkinter'` 就换个解释器——Windows 官方安装包和 conda 自带的都有，某些精简版/嵌入式 Python 没有（比如一些打包工具内置的 Python 环境）。

**还需要 ffmpeg**：程序靠它抽帧，`ffmpeg.exe` 必须放在项目根目录（与 `main.py` 同级）。包里没带（140MB+），自己下一个：

- Windows：<https://www.gyan.dev/ffmpeg/builds/> 下载 `ffmpeg-release-essentials.zip`，解压后把 `bin/ffmpeg.exe` 拷到项目根目录
- 或者装了 conda 的话 `conda install -c conda-forge ffmpeg`，然后把生成的 `ffmpeg.exe` 拷过来

程序找 ffmpeg 的顺序是：根目录 `ffmpeg.exe` → 根目录 `ffmpeg` → 系统 PATH，所以放根目录最省事。

## 2. 跑起来

```bash
python main.py
```

会弹一个 Tk 控制台窗口，同时浏览器自动打开功能选择页。**关掉控制台窗口就是停服务。**

只想要其中一块功能，也可以单独起：

```bash
python web_app.py         # 只有抽帧
python annotation_app.py  # 只有标注
```

## 3. 打包成 exe

```bash
build_main.bat            # Windows
bash build_main.sh        # Linux / macOS（交叉打包没试过，别指望）
```

产物 `dist/ClassroomTool.exe`，单文件、无需 Python 环境。打包配置在 `ClassroomTool.spec`——它会把 `templates/` 和 `tcl_tk_libs/` 一起打进去；`tcl_tk_libs/` 不在包里，需要的话先跑 `python copy_tcl.py` 从当前环境拷贝。

> 旧的 `build.bat` 打的是 `web_app.py`（只有抽帧的老版本），已不推荐，留着当参考。

## 4. 目录结构

```
main.py                 # 主入口：Flask 服务 + Tk 启动器，抽帧逻辑也在这个文件里
web_app.py              # 旧版独立抽帧入口（打包成 web_app.exe 的那版）
annotation_app.py       # 标注界面的独立服务
video_sync_tool.py      # 双视角时间对齐与抽帧（独立版，逻辑比 main.py 里那套更全）
copy_tcl.py             # 打包前从当前 Python 环境拷 Tcl/Tk 库
templates/
  launcher.html         # 功能选择页
  index.html            # 抽帧界面
  annotation.html        # 标注界面（前端逻辑全在这，改标注交互主要改它）
tools/                  # 训练 / 评估脚本，与界面解耦，单独跑
使用说明.md              # 完整操作说明（给标注人员看的）
```

## 5. 改代码从哪儿下手

| 想改什么 | 改哪儿 |
| --- | --- |
| 抽帧的采样策略（间隔、窗口） | `main.py` 里的 `filter_str` 拼接处，ffmpeg 的 `select` 表达式 |
| 抽帧界面（按钮、表单） | `templates/index.html` |
| 标注界面的框选、快捷键、标签面板 | `templates/annotation.html`（HTML+CSS+JS 全在一个文件里） |
| 标注数据格式（`annotations/*.json`） | `templates/annotation.html` 的保存逻辑 + `annotation_app.py` 的读写接口 |
| 标签取值（状态/坐姿/不良原因） | `templates/annotation.html` 里 `lp-status`、`lp-posture`、`lp-bad-reason` 三组 radio 的 `data-val`；关键点定义在 `KP_NAMES` / `KP_LABELS` / `KP_BONES` |
| 训练、评估 | `tools/` 下的脚本，直接 `python tools/train_xxx.py` 跑 |

后端路由统一在 `main.py` / `annotation_app.py` 里用 `@app.route` 注册，前端用 `fetch` 调。接口分两组前缀：抽帧是 `/extract/`，标注是 `/annotate/`。改路由前缀时前端要同步改，否则打包后 404。

⚠️ **改标签的 `data-val` 要连坐**：`tools/` 下几乎所有训练和评估脚本都把 `sitting_listening` / `sitting_reading` / `standing` / `left_seat`、`normal` / `bad`、`head_tilt` / `head_down` / `lean_forward` / `side_lean` 这些字符串写死了。改前端标签值，就得把这些脚本一起改，否则旧标注数据和新代码对不上。

## 6. 注意事项

1. **视频文件名不能有中文**，ffmpeg 那条管道处理中文名会出问题
2. `ffmpeg.exe` 必须和主程序同目录（打包后是同 exe 目录）
3. 标注数据自动存到数据目录下的 `annotations/`，不用手动保存
4. 大文件不要提交：`.gitignore` 已排除 `*.mp4`、`*.exe`、`dist/`、`build/`、`*.pt`、标注数据集等
5. 视频、模型权重量都很大，走网盘或移动硬盘传，别走 git
