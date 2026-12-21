# 迁移记录（2026-12-21）

本仓库原属 `classroom_sitting_posture_analysis` 项目内的子目录
`label_tool_src_20261201/label_tool/`，于 2026-12-21 整体迁出到
`C:\Project\label_tool\`，独立成仓。

## 来源

- 原仓库：`C:\Project\classroom_sitting_posture_analysis`（remote: `GZHAR/classroom_sitting_posture_analysis`）
- 原仓库迁出前的 HEAD：`fbb3e52`（master）
- 原路径：`label_tool_src_20261201/label_tool/`
- 原仓库中涉及该路径的提交（旧哈希 → 本仓库新哈希，经 `git filter-branch --subdirectory-filter` 抽取，仅保留该子目录的历史）：
  - `e0f500a` 12.1 → `e0e3cb2`
  - `8908cba` label tool update → `ca159d2`
  - `f120510` exp23_25 → `478444e`
  - `2783245` 整理：README 项目计划 + AGENT 守则、exp 口径修正、目录瘦身、第三方源码移出 → `a29ea2a`

## 变动

- 原仓库所有提交中的 `label_tool_src_20261201/` 路径已从历史中抹除，工作区里的 `label_tool_src_20261201/` 目录已删除。
- 原仓库 `docs/项目还原说明.md`、`old_result/docs/18_项目交接与入门文档.md`、
  `old_result/docs/19_项目现状详细文档.md` 中指向旧路径的描述已同步改为指向本仓库。
- 本仓库未跟踪 `models/`（`student_det.onnx`，约 10 MB）与打包产物 `dist/`、`tcl_tk_libs/`，与迁移前的忽略口径一致。
- 原仓库改写前的完整备份（bundle）：`C:\Project\_backup\cls_before_label_tool_purge_20261221.bundle`。