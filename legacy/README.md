# legacy/ — 早期探索脚本

本目录是 benchmark 框架成型前的探索性脚本，已被 `benchmark/` 包取代，保留备查。
不建议在新工作中依赖这些文件。

| 文件 | 原用途 | 现替代 |
|---|---|---|
| `run_extrapolation.py` | 调 NF2 跑 SHARP 外推 | `benchmark/runners/nf2.py` |
| `simple_analytic_module.py` | NF2 解析场 DataModule 简化版 | `benchmark/data.py` + NF2 loader |
| `run_analytic.py` | 生成解析场切片 | `benchmark/data.py::make_analytic_field` |
| `inspect_dataset.py` | 探查 NF2 dataset | — |
| `load_sharp_data.py` / `utils.py` | SHARP FITS 加载（含重复代码） | 将整合进 benchmark 的 SHARP 数据接口（进行中） |
| `download.py` | 数据下载 | — |
| `sharp_config.yaml` | NF2 SHARP 配置模板 | — |
