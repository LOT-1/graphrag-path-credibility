# Graph-RAG 推理路径可信度评估与优化

信息论课程报告。未来技术学院 郑宜桥（25121628）

本仓库收录课程论文的实验代码、运行记录与配图。实验在 HotpotQA 干扰段开发集的 400 道桥接题上进行，比较两种词面检索链路下的逐跳熵降、留一删句必要性与候选可达性，给出原位替换消融结果，并按逐题概率分布核算信息预算、失败预算与置信度校准。

## 目录

- `src/`：建图、检索、固定阅读器、信息论度量与审计、深度分析脚本
- `results/`：两组链路的逐题记录、覆盖口径审计、相关性、位置替换与深度分析统计
- `requirements.txt`：运行环境依赖

## 数据

HotpotQA 官方 distractor 开发集（CC BY-SA 4.0，https://hotpotqa.github.io/）。抽样种子 42，取 400 道桥接题；候选口径与建图规则见 `src/common.py`。

## 运行

```
python -m pip install -r requirements.txt
python src/run_experiment.py
python src/coverage_and_prior_audit.py
python src/sf_f1_analysis.py
python src/rebuttal_analysis.py
python src/rebuttal_analysis_tfidf.py
python src/robustness_check.py
python src/pos_replacement_ablation.py
python src/deep_analysis.py
python make_compact_figures.py
python make_budget_figure.py
```

`results/` 保存本次运行的全部 JSON 记录。

## 许可

MIT，见 `LICENSE`。
