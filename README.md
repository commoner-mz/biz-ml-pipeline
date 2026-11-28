# biz-ml-pipeline（业务机器学习全链路示例）

> 当前版本：v1

面向业务场景的机器学习落地示例项目，覆盖「数据 → 特征 → 训练评估 → 线上监控」的最小闭环。
既用于练习 Git / GitHub 协作流程，也演示机器学习工程中的关键实践。

## 与岗位职责的对应

| 职责 | 本项目落点 |
| --- | --- |
| 1. 模型全链路落地 | `run_pipeline.py` 一键跑通数据处理、特征工程、训练、评估、监控 |
| 2. 数据流水线与线上问题 | `src/data.py` 样本去重、分层划分；训练侧样本权重处理不均衡；标准化只在训练集 fit 防泄露；`src/monitor.py` PSI 检测数据漂移 |
| 3. 业务模型开发 | `src/train.py` LogisticRegression 基线 + HistGradientBoosting（与 LightGBM 同思路，可平滑替换 XGBoost / LightGBM / PyTorch） |
| 4. MLOps 实验与监控 | 实验参数/指标写入 `experiments/experiments.jsonl`（MLflow 风格轻量记录，可换 MLflow）；PSI 漂移报告 |
| 5. 跨团队协作 | README / CHANGELOG 约定版本与变更记录，便于与产品、后端、数据团队对齐 |

## 快速开始

```bash
pip install -r requirements.txt
python run_pipeline.py
```

运行后产出（均已 gitignore，不入库）：

- `data/train.csv`、`data/valid.csv`：清洗划分后的数据集
- `models/model.joblib`、`models/scaler.joblib`：最优模型与特征变换
- `experiments/experiments.jsonl`：实验记录

## 目录结构

```text
biz-ml-pipeline/
├── run_pipeline.py      # 流水线入口
├── src/
│   ├── data.py          # 数据生成、清洗、分层划分
│   ├── features.py      # 衍生特征 + 标准化 Pipeline
│   ├── train.py         # 训练、评估、实验记录、模型保存
│   └── monitor.py       # PSI 数据漂移检测
├── requirements.txt
├── CHANGELOG.md
└── .gitignore
```

## 设计要点

- **样本不均衡**：正样本占比约 8%，用样本权重（正样本权重 = 负/正比例）处理，不盲目过采样。
- **防数据泄露**：标准化器只在训练集上 fit，验证集只做 transform；训练/验证分层划分。
- **数据漂移**：PSI < 0.1 稳定；0.1 ~ 0.25 轻度漂移；> 0.25 显著漂移，应触发排查或重训。
- **实验管理**：每次训练追加一条 JSON 记录（时间、参数、指标），生产环境可替换为 MLflow。

## 后续路线（v2+）

- 模型服务化（FastAPI / ONNX），压测线上推理时延与吞吐量
- 效果衰减监控与 A/B 测试框架
- 接入真实业务数据源与特征平台
