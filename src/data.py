"""数据处理模块：生成业务模拟数据，清洗并分层划分训练/验证集。

对应岗位职责 1/2：数据集清洗、样本筛选。
不均衡问题先如实统计正样本占比，再在训练侧用样本权重处理，而不是盲目过采样。
"""
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def build_dataset(n_samples=6000, random_state=42):
    """生成不均衡二分类模拟数据（正样本约 8%），模拟真实业务标签分布。"""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=12,
        n_informative=6,
        n_redundant=2,
        weights=[0.92, 0.08],
        flip_y=0.01,
        random_state=random_state,
    )
    cols = [f"f{i:02d}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    df["label"] = y
    # 清洗：剔除重复样本，模拟线上日志去重
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def split_and_save(df):
    """分层划分，保证训练/验证集正负比例一致；落盘为 CSV。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train, valid = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=42
    )
    train.to_csv(DATA_DIR / "train.csv", index=False)
    valid.to_csv(DATA_DIR / "valid.csv", index=False)
    pos_rate = float(df["label"].mean())
    print(f"[data] 样本数={len(df)} 正样本占比={pos_rate:.2%}（不均衡，训练时用样本权重处理）")
    return train, valid


if __name__ == "__main__":
    split_and_save(build_dataset())
