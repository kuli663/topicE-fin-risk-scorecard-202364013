# -*- coding: utf-8 -*-
"""AI纠错补充实验：随机切分 vs 按时间切分（种子20261015）—— 202364013 李昊楠"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score, confusion_matrix
import importlib.util, sys

# 复用 pipeline 的特征与预处理逻辑
spec = importlib.util.spec_from_file_location("pl", r"C:/Users/Lenovo/WorkBuddy/2026-12-07-18-28-57/work/pipeline_lib.py")

SEED = 20261015
BASE = r"C:/Users/Lenovo/WorkBuddy/2026-12-07-18-28-57/work/unzipped/期末大作业交付包_23级大数据（金融大数据分析方向）班/23级大数据（金融大数据分析方向）班"
RAW = os.path.join(BASE, "01_题目素材包/题目E_上市公司财务风险预警与可解释记分卡/90_原始数据")

ci = pd.read_csv(os.path.join(RAW, "company_info.csv"))
fp = pd.read_csv(os.path.join(RAW, "financial_panel.csv")).merge(
    ci[["company_id", "industry", "employees"]], on="company_id", how="left", suffixes=("", "_info"))
fp["y"] = fp.risk_label.astype(int)

X = pd.DataFrame({
    "资产负债率": fp.total_liabilities / fp.total_assets,
    "流动比率": fp.current_assets / fp.current_liabilities,
    "现金比率": fp.cash / fp.current_liabilities,
    "利息保障倍数": fp.ebit / fp.interest_expense,
    "净利率": fp.net_profit / fp.revenue,
    "毛利率": fp.gross_profit / fp.revenue,
    "总资产净利率": fp.net_profit / fp.total_assets,
    "净资产收益率": fp.net_profit / fp.equity,
    "存货周转率": fp.revenue / fp.inventory.replace(0, np.nan),
    "应收账款周转率": fp.revenue / fp.receivables.replace(0, np.nan),
    "总资产周转率": fp.revenue / fp.total_assets,
    "现金流资产比": fp.operating_cash_flow / fp.total_assets,
    "现金流流动负债比": fp.operating_cash_flow / fp.current_liabilities,
    "营收增长率": fp.revenue / fp.revenue_prev - 1,
    "净利润增长率": fp.net_profit / fp.net_profit_prev - 1,
    "非标审计意见": fp.audit_opinion.astype(float),
    "股权质押比例": fp.pledge_ratio.astype(float),
    "规模对数": np.log(fp.employees.astype(float)),
}).replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())
y = fp.y.values

# 错误做法：随机切分（同一公司三年会同时出现在训练与测试侧，存在同公司信息穿越）
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
sc = StandardScaler().fit(Xtr)
lr = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED).fit(sc.transform(Xtr), ytr)
p = lr.predict_proba(sc.transform(Xte))[:, 1]
yhat = (p >= 0.24).astype(int)
rand = dict(切分="随机切分(30%测试)", AUC=roc_auc_score(yte, p),
            Recall=recall_score(yte, yhat), Precision=precision_score(yte, yhat, zero_division=0),
            F1=f1_score(yte, yhat), 测试正类=int(yte.sum()), 测试样本=len(yte))
print("随机切分:", {k: round(v, 3) if isinstance(v, float) else v for k, v in rand.items()})
cm = confusion_matrix(yte, yhat)
print("随机切分混淆矩阵:", cm.tolist())
# 说明：随机切分下 2023/2024/2025 同一公司的相邻年份记录分属两侧，
# 财务指标高度自相关，等价于用"未来年会的公司"预测"过去年"，AUC 虚高。
df = pd.DataFrame([rand])
df.to_csv(r"C:/Users/Lenovo/WorkBuddy/2026-12-07-18-28-57/work/analysis_out/out_15_随机切分对照.csv",
          index=False, encoding="utf-8-sig")
