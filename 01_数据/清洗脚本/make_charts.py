# -*- coding: utf-8 -*-
"""图表生成与对账表 —— 202364013 李昊楠 题目E
图内中文用微软雅黑；150dpi、宽≥1200px；数据来自 pipeline.py 输出，可复现。"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

OUT = r"C:/Users/Lenovo/WorkBuddy/2026-12-07-18-28-57/work/analysis_out"
RAW = r"C:/Users/Lenovo/WorkBuddy/2026-12-07-18-28-57/work/unzipped/期末大作业交付包_23级大数据（金融大数据分析方向）班/23级大数据（金融大数据分析方向）班/01_题目素材包/题目E_上市公司财务风险预警与可解释记分卡/90_原始数据"
S = json.load(open(os.path.join(OUT, "summary.json"), encoding="utf-8"))
C = np.load(os.path.join(OUT, "curves.npz"))
BLUE, ORANGE, GRAY, RED = "#2b6cb0", "#dd6b20", "#718096", "#c53030"

# ---- 图1 阈值-代价曲线 ----
fig, ax = plt.subplots(figsize=(10, 5.6))
ax.plot(C["thr"], C["cost"], color=BLUE, lw=2)
t = float(C["thr_star"])
cost_star = C["cost"][np.argmin(np.abs(C["thr"] - t))]
i05 = np.argmin(np.abs(C["thr"] - 0.5)); cost05 = C["cost"][i05]
ax.scatter([t], [cost_star], color=RED, zorder=5)
ax.annotate(f"选定阈值 t*={t:.2f}\n总代价={cost_star:.0f}", (t, cost_star), xytext=(t+0.08, cost_star-60),
            arrowprops=dict(arrowstyle="->", color=RED), color=RED, fontsize=11)
ax.scatter([0.5], [cost05], color=GRAY, zorder=5)
ax.annotate(f"默认 0.5\n总代价={cost05:.0f}", (0.5, cost05), xytext=(0.33, 85),
            arrowprops=dict(arrowstyle="->", color=GRAY), color=GRAY, fontsize=11)
ax.set_xlabel("分类阈值（预测概率 ≥ 阈值判为高风险）")
ax.set_ylabel("验证期(2024)总代价 = 5×漏判 + 1×误判")
ax.set_title("图1 阈值-代价曲线：代价最优阈值 0.24 显著优于默认 0.5（验证期 2024 年，80 家公司）")
ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "图1_阈值-代价曲线.png")); plt.close(fig)

# ---- 图2 ROC 与 PR 曲线（测试期 2025） ----
fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
axes[0].plot(C["fpr"], C["tpr"], color=BLUE, lw=2, label=f"逻辑回归 AUC={S['v1']['auc']:.3f}")
axes[0].plot([0, 1], [0, 1], "--", color=GRAY, lw=1, label="随机基线")
axes[0].set_xlabel("假正率 FPR"); axes[0].set_ylabel("真正率 TPR")
axes[0].set_title("ROC 曲线（测试期 2025）"); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].plot(C["rec"], C["prec"], color=ORANGE, lw=2)
base = 63 / 240
axes[1].axhline(base, ls="--", color=GRAY, lw=1, label=f"正类占比基线 {base:.2f}")
axes[1].set_xlabel("召回率 Recall"); axes[1].set_ylabel("精确率 Precision")
axes[1].set_title(f"PR 曲线（测试期 2025，阈值 t*={S['v1']['thr']:.2f}：Recall={S['v1']['recall']:.2f}, Precision={S['v1']['precision']:.2f}）")
axes[1].legend(); axes[1].grid(alpha=0.3)
fig.suptitle("图2 模型判别能力：ROC 与 PR 曲线（口径：2023-24 训练 → 2025 测试，种子 20261015）", y=1.02)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "图2_ROC与PR曲线.png"), bbox_inches="tight"); plt.close(fig)

# ---- 图3 Top5 驱动因素（v1 与 v2 对照，统一特征轴） ----
v1 = dict(S["top5_v1"]); v2 = dict(S["top5_v2"])
feats = list(dict.fromkeys(list(v1.keys()) + list(v2.keys())))
order = sorted(feats, key=lambda f: -abs(v1.get(f, 0)))
fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
for ax, d, title in [(axes[0], v1, "v1（80 家，原口径）"), (axes[1], v2, "v2（100 家，新口径）")]:
    names = order[::-1]
    vals = [d.get(f, 0.0) for f in names]
    colors = [RED if x > 0 else "#2f855a" for x in vals]
    bars = ax.barh(names, vals, color=colors)
    for b, f, x in zip(bars, names, vals):
        if f in d:
            ax.text(x + (0.05 if x > 0 else -0.05), b.get_y() + b.get_height()/2, f"{x:.2f}",
                    va="center", ha="left" if x > 0 else "right", fontsize=9)
        else:
            ax.text(0.05, b.get_y() + b.get_height()/2, "未进Top5", va="center", color=GRAY, fontsize=9)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title); ax.grid(alpha=0.3, axis="x")
    ax.set_xlim(min(min(v1.values()), min(v2.values())) - 0.5, max(max(v1.values()), max(v2.values())) + 0.5)
axes[0].set_xlabel("标准化逻辑回归系数"); axes[1].set_xlabel("标准化逻辑回归系数")
fig.suptitle("图3 Top5 风险驱动因素（红=推高风险，绿=降低风险；变更后主要驱动由杠杆转向流动性与偿债覆盖）", y=1.02)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "图3_Top5驱动因素.png"), bbox_inches="tight"); plt.close(fig)

# ---- 图4 v1/v2 性能对比 ----
labels = ["AUC", "Recall", "Precision", "F1"]
v1v = [S["v1"]["auc"], S["v1"]["recall"], S["v1"]["precision"], S["v1"]["f1"]]
v2v = [S["v2"]["auc"], S["v2"]["recall"], S["v2"]["precision"], S["v2"]["f1"]]
x = np.arange(len(labels)); w = 0.36
fig, ax = plt.subplots(figsize=(10, 5.6))
b1 = ax.bar(x - w/2, v1v, w, color=BLUE, label="v1（80 家，原标签口径）")
b2 = ax.bar(x + w/2, v2v, w, color=ORANGE, label="v2（100 家，新标签口径）")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f"{b.get_height():.3f}",
            ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.15)
ax.set_title("图4 变更响应：v1 → v2 测试期(2025)性能对比（AUC 下降 0.047，Recall 保持 1.000）")
ax.legend(); ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "图4_v1v2性能对比.png")); plt.close(fig)

# ---- 图5 分数分布与等级映射 ----
full = pd.read_csv(os.path.join(OUT, "out_14_记分卡全量分数.csv"))
edges = [0, 10, 30, 50, 70, 100]
colors5 = ["#48bb78", "#a3d977", "#ecc94b", "#ed8936", "#c53030"]
fig, ax = plt.subplots(figsize=(10, 5.6))
n, bins_, patches = ax.hist(full.score, bins=30, edgecolor="white")
for p in patches:
    cx = p.get_x() + p.get_width()/2
    for k in range(5):
        if edges[k] <= cx < edges[k+1]:
            p.set_facecolor(colors5[k])
ax.set_xlabel("风险分（0-100，Platt 校准概率 × 100）"); ax.set_ylabel("公司-年度记录数")
ax.set_title("图5 风险分分布与五级映射（100 家 × 3 年；验证期各档精确率 0.00/0.12/0.39/0.92/1.00）")
for e in edges[1:-1]:
    ax.axvline(e, color=GRAY, ls="--", lw=1)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "图5_分数分布与等级映射.png")); plt.close(fig)
print("5 张图已生成")

# ---- 对账表：手算 vs 脚本（E001/E002/E003，2024 年报，6 指标） ----
fp = pd.read_csv(os.path.join(RAW, "financial_panel.csv"))
hand = pd.read_csv(os.path.join(OUT, "out_04_手算表.csv"))
FORMULA = {
    "资产负债率":  lambda r: r.total_liabilities / r.total_assets,
    "流动比率":    lambda r: r.current_assets / r.current_liabilities,
    "净利率":      lambda r: r.net_profit / r.revenue,
    "总资产净利率": lambda r: r.net_profit / r.total_assets,
    "存货周转率":  lambda r: r.revenue / r.inventory,
    "利息保障倍数": lambda r: r.ebit / r.interest_expense,
}
rows = []
for c in ["E001", "E002", "E003"]:
    r = fp[(fp.company_id == c) & (fp.year == 2024)].iloc[0]
    for k, f in FORMULA.items():
        sv = f(r)
        hv = hand[(hand.company_id == c) & (hand.指标 == k)].手算值.iloc[0]
        rows.append(dict(company_id=c, 年度=2024, 指标=k,
                         手算值=round(hv, 6), 脚本值=round(sv, 6),
                         差异=abs(hv - sv), 结论="一致" if abs(hv - sv) < 1e-6 else "复核"))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "out_05_对账表.csv"), index=False, encoding="utf-8-sig")
print("对账表完成，不一致条数 =", sum(1 for r in rows if r["结论"] != "一致"))
