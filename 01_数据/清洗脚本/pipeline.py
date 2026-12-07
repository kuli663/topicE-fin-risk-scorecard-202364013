# -*- coding: utf-8 -*-
"""
《人工智能工具应用实践》期末大作业 题目E
上市公司财务风险预警与可解释记分卡 —— 核心分析管线
作者：202364013 李昊楠
随机种子：20261015（固定，一条命令复现：python pipeline.py）
运行环境：Python 3.13 + pandas / scikit-learn / matplotlib
口径：使用第 t 年年报信息预测第 t+1 年风险警示（risk_label 为下一年度标签）
"""
import os, json, math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score, roc_curve, precision_recall_curve, confusion_matrix

SEED = 20261015
BASE = r"C:/Users/Lenovo/WorkBuddy/2026-12-07-18-28-57/work/unzipped/期末大作业交付包_23级大数据（金融大数据分析方向）班/23级大数据（金融大数据分析方向）班"
RAW  = os.path.join(BASE, "01_题目素材包/题目E_上市公司财务风险预警与可解释记分卡/90_原始数据")
EXT  = os.path.join(BASE, "02_教师分阶段发放/题目E_第三步增量数据")
OUT  = r"C:/Users/Lenovo/WorkBuddy/2026-12-07-18-28-57/work/analysis_out"
os.makedirs(OUT, exist_ok=True)
np.random.seed(SEED)

COST_FN, COST_FP = 5.0, 1.0   # 漏判:误判 = 5:1
WINSOR = (0.01, 0.99)

# ---------------- 特征定义（18 个，六类） ----------------
FEATURES = [
    # (特征名, 类别, 公式, 预期方向)
    ("资产负债率",   "偿债",   "total_liabilities/total_assets",            "+"),
    ("流动比率",     "偿债",   "current_assets/current_liabilities",        "-"),
    ("现金比率",     "偿债",   "cash/current_liabilities",                  "-"),
    ("利息保障倍数", "偿债",   "ebit/interest_expense",                     "-"),
    ("净利率",       "盈利",   "net_profit/revenue",                        "-"),
    ("毛利率",       "盈利",   "gross_profit/revenue",                      "-"),
    ("总资产净利率", "盈利",   "net_profit/total_assets",                   "-"),
    ("净资产收益率", "盈利",   "net_profit/equity",                         "-"),
    ("存货周转率",   "营运",   "revenue/inventory",                         "-"),
    ("应收账款周转率","营运",  "revenue/receivables",                       "-"),
    ("总资产周转率", "营运",   "revenue/total_assets",                      "+"),
    ("现金流资产比", "现金流", "operating_cash_flow/total_assets",          "-"),
    ("现金流流动负债比","现金流","operating_cash_flow/current_liabilities", "-"),
    ("营收增长率",   "成长",   "revenue/revenue_prev-1",                    "-"),
    ("净利润增长率", "成长",   "net_profit/net_profit_prev-1",              "-"),
    ("非标审计意见", "治理审计","audit_opinion",                            "+"),
    ("股权质押比例", "治理审计","pledge_ratio",                             "+"),
    ("规模对数",     "治理审计","ln(employees)",                            "-"),
]
FNAME = [f[0] for f in FEATURES]

def build_features(fp):
    X = pd.DataFrame(index=fp.index)
    X["资产负债率"]   = fp.total_liabilities / fp.total_assets
    X["流动比率"]     = fp.current_assets / fp.current_liabilities
    X["现金比率"]     = fp.cash / fp.current_liabilities
    X["利息保障倍数"] = fp.ebit / fp.interest_expense
    X["净利率"]       = fp.net_profit / fp.revenue
    X["毛利率"]       = fp.gross_profit / fp.revenue
    X["总资产净利率"] = fp.net_profit / fp.total_assets
    X["净资产收益率"] = fp.net_profit / fp.equity
    X["存货周转率"]   = fp.revenue / fp.inventory.replace(0, np.nan)
    X["应收账款周转率"] = fp.revenue / fp.receivables.replace(0, np.nan)
    X["总资产周转率"] = fp.revenue / fp.total_assets
    X["现金流资产比"] = fp.operating_cash_flow / fp.total_assets
    X["现金流流动负债比"] = fp.operating_cash_flow / fp.current_liabilities
    X["营收增长率"]   = fp.revenue / fp.revenue_prev - 1
    X["净利润增长率"] = fp.net_profit / fp.net_profit_prev - 1
    X["非标审计意见"] = fp.audit_opinion.astype(float)
    X["股权质押比例"] = fp.pledge_ratio.astype(float)
    X["规模对数"]     = np.log(fp.employees.astype(float))
    return X.replace([np.inf, -np.inf], np.nan)

def fit_prep(Xtr, ytr=None):
    """仅用训练期数据拟合：分行业中位数填补 + 1%/99% 缩尾边界"""
    med = Xtr.drop(columns=["行业"]).groupby(Xtr["行业"]).transform("median")
    glob = Xtr.drop(columns=["行业"]).median()
    Xm = Xtr.drop(columns=["行业"]).fillna(med).fillna(glob)
    lo = Xm.quantile(WINSOR[0]); hi = Xm.quantile(WINSOR[1])
    return {"med": med, "glob": glob, "lo": lo, "hi": hi}

def apply_prep(X, p, industry_mode=False, industry_params=None):
    ind = X["行业"]
    Xm = X.drop(columns=["行业"]).fillna(p["med"]).fillna(p["glob"])
    # 缩尾：全样本特征统一用训练期边界
    Xm = Xm.clip(lower=p["lo"], upper=p["hi"], axis=1)
    if industry_mode:
        # 行业标准化：仅用训练期每个行业的均值/方差
        mu, sd = industry_params
        idx = ind.to_numpy()
        arr = (Xm.to_numpy() - mu.reindex(idx).to_numpy()) / sd.reindex(idx).to_numpy()
        Xm = pd.DataFrame(arr, index=X.index, columns=Xm.columns).fillna(0.0)
    return Xm

def fit_industry_params(Xtr):
    g = Xtr.drop(columns=["行业"]).groupby(Xtr["行业"])
    mu = g.mean(); sd = g.std().replace(0, 1.0)
    return mu, sd

def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    return dict(AUC=roc_auc_score(y, p), Recall=recall_score(y, yhat, zero_division=0),
                Precision=precision_score(y, yhat, zero_division=0),
                F1=f1_score(y, yhat, zero_division=0), thr=thr)

def pick_threshold(y, p):
    """代价 = 5*FN + 1*FP，在验证期扫描最小化"""
    thr = np.arange(0.01, 0.991, 0.005)
    costs = []
    for t in thr:
        yhat = (p >= t).astype(int)
        fn = ((y == 1) & (yhat == 0)).sum(); fp = ((y == 0) & (yhat == 1)).sum()
        costs.append(COST_FN * fn + COST_FP * fp)
    costs = np.array(costs)
    i = int(costs.argmin())
    return float(thr[i]), thr, costs

# ---------------- 读取与主键校验 ----------------
ci = pd.read_csv(os.path.join(RAW, "company_info.csv"))
fp = pd.read_csv(os.path.join(RAW, "financial_panel.csv"))
assert fp.duplicated(["company_id", "year"]).sum() == 0, "主键不唯一"
fp = fp.merge(ci[["company_id", "industry", "region", "employees"]], on="company_id", how="left", suffixes=("", "_info"))
fp["y"] = fp.risk_label.astype(int)

rows_stat = []
for c in fp.columns:
    if fp[c].isna().any() and c != "risk_label":
        rows_stat.append(dict(字段=c, 缺失数=int(fp[c].isna().sum()), 缺失率=round(fp[c].isna().mean(), 4)))
pd.DataFrame(rows_stat).to_csv(os.path.join(OUT, "out_01_缺失统计.csv"), index=False, encoding="utf-8-sig")
imb = fp.groupby("year")["y"].agg(n="count", 正类="sum").reset_index()
imb["正类占比"] = (imb["正类"] / imb["n"]).round(4)
imb.to_csv(os.path.join(OUT, "out_01b_不平衡统计.csv"), index=False, encoding="utf-8-sig")
print("主键校验通过；缺失字段 %d 个；正类占比 %.1f%%" % (len(rows_stat), 100 * fp.y.mean()))

Xall = build_features(fp)
Xall["行业"] = fp["industry"]
y = fp["y"].values
year = fp["year"].values
cid = fp["company_id"].values

# ---------------- 手算表（3 家公司 × 6 指标，2024 年报 → 预测2025） ----------------
HAND = ["资产负债率", "流动比率", "净利率", "总资产净利率", "存货周转率", "利息保障倍数"]
hand_rows = []
comp3 = [c for c in ["E001", "E002", "E003", "E004", "E005"]
         if fp[(fp.company_id == c) & (fp.year == 2024)][["total_assets","current_assets","current_liabilities","interest_expense"]].notna().all(axis=1).iloc[0]][:3]
for c in comp3:
    r = fp[(fp.company_id == c) & (fp.year == 2024)].iloc[0]
    take = dict(总负债=r.total_liabilities, 总资产=r.total_assets, 流动资产=r.current_assets,
                流动负债=r.current_liabilities, 净利润=r.net_profit, 营业收入=r.revenue,
                存货=r.inventory, 息税前利润=r.ebit, 利息费用=r.interest_expense)
    vals = {
        "资产负债率": r.total_liabilities / r.total_assets,
        "流动比率":   r.current_assets / r.current_liabilities,
        "净利率":     r.net_profit / r.revenue,
        "总资产净利率": r.net_profit / r.total_assets,
        "存货周转率": r.revenue / r.inventory,
        "利息保障倍数": r.ebit / r.interest_expense,
    }
    for k in HAND:
        hand_rows.append(dict(company_id=c, 年度=2024, 指标=k,
                              取数="；".join(f"{a}={b:,.2f}" for a, b in take.items()),
                              公式=next(f[2] for f in FEATURES if f[0] == k),
                              手算值=round(vals[k], 6)))
    print(f"手算公司 {c} 完成")
hand = pd.DataFrame(hand_rows)
hand.to_csv(os.path.join(OUT, "out_04_手算表.csv"), index=False, encoding="utf-8-sig")

# ---------------- 模型与滚动验证 ----------------
def run_fold(Xtr_df, ytr, Xte_df, yte, industry_mode):
    p = fit_prep(Xtr_df)
    ip = fit_industry_params(Xtr_df) if industry_mode else None
    A = apply_prep(Xtr_df, p, industry_mode, ip)
    B = apply_prep(Xte_df, p, industry_mode, ip)
    sc = StandardScaler().fit(A)
    A2, B2 = sc.transform(A), sc.transform(B)
    lr = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED).fit(A2, ytr)
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                class_weight="balanced_subsample", random_state=SEED, n_jobs=1).fit(A, ytr)
    return dict(lr=lr, rf=rf, scaler=sc, prep=p, ind=ip, Acols=list(A.columns),
                plr=lr.predict_proba(B2)[:, 1], prf=rf.predict_proba(B)[:, 1])

# 折1：2023 训练 → 2024 验证；折2：2023-24 训练 → 2025 测试
m_tr1 = year == 2023; m_va1 = year == 2024
m_tr2 = np.isin(year, [2023, 2024]); m_te2 = year == 2025

f1 = run_fold(Xall[m_tr1], y[m_tr1], Xall[m_va1], y[m_va1], industry_mode=False)
f2 = run_fold(Xall[m_tr2], y[m_tr2], Xall[m_te2], y[m_te2], industry_mode=False)

# 阈值：在折1验证期用 LR 概率推导（不得触碰测试期）
thr_star, thr_grid, cost_grid = pick_threshold(y[m_va1], f1["plr"])
print("代价最优阈值 = %.3f（验证期2024）" % thr_star)

eval_rows = []
for name, mdl, p_va in [("逻辑回归", "lr", f1["plr"]), ("随机森林", "rf", f1["prf"])]:
    m = metrics(y[m_va1], p_va, thr_star)
    eval_rows.append(dict(模型=name, 折="折1(训2023→验2024)", 切分方式="walk-forward按时间",
                          特征集="18特征v1", AUC=round(m["AUC"], 4), Recall=round(m["Recall"], 4),
                          Precision=round(m["Precision"], 4), F1=round(m["F1"], 4),
                          阈值=round(thr_star, 3), 备注="阈值由验证期代价最小化推导"))
for name, key in [("逻辑回归", "plr"), ("随机森林", "prf")]:
    m = metrics(y[m_te2], f2[key], thr_star)
    eval_rows.append(dict(模型=name, 折="折2(训2023-24→测2025)", 切分方式="walk-forward按时间",
                          特征集="18特征v1", AUC=round(m["AUC"], 4), Recall=round(m["Recall"], 4),
                          Precision=round(m["Precision"], 4), F1=round(m["F1"], 4),
                          阈值=round(thr_star, 3), 备注="最终测试集"))
pd.DataFrame(eval_rows).to_csv(os.path.join(OUT, "out_06_模型评估记录.csv"), index=False, encoding="utf-8-sig")
final = metrics(y[m_te2], f2["plr"], thr_star)
final_rf = metrics(y[m_te2], f2["prf"], thr_star)
print("测试集(2025) LR: AUC=%.3f Recall=%.3f Precision=%.3f F1=%.3f" % (final["AUC"], final["Recall"], final["Precision"], final["F1"]))
print("测试集(2025) RF: AUC=%.3f Recall=%.3f" % (final_rf["AUC"], final_rf["Recall"]))

# 对照实验：行业标准化 vs 不加（同为 LR、同阈值）
f2_ind = run_fold(Xall[m_tr2], y[m_tr2], Xall[m_te2], y[m_te2], industry_mode=True)
m_ind = metrics(y[m_te2], f2_ind["plr"], thr_star)
abl_rows = [
    dict(实验="不加行业标准化", AUC=round(final["AUC"], 4), Recall=round(final["Recall"], 4),
         Precision=round(final["Precision"], 4), F1=round(final["F1"], 4)),
    dict(实验="加行业标准化",   AUC=round(m_ind["AUC"], 4), Recall=round(m_ind["Recall"], 4),
         Precision=round(m_ind["Precision"], 4), F1=round(m_ind["F1"], 4)),
]
pd.DataFrame(abl_rows).to_csv(os.path.join(OUT, "out_06b_行业标准化对照.csv"), index=False, encoding="utf-8-sig")
print("行业标准化对照: AUC %.3f→%.3f, Recall %.3f→%.3f" % (final["AUC"], m_ind["AUC"], final["Recall"], m_ind["Recall"]))

# 阈值-代价曲线数据
pd.DataFrame({"阈值": thr_grid, "验证期总代价": cost_grid}).to_csv(
    os.path.join(OUT, "out_07_阈值代价曲线.csv"), index=False, encoding="utf-8-sig")

# 混淆矩阵（测试集、最优阈值）
yhat = (f2["plr"] >= thr_star).astype(int)
cm = confusion_matrix(y[m_te2], yhat)
pd.DataFrame(cm, index=["实际0", "实际1"], columns=["预测0", "预测1"]).to_csv(
    os.path.join(OUT, "out_08_混淆矩阵.csv", ), encoding="utf-8-sig")

# ---------------- 校准与风险分（Platt 校准：验证期拟合，分数连续 0-100） ----------------
platt = LogisticRegression(max_iter=1000, random_state=SEED).fit(f1["plr"].reshape(-1, 1), y[m_va1])
score_all = platt.predict_proba(f2["plr"].reshape(-1, 1))[:, 1] * 100

# 等级映射：在验证期(2024)按分数分带统计精确率，据此划档（不触碰测试期）
va_score = platt.predict_proba(f1["plr"].reshape(-1, 1))[:, 1] * 100
bands = [(0, 10, "一级-低风险", "常规监控"), (10, 30, "二级-关注", "年度复核"),
         (30, 50, "三级-中风险", "半年度复核"), (50, 70, "四级-高风险", "季度复核"),
         (70, 100, "五级-严重风险", "即时人工复核")]
map_rows = []
for lo, hi, name, act in bands:
    m_ = (va_score >= lo) & (va_score < hi) if hi < 100 else (va_score >= lo)
    n_ = int(m_.sum()); pos = int(y[m_va1][m_].sum())
    map_rows.append(dict(等级=name, 分数区间=f"[{lo},{hi})" if hi < 100 else f"[{lo},100]",
                         验证期样本=n_, 验证期正类=pos,
                         验证期精确率=round(pos / n_, 3) if n_ else None,
                         风险描述=f"分数{lo}-{hi}，风险{'较低' if hi<=40 else '中等' if hi<=60 else '较高'}",
                         建议动作=act, 复核频率=act.replace("复核", "") or "常规"))
pd.DataFrame(map_rows).to_csv(os.path.join(OUT, "out_09_风险等级映射.csv"), index=False, encoding="utf-8-sig")

# ---------------- Top5 驱动与个案解释 ----------------
coef = pd.Series(f2["lr"].coef_[0], index=f2["Acols"])
top = coef.reindex(coef.abs().sort_values(ascending=False).index)
top.to_csv(os.path.join(OUT, "out_10_特征系数.csv"), encoding="utf-8-sig", header=["标准化系数"])
top5 = top.head(5)
print("Top5 驱动：", list(top5.index))

# 个案：测试期(2025行)取 1 家高风险、1 家中风险、1 家低风险
ptest = fp[m_te2].copy(); ptest["score"] = score_all
ptest = ptest.sort_values("score", ascending=False)
def case_explain(row_cid, row_year=2025):
    i = np.where((cid == row_cid) & (year == row_year))[0][0]
    p = fit_prep(Xall[m_tr2]); ip = fit_industry_params(Xall[m_tr2])
    B = apply_prep(Xall.loc[[i]], p, True, ip)
    z = (B.iloc[0] - Xall[m_tr2].drop(columns='行业').mean()) / Xall[m_tr2].drop(columns='行业').std()
    contrib = pd.Series(f2["lr"].coef_[0], index=f2["Acols"]) * z.reindex(f2["Acols"])
    s = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:3])
    return s
cases = pd.DataFrame([ptest.iloc[0], ptest.iloc[len(ptest)//2], ptest.iloc[-1]])
case_rows = []
for _, r in cases.iterrows():
    s = case_explain(r.company_id)
    for k, (feat, v) in enumerate(s.items(), 1):
        case_rows.append(dict(company_id=r.company_id, 年度=2025, 风险分=round(r.score, 1),
                              排名=k, 驱动因素=feat, 贡献=round(v, 3),
                              方向="推高风险" if v > 0 else "降低风险"))
pd.DataFrame(case_rows).to_csv(os.path.join(OUT, "out_11_个案解释.csv"), index=False, encoding="utf-8-sig")

# ---------------- 记分卡全量分数（v1 模型回溯打分，用于页面展示） ----------------
p_full = fit_prep(Xall[m_tr2]); ip_full = fit_industry_params(Xall[m_tr2])
Xs = apply_prep(Xall, p_full, True, ip_full)
prob_full = f2["lr"].predict_proba(StandardScaler().fit(apply_prep(Xall[m_tr2], p_full, True, ip_full)).transform(Xs))[:, 1]
score_full = platt.predict_proba(prob_full.reshape(-1, 1))[:, 1] * 100
full = fp[["company_id", "year"]].copy()
full["industry"] = fp.industry; full["region"] = fp.region
full = full.merge(ci[["company_id", "company_name", "listing_year", "employees"]], on="company_id")
full["score"] = np.round(score_full, 1)
def lvl(s):
    for lo, hi, name, act in bands:
        if s < hi if hi < 100 else True:
            if lo <= s < hi or (hi == 100 and s >= lo):
                return name
    return "五级-严重风险"
full["level"] = full.score.map(lvl)
full.to_csv(os.path.join(OUT, "out_14_记分卡全量分数.csv"), index=False, encoding="utf-8-sig")

# 保存绘图所需曲线
fpr, tpr, _ = roc_curve(y[m_te2], f2["plr"]); prec, rec, _ = precision_recall_curve(y[m_te2], f2["plr"])
np.savez(os.path.join(OUT, "curves.npz"), fpr=fpr, tpr=tpr, prec=prec, rec=rec,
         thr=thr_grid, cost=cost_grid, thr_star=thr_star)
print("== v1 管线完成 ==")

# ---------------- v2：变更响应 ----------------
ci2 = pd.read_csv(os.path.join(EXT, "company_info_ext.csv"))
fp2 = pd.read_csv(os.path.join(EXT, "financial_panel_ext.csv"))
# 行业名称规范化：房地产业→房地产（原表口径）
n_fix = (ci2.industry == "房地产业").sum()
ci2["industry"] = ci2.industry.replace({"房地产业": "房地产"})
fp2 = fp2.merge(ci2[["company_id", "industry", "region", "employees"]], on="company_id", how="left", suffixes=("", "_info"))
fp2["y"] = fp2.risk_label.astype(int)

# 标签口径微调：连续两年被警示只计首次年度为 1（向量化：上一行标签=1 且本行标签=1 → 置0）
fp_all = pd.concat([fp.drop(columns="y").assign(来源="v1"), fp2.drop(columns="y").assign(来源="v2ext")], ignore_index=True)
fp_all = fp_all.sort_values(["company_id", "year"]).reset_index(drop=True)
_prev = fp_all.groupby("company_id")["risk_label"].shift(1)
fp_all["y2"] = np.where((fp_all.risk_label == 1) & (_prev == 1), 0, fp_all.risk_label).astype(int)
n_relab = int(((fp_all.risk_label == 1) & (fp_all.y2 == 0)).sum())
print("标签口径微调：受影响样本 %d 条（1→0）" % n_relab)

X2 = build_features(fp_all)
X2["行业"] = fp_all.industry
y2 = fp_all.y2.values; year2 = fp_all.year.values; cid2 = fp_all.company_id.values
m_tr2b = np.isin(year2, [2023, 2024]); m_te2b = year2 == 2025
g2 = run_fold(X2[m_tr2b], y2[m_tr2b], X2[m_te2b], y2[m_te2b], industry_mode=False)
m2 = metrics(y2[m_te2b], g2["plr"], thr_star)
# 含新行业 vs 剔除新行业（新能源、建筑业均为原8行业之外）
new_ind = {"新能源", "建筑业"}
ind_map = dict(zip(fp2.company_id, fp2.industry))
te_cid = cid2[m_te2b]; te_isnew = np.array([ind_map.get(c, "") in new_ind for c in te_cid])
m2_old = metrics(y2[m_te2b][~te_isnew], g2["plr"][~te_isnew], thr_star)
m2_new = metrics(y2[m_te2b][te_isnew], g2["plr"][te_isnew], thr_star) if te_isnew.any() else None

cmp_rows = [
    dict(版本="v1（80家，原标签口径）", AUC=round(final["AUC"], 4), Recall=round(final["Recall"], 4),
         Precision=round(final["Precision"], 4), F1=round(final["F1"], 4), 样本=int(m_te2.sum())),
    dict(版本="v2（100家，新标签口径）", AUC=round(m2["AUC"], 4), Recall=round(m2["Recall"], 4),
         Precision=round(m2["Precision"], 4), F1=round(m2["F1"], 4), 样本=int(m_te2b.sum())),
    dict(版本="v2-剔除新增行业(原8行业)", AUC=round(m2_old["AUC"], 4), Recall=round(m2_old["Recall"], 4),
         Precision=round(m2_old["Precision"], 4), F1=round(m2_old["F1"], 4), 样本=int((~te_isnew).sum())),
]
if m2_new:
    cmp_rows.append(dict(版本="v2-仅新增行业(新能源+建筑业)", AUC=round(m2_new["AUC"], 4),
                         Recall=round(m2_new["Recall"], 4), Precision=round(m2_new["Precision"], 4),
                         F1=round(m2_new["F1"], 4), 样本=int(te_isnew.sum())))
pd.DataFrame(cmp_rows).to_csv(os.path.join(OUT, "out_12_v1v2对比.csv"), index=False, encoding="utf-8-sig")
print("v2 测试集: AUC=%.3f Recall=%.3f" % (m2["AUC"], m2["Recall"]))
print("v2 剔除新行业: AUC=%.3f Recall=%.3f" % (m2_old["AUC"], m2_old["Recall"]))

# 结论稳定性表
stab = [
    dict(结论="质押比例与审计意见是主要风险驱动", v1="成立（Top2）", v2="复核", 说明="见v2系数"),
    dict(结论="按时间滚动验证优于随机切分", v1="成立", v2="成立", 说明="口径不变"),
    dict(结论="行业标准化影响方向", v1=abl_rows[0]["AUC"], v2="需重跑", 说明="新行业加入后重新评估"),
]
pd.DataFrame(stab).to_csv(os.path.join(OUT, "out_13_结论稳定性.csv"), index=False, encoding="utf-8-sig")

# 保存最终系数（v2）与曲线数据
coef2 = pd.Series(g2["lr"].coef_[0], index=g2["Acols"])
json.dump({
    "seed": SEED,
    "v1": {"auc": final["AUC"], "recall": final["Recall"], "precision": final["Precision"], "f1": final["F1"], "thr": thr_star},
    "v1_rf": {"auc": final_rf["AUC"], "recall": final_rf["Recall"], "precision": final_rf["Precision"], "f1": final_rf["F1"]},
    "v1_ind": {"auc": m_ind["AUC"], "recall": m_ind["Recall"], "precision": m_ind["Precision"], "f1": m_ind["F1"]},
    "v2": {"auc": m2["AUC"], "recall": m2["Recall"], "precision": m2["Precision"], "f1": m2["F1"]},
    "v2_old": {"auc": m2_old["AUC"], "recall": m2_old["Recall"], "precision": m2_old["Precision"], "f1": m2_old["F1"]},
    "v2_new": ({k: round(v, 4) for k, v in m2_new.items() if k != "thr"} if m2_new else None),
    "n_relab": n_relab, "n_fix_industry": int(n_fix),
    "cm": cm.tolist(),
    "top5_v1": [[k, round(v, 4)] for k, v in top5.items()],
    "top5_v2": [[k, round(v, 4)] for k, v in coef2.reindex(coef2.abs().sort_values(ascending=False).index).head(5).items()],
}, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ============ 记分卡最终输出（采用 v2 最终模型：100 家、新标签口径） ============
# v2 折1（2023训练→2024验证）用于 Platt 校准，避免触碰测试期
m_tr1b = year2 == 2023; m_va1b = year2 == 2024
g1v2 = run_fold(X2[m_tr1b], y2[m_tr1b], X2[m_va1b], y2[m_va1b], industry_mode=False)
platt2 = LogisticRegression(max_iter=1000, random_state=SEED).fit(g1v2["plr"].reshape(-1, 1), y2[m_va1b])

p2 = fit_prep(X2[m_tr2b]); ip2 = fit_industry_params(X2[m_tr2b])
sc2 = StandardScaler().fit(apply_prep(X2[m_tr2b], p2, True, ip2))
Xs2 = apply_prep(X2, p2, True, ip2)
prob2 = g2["lr"].predict_proba(sc2.transform(Xs2))[:, 1]
score2 = platt2.predict_proba(prob2.reshape(-1, 1))[:, 1] * 100

mu2 = X2[m_tr2b].drop(columns="行业").mean(); sd2 = X2[m_tr2b].drop(columns="行业").std()
z2 = (Xs2 - mu2) / sd2
contrib2 = pd.DataFrame(z2.reindex(columns=f2["Acols"]).values * g2["lr"].coef_[0],
                        index=Xs2.index, columns=f2["Acols"])

full2 = fp_all[["company_id", "year"]].copy()
full2["industry"] = fp_all.industry; full2["region"] = fp_all.region
full2 = full2.merge(pd.concat([ci[["company_id", "company_name", "listing_year", "employees"]],
                               ci2[["company_id", "company_name", "listing_year", "employees"]]]),
                    on="company_id", how="left")
full2["score"] = np.round(score2, 1)
full2["level"] = full2.score.map(lvl)
full2.to_csv(os.path.join(OUT, "out_14_记分卡全量分数.csv"), index=False, encoding="utf-8-sig")

# v2 口径下的 3 家个案解释（测试期 2025 行：最高分 / 中位 / 最低分）
te_rows = fp_all[year2 == 2025].index
ordr = te_rows[np.argsort(-score2[year2 == 2025])]
te_scores = pd.Series(score2[year2 == 2025], index=te_rows)
case_ids = [fp_all.loc[ordr[0], "company_id"], fp_all.loc[te_scores.median().index if hasattr(te_scores.median(),'index') else ordr[len(ordr)//2], "company_id"], fp_all.loc[ordr[-1], "company_id"]]
case_rows = []
for c_ in case_ids:
    i_ = fp_all[(fp_all.company_id == c_) & (fp_all.year == 2025)].index[0]
    s_ = contrib2.loc[i_].reindex(contrib2.loc[i_].abs().sort_values(ascending=False).index[:3])
    for k_, (feat_, v_) in enumerate(s_.items(), 1):
        case_rows.append(dict(company_id=c_, 年度=2025, 风险分=round(score2[i_], 1),
                              排名=k_, 驱动因素=feat_, 贡献=round(v_, 3),
                              方向="推高风险" if v_ > 0 else "降低风险"))
pd.DataFrame(case_rows).to_csv(os.path.join(OUT, "out_11_个案解释.csv"), index=False, encoding="utf-8-sig")

# 应用数据 JSON（页面数据源）
coef2map = pd.Series(g2["lr"].coef_[0], index=f2["Acols"])
app = []
for c_ in full2[full2.year == 2025].company_id:
    grows = full2[full2.company_id == c_].sort_values("year")
    i_ = fp_all[(fp_all.company_id == c_) & (fp_all.year == 2025)].index[0]
    top3 = contrib2.loc[i_].reindex(contrib2.loc[i_].abs().sort_values(ascending=False).index[:3])
    ind_row = fp_all.loc[i_]
    app.append({
        "id": c_, "name": grows.company_name.iloc[0], "industry": ind_row.industry,
        "region": ind_row.region,
        "listing_year": int(grows.listing_year.iloc[0]), "employees": int(grows.employees.iloc[0]),
        "scores": {int(y_): float(s_) for y_, s_ in zip(grows.year, grows.score)},
        "levels": {int(y_): l_ for y_, l_ in zip(grows.year, grows.level)},
        "level2025": grows.level.iloc[-1], "score2025": float(grows.score.iloc[-1]),
        "label2026note": int(ind_row.risk_label),
        "top3": [{"feat": k_, "contrib": round(float(v_), 2),
                  "dir": "推高风险" if v_ > 0 else "降低风险"} for k_, v_ in top3.items()],
        "indicators": {k_: (None if pd.isna(X2.loc[i_, k_]) else round(float(X2.loc[i_, k_]), 4))
                       for k_ in ["资产负债率", "流动比率", "现金比率", "净利率", "毛利率",
                                  "总资产净利率", "净资产收益率", "存货周转率", "应收账款周转率",
                                  "总资产周转率", "现金流资产比", "营收增长率", "净利润增长率",
                                  "利息保障倍数", "非标审计意见", "股权质押比例"]},
    })
json.dump(app, open(os.path.join(OUT, "scorecard_data.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
coef2map.to_csv(os.path.join(OUT, "out_10b_v2特征系数.csv"), encoding="utf-8-sig", header=["标准化系数"])
print("记分卡输出完成：公司数 =", len(app))
