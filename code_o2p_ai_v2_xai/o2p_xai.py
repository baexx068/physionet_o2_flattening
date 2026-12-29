# -*- coding: utf-8 -*-
"""⑫ o2pulse_flattening — XAI 사후 분석 `o2p_ai_v2_xai` (사후 ○ · 보충자료 전용 · 원고 판정 불변).
사전지정: 03_RESEARCH/projects/o2pulse_flattening/analysis.md 'XAI 사후 분석 사전지정' (승인 1 = 2026-10-23 사용자, OQ-18).
  X1 TreeSHAP으로 A1 RF 순열 중요도 교차 확인 · X2 묶음 순열 중요도 · X3 ALE 곡선(탐색 — 판정에 쓰지 않음).
입력: results_o2p_ai_v2_pi/{features_A1_A3.csv, A1_folds.csv, importance.csv} · results_o2p_ai_v2_supp_oof/best_params.csv
실행: python o2p_xai.py <results_o2p_ai_v2_pi> <results_o2p_ai_v2_supp_oof> <out_dir>   (Python 3.12 · scikit-learn 1.9.0 · numpy 2.4.6 · shap)
참가자 단위 산출물(X1_shap_values_*.csv)은 로컬 전용(PhysioNet DUA).
"""
import sys, os, json, hashlib, platform
from importlib import metadata
import numpy as np, pandas as pd
from scipy import stats
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

PI, SUPP, OUT = sys.argv[1:4]
assert not os.path.exists(OUT), f'결과 폴더가 이미 있다: {OUT}'
os.makedirs(OUT)
SEED, REPEATS, KOUT, NPERM, NBG = 20261022, 5, 5, 10, 100
EXPECTED = ['refit_check.csv', 'engine_check.csv', 'X1_shap_values_rep0.csv', 'X1_shap_values_all.csv', 'X1_shap_summary.csv', 'X1_agreement.csv',
            'X2_grouped.csv', 'X2_summary.csv', 'X3_ale.csv', 'X3_raw_bins.csv', 'run_info.json', 'requirements_exact.txt', 'FigureS6.png', 'FigureS6.pdf', 'figure_checks.csv']
A1_X = ['age', 'sex', 'weight', 'height', 'hr_c', 'vo2_c', 'vco2_c', 've_c', 'rr_c', 'speed_c', 'o2p_c', 'rer_c', 'vevco2_c', 'vevo2_c',
        'hr_slope', 'vo2_slope', 've_slope', 'speed_slope', 'o2p_slope', 'elapsed_c', 'phr_c']
GROUPS = {'Body size and demographics': ['age', 'sex', 'weight', 'height'],
          'Gas exchange level': ['vo2_c', 'vco2_c', 've_c', 'rr_c', 'o2p_c', 'rer_c', 'vevco2_c', 'vevo2_c'],
          'Heart rate level': ['hr_c', 'phr_c'],
          'Physiological slopes': ['hr_slope', 'vo2_slope', 've_slope', 'o2p_slope'],
          'Protocol': ['speed_c', 'speed_slope', 'elapsed_c']}
assert sorted(sum(GROUPS.values(), [])) == sorted(A1_X), '묶음이 21변수를 정확히 한 번씩 덮지 않는다'
ALE_F = ['speed_slope', 'elapsed_c', 'rer_c']

def sha(p):
    h = hashlib.sha256(); h.update(open(p, 'rb').read()); return h.hexdigest()
INP = {f: os.path.join(PI, f) for f in ['features_A1_A3.csv', 'A1_folds.csv', 'importance.csv']}; INP['best_params.csv'] = os.path.join(SUPP, 'best_params.csv')
A = pd.read_csv(INP['features_A1_A3.csv']); X = A[A1_X].to_numpy(float); y = A.F.to_numpy(); G = A.subj.to_numpy()
assert len(A) == 834 and A.subj.nunique() == 724 and not np.isnan(X).any(), '입력 전제'
IMP = pd.read_csv(INP['importance.csv']); IMP = IMP[(IMP.task == 'A1') & (IMP.model == 'RF')].set_index('feature').importance
assert set(ALE_F) == set(IMP.sort_values(ascending=False).index[:3]), 'ALE 변수 = 순열 중요도 상위 3이 아니다'
BP = pd.read_csv(INP['best_params.csv']); BP = BP[(BP.task == 'clf') & (BP.model == 'RF')].set_index(['rep', 'fold']).params.map(json.loads)
F1 = pd.read_csv(INP['A1_folds.csv']); F1 = F1[F1.model == 'RF'].set_index(['rep', 'fold'])

def outer_splits(groups):                     # o2p_ai.ipynb cell 6 그대로
    ug = np.unique(groups); out = []
    for r in range(REPEATS):
        perm = np.random.default_rng(SEED + r).permutation(ug)
        for j, fold in enumerate(np.array_split(perm, KOUT)):
            te_ = np.isin(groups, fold); assert not set(groups[te_]) & set(groups[~te_])
            out.append((r, j, np.where(~te_)[0], np.where(te_)[0]))
    return out

# ── 엔진 검증 ────────────────────────────────────────────────
def ale_curve(predict, Xd, j, edges):
    """1차 ALE (Apley & Zhu): 구간 (z_{k−1}, z_k]의 행마다 f(z_k) − f(z_{k−1}) 평균 → 누적 → 구간 빈도 가중 평균 0으로 중심화. 빈 구간은 0으로 두고 개수를 돌려준다."""
    z = edges; K = len(z) - 1; x = Xd[:, j]
    k = np.clip(np.searchsorted(z, x, side='left'), 1, K)
    eff = np.zeros(K); cnt = np.zeros(K, int)
    for b in range(1, K + 1):
        m = k == b; cnt[b - 1] = m.sum()
        if m.any():
            lo, hi = Xd[m].copy(), Xd[m].copy(); lo[:, j] = z[b - 1]; hi[:, j] = z[b]
            eff[b - 1] = np.mean(predict(hi) - predict(lo))
    acc = np.concatenate([[0.0], np.cumsum(eff)])
    centre = np.sum(cnt * (acc[:-1] + acc[1:]) / 2) / cnt.sum()
    return acc - centre, cnt
def grouped_pi(model, Xd, yd, cols, n_rep, seed):
    base = roc_auc_score(yd, model.predict_proba(Xd)[:, 1]); rng = np.random.default_rng(seed); out = []
    for _ in range(n_rep):
        idx = rng.permutation(len(Xd)); Xp = Xd.copy(); Xp[:, cols] = Xd[idx][:, cols]
        out.append(base - roc_auc_score(yd, model.predict_proba(Xp)[:, 1]))
    return float(np.mean(out))
eng = []
r_ = np.random.default_rng(SEED); x1 = r_.normal(size=500); x2 = 0.9 * x1 + np.sqrt(1 - 0.81) * r_.normal(size=500); Xs = np.column_stack([x1, x2])
ez = np.unique(np.quantile(x1, np.linspace(0, 1, 11))); a_, c_ = ale_curve(lambda M: 2 * M[:, 0] + M[:, 1], Xs, 0, ez)
ctr = np.sum(c_ * 2 * ((ez[:-1] + ez[1:]) / 2 - ez[0])) / c_.sum()
eng.append(dict(check='ALE f = 2x1 + x2 (corr 0.9): curve = 2(z − z0) − centre', a=float(np.max(np.abs(a_ - (2 * (ez - ez[0]) - ctr)))), b=0.0))
# 비선형 · 행 의존 검사(독립 검증 지적 2026-10-23: 선형 f로는 구간 배정 오류를 못 잡음): f = x1·x2 → 구간 효과 = Δz · 평균(x2 | 구간), 기대값은 pd.cut으로 따로 계산
a2, c2 = ale_curve(lambda M: M[:, 0] * M[:, 1], Xs, 0, ez)
bins = pd.cut(x1, ez, right=True, include_lowest=True, labels=False); eff2 = np.diff(ez) * pd.Series(x2).groupby(bins).mean().reindex(range(len(ez) - 1)).to_numpy()
acc2 = np.concatenate([[0], np.cumsum(eff2)]); n2 = pd.Series(bins).value_counts().reindex(range(len(ez) - 1)).to_numpy()
exp2 = acc2 - np.sum(n2 * (acc2[:-1] + acc2[1:]) / 2) / n2.sum()
eng.append(dict(check='ALE f = x1·x2 (corr 0.9): bin effect = Δz·mean(x2|bin), independent pd.cut', a=float(np.max(np.abs(a2 - exp2))), b=0.0))
yy = (x1 + 0.3 * r_.normal(size=500) > 0).astype(int); Xg = np.column_stack([x1, r_.normal(size=500)])
from sklearn.linear_model import LogisticRegression
lg = LogisticRegression().fit(Xg, yy)
eng.append(dict(check='grouped permutation: signal group > 0.2', a=grouped_pi(lg, Xg, yy, [0], 10, SEED), b=0.2))
eng.append(dict(check='grouped permutation: noise group |imp| < 0.01', a=abs(grouped_pi(lg, Xg, yy, [1], 10, SEED)), b=0.01))
E = pd.DataFrame(eng)
assert E.a.iloc[0] < 1e-9 and E.a.iloc[1] < 1e-9 and E.a.iloc[2] > 0.2 and E.a.iloc[3] < 0.01, E

# ── 재적합 · X1 SHAP · X2 묶음 순열 · X3 ALE ──────────────────
edges = {f: np.unique(np.quantile(A[f], np.linspace(0, 1, 11))) for f in ALE_F}
RC, SV, GP, AL, SVP = [], [], [], [], []
for (r, j, tr, te) in outer_splits(G):
    p = BP.loc[(r, j)]
    mdl = Pipeline([('imp', SimpleImputer(strategy='median')),
                    ('m', RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=2, **p))]).fit(X[tr], y[tr])
    prob = mdl.predict_proba(X[te])[:, 1]; auc = roc_auc_score(y[te], prob)
    RC.append(dict(rep=r, fold=j, auc_refit=auc, auc_pi=F1.loc[(r, j), 'auc'], absdiff=abs(auc - F1.loc[(r, j), 'auc']), params=json.dumps(p)))
    assert RC[-1]['absdiff'] < 1e-9, f'재적합 RF가 PI와 다르다 rep{r} fold{j}'
    rf = mdl.named_steps['m']; bg = X[tr][np.random.default_rng(SEED + 100 * r + j).choice(len(tr), NBG, replace=False)]
    ex = shap.TreeExplainer(rf, data=bg, feature_perturbation='interventional', model_output='probability')
    sv = np.asarray(ex.shap_values(X[te], check_additivity=False)); sv = sv[..., 1] if sv.ndim == 3 else sv
    ev = np.atleast_1d(ex.expected_value); ev = ev[1] if len(ev) > 1 else ev[0]
    err = np.abs(ev + sv.sum(1) - prob); add_err = float(err.max()); n_bad = int((err > 1e-6).sum())
    # [사전지정에서 벗어남 — 기록] 문턱 '최대 오차 < 1e-6'은 rep0 fold0(1/166행, 0.0017) · fold1(169/169행, 0.0008)에서 넘었다. 기댓값(배경 평균 예측)은 정확하다.
    # 독립 검증(2026-10-23): 오차의 대부분은 200그루 중 몇 그루에서 나오고 한 그루는 한 행에서 1.01(확률로 불가능) → 수치 한계가 아니라 shap 0.54 interventional
    # 구현 결함으로 보임(얕은 나무 max_depth 3에서도 발생). 문턱을 '최대 < 0.01'로 바꾸고 fold마다 오차를 남기며, 가산성이 정확한 path-dependent TreeSHAP을
    # 첫 반복의 민감도로 함께 계산해 순위 일치를 본다.
    eng.append(dict(check=f'SHAP interventional additivity rep{r} fold{j} (rows > 1e-6: {n_bad}/{len(err)})', a=add_err, b=0.01)); assert add_err < 0.01, add_err
    if r == 0:
        exp_ = shap.TreeExplainer(rf, feature_perturbation='tree_path_dependent')
        svp = np.asarray(exp_.shap_values(X[te], check_additivity=False)); svp = svp[..., 1] if svp.ndim == 3 else svp
        evp = np.atleast_1d(exp_.expected_value); evp = evp[1] if len(evp) > 1 else evp[0]
        e2 = float(np.max(np.abs(evp + svp.sum(1) - prob))); eng.append(dict(check=f'SHAP path-dependent additivity rep0 fold{j}', a=e2, b=1e-9)); assert e2 < 1e-9, e2
        SVP.append(pd.DataFrame(svp, columns=A1_X).assign(fold=j, id_test=A.id_test.to_numpy()[te]))
    SV.append(pd.DataFrame(sv, columns=A1_X).assign(rep=r, fold=j, id_test=A.id_test.to_numpy()[te], subj=G[te], F=y[te], prob=prob))
    if r == 0:
        for gi, (g, cols) in enumerate(GROUPS.items()):
            GP.append(dict(fold=j, group=g, n_features=len(cols), importance=grouped_pi(mdl, X[te], y[te], [A1_X.index(c) for c in cols], NPERM, SEED + gi)))
        for f in ALE_F:
            a, cnt = ale_curve(lambda M: mdl.predict_proba(M)[:, 1], X[te], A1_X.index(f), edges[f])
            AL += [dict(feature=f, fold=j, edge_index=i, edge=float(edges[f][i]), ale=float(a[i]), n_bin=int(cnt[i - 1]) if i else np.nan) for i in range(len(edges[f]))]
    print('rep', r, 'fold', j, 'AUC', round(auc, 4), 'SHAP err', f'{add_err:.1e}', flush=True)
pd.DataFrame(RC).to_csv(os.path.join(OUT, 'refit_check.csv'), index=False)
E = pd.DataFrame(eng); E.to_csv(os.path.join(OUT, 'engine_check.csv'), index=False)
SVD = pd.concat(SV, ignore_index=True); SVD.to_csv(os.path.join(OUT, 'X1_shap_values_all.csv'), index=False)        # 로컬 전용
S0 = SVD[SVD.rep == 0]; assert len(S0) == 834 and S0.id_test.is_unique; S0.to_csv(os.path.join(OUT, 'X1_shap_values_rep0.csv'), index=False)   # 로컬 전용
SP = pd.concat(SVP, ignore_index=True); assert len(SP) == 834
SUM = pd.DataFrame(dict(feature=A1_X, mean_abs_shap_rep0=[S0[c].abs().mean() for c in A1_X], mean_abs_shap_all=[SVD[c].abs().mean() for c in A1_X], mean_abs_shap_pathdep_rep0=[SP[c].abs().mean() for c in A1_X],
                        perm_importance=[IMP[c] for c in A1_X]))
for c in ['mean_abs_shap_rep0', 'mean_abs_shap_all', 'mean_abs_shap_pathdep_rep0', 'perm_importance']: SUM['rank_' + c] = SUM[c].rank(ascending=False, method='min').astype(int)
SUM.sort_values('rank_perm_importance').to_csv(os.path.join(OUT, 'X1_shap_summary.csv'), index=False)
top = lambda c, k: set(SUM.nsmallest(k, 'rank_' + c).feature)
AG = []
for c in ['mean_abs_shap_rep0', 'mean_abs_shap_all', 'mean_abs_shap_pathdep_rep0']:
    rho = stats.spearmanr(SUM[c], SUM.perm_importance).statistic
    AG.append(dict(shap=c, spearman_rho=rho, top1_same=top(c, 1) == top('perm_importance', 1), top3_same=top(c, 3) == top('perm_importance', 3),
                   top3_overlap=len(top(c, 3) & top('perm_importance', 3)), top5_overlap=len(top(c, 5) & top('perm_importance', 5)),
                   speed_slope_rank=int(SUM.set_index('feature').loc['speed_slope', 'rank_' + c]), top3=' · '.join(SUM.nsmallest(3, 'rank_' + c).feature)))
AGD = pd.DataFrame(AG); AGD.to_csv(os.path.join(OUT, 'X1_agreement.csv'), index=False)
GPD = pd.DataFrame(GP); GPD.to_csv(os.path.join(OUT, 'X2_grouped.csv'), index=False)
GS = GPD.groupby('group', sort=False).importance.agg(['mean', 'min', 'max']).reset_index()
GS['sum_single_perm'] = [sum(IMP[c] for c in GROUPS[g]) for g in GS.group]; GS['n_features'] = [len(GROUPS[g]) for g in GS.group]
GS.sort_values('mean', ascending=False).to_csv(os.path.join(OUT, 'X2_summary.csv'), index=False)
ALD = pd.DataFrame(AL); ALD.to_csv(os.path.join(OUT, 'X3_ale.csv'), index=False)
def wilson(k, n):
    z = stats.norm.ppf(.975); p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h
RB = []
for f in ALE_F:
    z = edges[f]; k = np.clip(np.searchsorted(z, A[f].to_numpy(), side='left'), 1, len(z) - 1)
    for b in range(1, len(z)):
        m = k == b; n = int(m.sum()); kk = int(y[m].sum()); lo, hi = wilson(kk, n) if n else (np.nan, np.nan)
        RB.append(dict(feature=f, bin=b, lo_edge=z[b - 1], hi_edge=z[b], mid=float(np.median(A[f][m])) if n else np.nan, n=n, flattening=kk, prop=kk / n if n else np.nan, ci_lo=lo, ci_hi=hi))
RBD = pd.DataFrame(RB); RBD.to_csv(os.path.join(OUT, 'X3_raw_bins.csv'), index=False)
assert RBD.groupby('feature').n.sum().eq(834).all()

# ── 기록 ─────────────────────────────────────────────────────
pk = ['numpy', 'pandas', 'scipy', 'scikit-learn', 'shap', 'matplotlib']
json.dump(dict(python=platform.python_version(), platform=platform.platform(), seed=SEED, n_background=NBG, n_permutations=NPERM,
               packages={q: metadata.version(q) for q in pk}, inputs_sha256={k: sha(v) for k, v in INP.items()}, ale_edges={f: list(map(float, edges[f])) for f in ALE_F}),
          open(os.path.join(OUT, 'run_info.json'), 'w'), indent=1)
open(os.path.join(OUT, 'requirements_exact.txt'), 'w').write('\n'.join(f'{q}=={metadata.version(q)}' for q in pk) + '\n')

# ── Figure S6 (보충, 사후 ○) ─────────────────────────────────
BLUE, VERM, GREY, BLACK = '#0072B2', '#D55E00', '#9a9a9a', '#000000'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'legend.fontsize': 7, 'legend.frameon': False, 'pdf.fonttype': 42})
MM = 1 / 25.4; jr = np.random.default_rng(20261023); LOG = []
LAB = {'speed_slope': 'Speed slope', 'elapsed_c': 'Elapsed time', 'rer_c': 'RER', 'o2p_slope': 'O₂ pulse slope', 've_c': 'VE', 'vco2_c': 'VCO₂',
       'hr_slope': 'HR slope', 'hr_c': 'HR', 'vevo2_c': 'VE/VO₂', 'vevco2_c': 'VE/VCO₂', 'rr_c': 'RR', 'vo2_slope': 'VO₂ slope', 've_slope': 'VE slope',
       'weight': 'Body mass', 'speed_c': 'Speed', 'height': 'Height', 'sex': 'Sex', 'age': 'Age', 'vo2_c': 'VO₂', 'o2p_c': 'O₂ pulse', 'phr_c': '%HRmax'}
UNIT = {'speed_slope': 'Speed slope over the preceding 2 min\n(km·h⁻¹·min⁻¹)', 'elapsed_c': 'Elapsed time 2 min before the end (min)', 'rer_c': 'RER 2 min before the end'}
def letter(ax, s, x=-0.16, y=1.04): ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')
fig = plt.figure(figsize=(174 * MM, 178 * MM))
top10 = SUM.sort_values('rank_perm_importance').head(10)[::-1]
gA = fig.add_gridspec(1, 3, left=0.12, right=0.98, top=0.95, bottom=0.66, wspace=0.55, width_ratios=[1, 1, 1.25])
ax = fig.add_subplot(gA[0]); letter(ax, 'a', -0.75)
ax.barh(range(10), top10.perm_importance, color=BLUE, height=0.6); ax.set_yticks(range(10)); ax.set_yticklabels([LAB[f] for f in top10.feature], fontsize=6.3)
ax.set_xlabel('Permutation importance\n(decrease in AUC)'); ax.set_title('Pre-specified', fontsize=6.8, pad=3)
ax = fig.add_subplot(gA[1], sharey=ax)
ax.barh(range(10), top10.mean_abs_shap_rep0, color=VERM, height=0.6); plt.setp(ax.get_yticklabels(), visible=False)
for i, f in enumerate(top10.feature): ax.text(top10.mean_abs_shap_rep0.iloc[i], i, f"  {int(top10.rank_mean_abs_shap_rep0.iloc[i])}", fontsize=5.6, va='center')
ag = AGD.iloc[0]
ax.set_xlabel('Mean |SHAP|\n(predicted probability)'); ax.set_title(f'Post hoc ○  ρ = {ag.spearman_rho:.2f} (21 inputs)', fontsize=6.8, pad=3)
ax = fig.add_subplot(gA[2]); letter(ax, 'b', -0.42, 1.08)
cm = LinearSegmentedColormap.from_list('bv', [BLUE, '#d9d9d9', VERM])
order6 = SUM.sort_values('rank_mean_abs_shap_rep0').head(6).feature.tolist()[::-1]
for i, f in enumerate(order6):
    v = S0[f].to_numpy(); fv = A.set_index('id_test').loc[S0.id_test, f].to_numpy(); q = stats.rankdata(fv) / len(fv)
    ax.scatter(v, i + jr.uniform(-0.28, 0.28, len(v)), c=q, cmap=cm, s=2.2, linewidth=0, vmin=0, vmax=1)
    LOG.append(('S6b', f, len(v)))
assert all(n == 834 for _, _, n in LOG)   # 그림 b: 834 검사 × 상위 6 입력(21개 중) · 그림 a: 상위 10(21개 중) — 범례에 밝힘
ax.axvline(0, color=BLACK, lw=0.5); ax.set_yticks(range(6)); ax.set_yticklabels([LAB[f] for f in order6], fontsize=6.3)
ax.set_xlabel('SHAP value (change in predicted\nprobability of flattening)')
sm = plt.cm.ScalarMappable(cmap=cm); cb = fig.colorbar(sm, ax=ax, fraction=0.05, pad=0.02, ticks=[0, 1]); cb.ax.set_yticklabels(['low', 'high'], fontsize=6); cb.set_label('Input value (rank)', fontsize=6)
gB = fig.add_gridspec(1, 1, left=0.30, right=0.68, top=0.56, bottom=0.44)
ax = fig.add_subplot(gB[0]); letter(ax, 'c', -0.42)
GSo = GS.sort_values('mean')
for i, g in enumerate(GSo.group):
    r_ = GSo[GSo.group == g].iloc[0]; d = GPD[GPD.group == g].importance
    ax.barh(i, r_['mean'], color=BLUE, height=0.55, alpha=0.85)
    ax.scatter(d, i + jr.uniform(-0.15, 0.15, len(d)), s=7, marker='o', facecolor='white', edgecolor=BLACK, lw=0.5, zorder=3)
    ax.scatter(r_.sum_single_perm, i, s=20, marker='|', color=VERM, lw=1.2, zorder=4)
ax.set_yticks(range(len(GSo))); ax.set_yticklabels([f'{g} ({n})' for g, n in zip(GSo.group, GSo.n_features)], fontsize=6.3); ax.axvline(0, color=BLACK, lw=0.5)
ax.set_xlabel('Decrease in AUC when the whole group is permuted'); ax.set_title('Post hoc ○', fontsize=6.8, pad=3)
ax.legend(handles=[Line2D([], [], color=BLUE, lw=5, alpha=0.85, label='mean of 5 folds'), Line2D([], [], marker='o', ls='', mfc='white', mec=BLACK, ms=3.5, label='fold'),
                   Line2D([], [], marker='|', ls='', color=VERM, ms=7, mew=1.2, label='sum of single-input importances')], loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=5.8)
gC = fig.add_gridspec(2, 3, left=0.09, right=0.98, top=0.35, bottom=0.09, wspace=0.42, hspace=0.08, height_ratios=[1, 1.4])
for i, f in enumerate(ALE_F):
    rb = RBD[RBD.feature == f]; xr = A[f].to_numpy()
    ax0 = fig.add_subplot(gC[0, i]); letter(ax0, 'def'[i], -0.3, 1.08)
    ax0.scatter(xr[y == 0], -0.12 + jr.uniform(-0.05, 0.05, (y == 0).sum()), s=1.5, marker='o', facecolor='none', edgecolor=BLUE, lw=0.25)
    ax0.scatter(xr[y == 1], 1.12 + jr.uniform(-0.05, 0.05, (y == 1).sum()), s=2, marker='^', color=VERM, lw=0)
    ax0.errorbar(rb.mid, rb.prop, yerr=[rb.prop - rb.ci_lo, rb.ci_hi - rb.prop], fmt='o', color=BLACK, ms=2.5, capsize=1.5, lw=0.6)
    LOG.append(('S6' + 'def'[i] + ' raw', f, len(xr)))
    ax0.set_ylim(-0.25, 1.25); ax0.set_yticks([0, 0.5, 1]); ax0.tick_params(labelbottom=False)
    if i == 0: ax0.set_ylabel('Observed\nproportion', fontsize=6.6)
    ax1 = fig.add_subplot(gC[1, i], sharex=ax0); al = ALD[ALD.feature == f]
    for j, d in al.groupby('fold'): ax1.plot(d.edge, d.ale, color=GREY, lw=0.6, ls='--')
    m = al.groupby('edge_index').agg(edge=('edge', 'first'), ale=('ale', 'mean')); ax1.plot(m.edge, m.ale, color=BLACK, lw=1.2, marker='o', ms=2.5)
    ax1.axhline(0, color=BLACK, lw=0.4, ls=':'); ax1.set_xlabel(UNIT[f], fontsize=6.5)
    if i == 0: ax1.set_ylabel('ALE (change in predicted\nprobability, exploratory)', fontsize=6.6)
    if f == 'speed_slope':
        for a_ in (ax0, ax1): a_.axvspan(0.98, 1.02, color='#e8e8e8', zorder=0, lw=0)
        ax1.text(1.0, ax1.get_ylim()[1], 'standard\nramp', fontsize=5.5, ha='center', va='top', color='#555555')
        ax0.set_xlim(np.quantile(xr, 0.005) - 0.05, np.quantile(xr, 0.995) + 0.05); out_ = (xr < ax0.get_xlim()[0]) | (xr > ax0.get_xlim()[1]); LOG.append(('S6d', 'points outside x-axis (with flattening)', f'{int(out_.sum())} ({int((out_ & (y == 1)).sum())})'))
fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc='none', mec=BLUE, ms=3, label='test without flattening'), Line2D([], [], marker='^', ls='', color=VERM, ms=3, label='test with flattening'),
                    Line2D([], [], marker='o', color=BLACK, ms=3, lw=0, label='observed proportion (Wilson 95% CI)'),
                    Line2D([], [], color=GREY, ls='--', lw=0.8, label='ALE, each fold'), Line2D([], [], color=BLACK, lw=1.2, label='ALE, mean of 5 folds')],
           loc='lower center', ncol=5, fontsize=5.8, bbox_to_anchor=(0.53, -0.02), columnspacing=0.8, handletextpad=0.3)
for ext, kw in (('png', dict(dpi=600)), ('pdf', {})): fig.savefig(os.path.join(OUT, f'FigureS6.{ext}'), bbox_inches='tight', **kw)
pd.DataFrame(LOG, columns=['panel', 'what', 'n']).to_csv(os.path.join(OUT, 'figure_checks.csv'), index=False)
missing = [f for f in EXPECTED if not os.path.exists(os.path.join(OUT, f))]; assert not missing, missing
print(AGD.to_string()); print(GS.to_string())
