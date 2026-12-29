# -*- coding: utf-8 -*-
"""⑫ 보충 그림 — AI 이차 분석의 풀이 과정과 모델별 결과 · 예측값 (Supplementary Figures S1–S5 + Table S1).
양식은 본문 그림(make_figures.py)과 같다: 제목 없음 · 패널 문자 · Okabe–Ito 색 + 모양 · 600 dpi PNG + PDF · 174 mm 폭.
값의 출처: PI 실행본 results_o2p_ai_v2_pi(요약 · fold · A3_oof · A2_per_test · importance)와
supp_ai_oof.py가 다시 만든 참가자별 OOF 예측(Linux 재실행; PI fold 값과의 차이는 match_check.csv — 요약 수치는 모두 PI CSV).
그림에서 새로 계산한 값(보정 구간 · Bland–Altman 등)은 supp_checks.csv에 남긴다. 참가자 단위 입력은 로컬 전용.
실행: python supp_ai_figures.py <results_o2p_ai_v2_pi> <supp_oof_dir> <out_dir> <results_o2p_ai_v2_xai>
2026-10-23 본문 중복 제거: S3c · S3e · S4c 삭제, S3 확률 분포는 HGB · MLP만(LR · RF = Fig. 5d), S4a 제목 수치 삭제(Fig. 5b), S5b GRU 열 삭제(Fig. 5f · g) · κ 제목 삭제(Fig. 5c), S6a 순열 막대 삭제(Fig. 5e) → SHAP 막대 + 순열 순위 숫자, Table S1은 본문 · Fig. 5에 없는 값만.
"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from sklearn.metrics import roc_curve, roc_auc_score

AI, OOF, OUT, XAI = sys.argv[1:5]   # XAI = results_o2p_ai_v2_xai (S6 원고판)
os.makedirs(OUT, exist_ok=True)
BLUE, VERM, GREEN, ORANGE, PURPLE, SKY, GREY, BLACK = '#0072B2', '#D55E00', '#009E73', '#E69F00', '#CC79A7', '#56B4E9', '#9a9a9a', '#000000'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'legend.fontsize': 7, 'legend.frameon': False, 'pdf.fonttype': 42})
MM = 1 / 25.4
ra = lambda f: pd.read_csv(os.path.join(AI, f))
ro = lambda f: pd.read_csv(os.path.join(OOF, f))
CHK = []
# 모델마다 색 · 모양 · 선을 고정(본문 Fig. 5과 같은 이름)
STY = {'LR': (BLACK, 'o', '-'), 'Linear': (BLACK, 'o', '-'), 'Ridge': (SKY, 's', '-.'), 'RF': (BLUE, '^', '--'),
       'HGB': (GREEN, 'D', ':'), 'MLP': (ORANGE, 'v', (0, (5, 1, 1, 1, 1, 1))), 'CNN': (GREEN, 'D', ':'), 'GRU': (VERM, '^', '--')}
NAME = {'LR': 'Logistic regression', 'Linear': 'Linear regression', 'Ridge': 'Ridge regression', 'RF': 'Random forest',
        'HGB': 'Gradient boosting', 'MLP': 'Multilayer perceptron', 'CNN': 'Convolutional network', 'GRU': 'Recurrent network (GRU)'}

def letter(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')
def save(fig, name):
    for ext, kw in (('png', dict(dpi=600)), ('pdf', {})):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), bbox_inches='tight', **kw)
    plt.close(fig)
def _pt(ax):                                                   # 축 높이 1 = 몇 pt (줄 간격을 물리 단위로)
    return ax.figure.get_size_inches()[1] * 72 * ax.get_position().height
def box(ax, x, y, w, h, txt, fc='#f2f2f2', ec='#555555', fs=6.3, lw=0.6, n=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012', fc=fc, ec=ec, lw=lw))
    lines = txt.split('\n'); pad = 4 / _pt(ax); tx = x + 0.012
    if n is not None:                                          # 단계 번호: 머리말 앞 검은 원(항상 동그랗게 — 마커)
        ax.plot(tx + 0.008, y + h - pad - 0.5 * (fs + 1) / _pt(ax), 'o', ms=fs + 2.5, color=BLACK, clip_on=False)
        ax.text(tx + 0.008, y + h - pad - 0.5 * (fs + 1) / _pt(ax), str(n), color='white', fontsize=fs - 0.5, fontweight='bold', ha='center', va='center')
        tx += 0.024
    ax.text(tx, y + h - pad, lines[0], fontsize=fs + 0.6, fontweight='bold', va='top', ha='left')
    if len(lines) > 1:
        ax.text(x + 0.012, y + h - pad - 1.55 * (fs + 1) / _pt(ax), '\n'.join(lines[1:]), fontsize=fs, va='top', ha='left', linespacing=1.4)
def arrow(ax, x0, y0, x1, y1, txt=None):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.7, color='#333333', mutation_scale=7))
    if txt: ax.text((x0 + x1) / 2 + 0.006, (y0 + y1) / 2, txt, fontsize=5.8, color='#333333', va='center')

S1, F1, C1 = ra('A1_summary.csv'), ra('A1_folds.csv'), ra('A1_compare.csv')
S3, F3, C3 = ra('A3_summary.csv'), ra('A3_folds.csv'), ra('A3_compare.csv')
S2, EP, FLOW = ra('A2_summary.csv'), ra('A2_epochs.csv'), ra('sample_flow.csv').set_index('step').n
A4R = ra('A4_repeat.csv').iloc[0]
fl = lambda k: int(FLOW[k])

# ===================== Figure S1: 과제 개요 (2026-10-23 표본 흐름 · 시간 창은 본문 Fig. 1로 옮김) =====================
fig = plt.figure(figsize=(174 * MM, 82 * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
TASKS = [
 ('A1  Predict flattening 2 min before the end', '#fbe3d6',
  'Input: 21 variables available at that time (gas exchange, HR,\nspeed, body size; Fig. 1b)\nTarget: flattening (O₂ pulse slope ≤ 0 over the final 120 s)\nModels: LR · RF · HGB · MLP, and a prior-only reference\nMetric: AUC; each ML model vs LR (paired, Holm)\nRule: predictable if the lower 95% limit of AUC > 0.5'),
 ('A3  Estimate peak O₂ pulse without gas analysis', '#dbeaf6',
  'Input: 11 variables (HR at 10 and 12 km·h⁻¹, HR–speed slope,\nwarm-up HR, HRmax, peak speed, duration, age, sex, height, weight)\nTarget: peak O₂ pulse (mL·beat⁻¹)\nModels: Linear · Ridge · RF · HGB · MLP, and a mean-only reference\nMetric: MAE, R²; each ML model vs linear (paired, Holm)'),
 ('A2  Reconstruct the O₂ pulse curve without gas analysis', '#dff1ea',
  'Input: HR and speed every 5 s (tier 1); + respiratory rate and\nminute ventilation (tier 2)\nTarget: VO₂(t) → O₂ pulse = VO₂/HR → slope over final 120 s\nModels: Ridge · CNN · GRU (Keras)\nMetric: Cohen κ with the measured classification; rule κ 0.40'),
 ('A4  Curve-shape phenotypes (unsupervised)', '#efe6f1',
  f"Input: whole-test O₂ pulse curve in 20 bins, scaled to its maximum\n(first test of each participant, n = {fl('A4 first tests')})\nModel: Gaussian mixture, k = 1–6, chosen by BIC\nMetric: κ of cluster membership in {fl('A4 repeat pairs')} repeat pairs\n(not a prediction model; reported in the main text only)")]
for i, (h, fc, t) in enumerate(TASKS):
    x, y = (0.03, 0.515)[i % 2], (0.58, 0.18)[i // 2]
    box(ax, x, y, 0.455, 0.37, h + '\n' + t, fc=fc, fs=6.0)
ax.text(0.03, 0.13, f"Sample: all {fl('A1 / A2 tests')} evaluable adult tests from {fl('A1 / A2 participants')} participants (Fig. 1a). A1 and A3: nested cross-validation by participant (Fig. S2);\n"
        'out-of-fold predictions in Figs. S3 and S4. A2: five participant-grouped folds; 15% of training participants held out for early stopping (Fig. S5).', fontsize=6.0, va='top', color='#333333')
save(fig, 'FigureS1')

# ===================== Figure S2: 중첩 교차검증 · 통계 =====================
fig = plt.figure(figsize=(174 * MM, 112 * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
letter(ax, 'a', 0.01, 0.945)
ax.text(0.065, 0.955, 'Outer loop: 5 repeats × 5 folds, split by participant', fontsize=6.8, va='center', fontweight='bold')
for r in range(5):
    y = 0.865 - r * 0.05; ax.text(0.058, y + 0.016, f'Repeat {r + 1}', fontsize=5.8, ha='right', va='center')
    for j in range(5):
        ax.add_patch(Rectangle((0.065 + j * 0.068, y), 0.065, 0.032, fc=VERM if j == r else '#cfe0ef', ec='white', lw=0.6))
ax.text(0.065, 0.645, '■', color=VERM, fontsize=7, va='center'); ax.text(0.08, 0.645, 'test fold (about 20% of participants)', fontsize=5.8, va='center')
ax.text(0.31, 0.645, '■', color='#cfe0ef', fontsize=7, va='center'); ax.text(0.325, 0.645, 'training folds', fontsize=5.8, va='center')
ax.text(0.065, 0.615, 'Every fold is the test fold once; one is shown per repeat.\nEach repeat reshuffles participants (seed 20261022 + repeat); all tests of a participant stay in one fold.',
        fontsize=5.6, va='top', color='#444444')
arrow(ax, 0.42, 0.825, 0.465, 0.825)
box(ax, 0.465, 0.71, 0.255, 0.23, 'Inner loop on training folds\nGroupKFold, 3 folds by participant\nrandom search, 20 draws per model\nscore: AUC (A1) or −MAE (A3)\nbest draw refitted on all training folds', fc='#ffffff', fs=5.9, n=1)
arrow(ax, 0.72, 0.825, 0.745, 0.825)
box(ax, 0.745, 0.71, 0.24, 0.23, 'Preprocessing\nmedian imputation of missing\nvalues; standardisation for LR,\nLinear, Ridge and MLP; both\nfitted on training folds only', fc='#ffffff', fs=5.9, n=2)
letter(ax, 'b', 0.01, 0.50)
box(ax, 0.065, 0.31, 0.285, 0.22, 'Predict the outer test fold\nA1: probability of flattening\nA3: peak O₂ pulse (mL·beat⁻¹)\none out-of-fold prediction per test\nand repeat; fold metric: AUC and\nBrier score, or MAE and R²', fc='#ffffff', fs=5.9, n=3)
arrow(ax, 0.35, 0.405, 0.375, 0.405)
box(ax, 0.375, 0.31, 0.295, 0.22, 'Summarise 25 fold values\nmean with Nadeau–Bengio corrected\nt interval: variance × (1/25 + n_test/n_train)\nA1: predictable if lower limit > 0.5\nA3: compared with the mean-only model', fc='#ffffff', fs=5.9, n=4)
arrow(ax, 0.67, 0.405, 0.695, 0.405)
box(ax, 0.695, 0.31, 0.29, 0.22, 'Compare with the linear reference\nfold-wise paired difference\n(ML − LR in AUC; ML − Linear in MAE)\nwith the same corrected interval;\nHolm across 3 (A1) or 4 (A3) models', fc='#ffffff', fs=5.9, n=5)
letter(ax, 'c', 0.01, 0.215)
grid = [('LR', 'C (inverse regularisation)', 'log-uniform 10⁻³–10²'),
        ('RF', '200 trees; max depth, min leaf size, features per split', '{None, 3, 5, 8} · {1, 5, 10, 20} · {√p, 0.5, 1.0}'),
        ('HGB', 'learning rate; max depth; leaves; min leaf; L2', '0.01–0.3 · {None, 3, 5} · {7, 15, 31} · {10, 20, 40} · {0, 0.1, 1}'),
        ('MLP', 'hidden layers; L2 penalty α; initial learning rate', '(16) (32) (32, 16) (64, 32) · 10⁻⁴–1 · 10⁻⁴–10⁻²; early stopping'),
        ('Ridge', 'α (A3 only)', 'log-uniform 10⁻³–10³'), ('Linear', 'none (A3 reference)', '—')]
ax.text(0.065, 0.215, 'Model', fontsize=6, fontweight='bold', va='center'); ax.text(0.15, 0.215, 'Tuned in the inner loop', fontsize=6, fontweight='bold', va='center'); ax.text(0.52, 0.215, 'Search space', fontsize=6, fontweight='bold', va='center')
ax.plot([0.065, 0.985], [0.198, 0.198], color=BLACK, lw=0.5)
for i, (m, a_, b_) in enumerate(grid):
    y = 0.175 - i * 0.03; ax.text(0.065, y, m, fontsize=5.9, va='center'); ax.text(0.15, y, a_, fontsize=5.9, va='center'); ax.text(0.52, y, b_, fontsize=5.9, va='center')
ax.plot([0.065, 0.985], [0.175 - 5.6 * 0.03, 0.175 - 5.6 * 0.03], color=BLACK, lw=0.5)
save(fig, 'FigureS2')

# ===================== Figure S5: A2 재구성 =====================
D2 = ra('A2_per_test.csv')
fig = plt.figure(figsize=(174 * MM, 172 * MM))
ax = fig.add_axes([0, 0.62, 1, 0.38]); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1); letter(ax, 'a', 0.0, 0.93)
box(ax, 0.05, 0.38, 0.19, 0.48, 'Inputs every 5 s\nTier 1: HR, speed\nTier 2: + respiratory rate,\nminute ventilation\n+ elapsed time\n+ age, sex, height,\nweight (repeated)\nstandardised on\ntraining participants', fc='#ffffff', fs=5.8, n=1)
box(ax, 0.29, 0.62, 0.22, 0.24, 'Ridge (α = 1)\neach time point: inputs + causal\n30-, 60-, 120-s running means', fc=STY['Ridge'][0] + '33', fs=5.8, n=2)
box(ax, 0.29, 0.35, 0.22, 0.24, 'CNN\n4 causal dilated Conv1D layers,\n32 filters, kernel 5, dilation 1–8', fc=STY['CNN'][0] + '33', fs=5.8)
box(ax, 0.29, 0.08, 0.22, 0.24, 'GRU\n64 recurrent units →\ndense output at every time point', fc=STY['GRU'][0] + '33', fs=5.8)
for yy in (0.74, 0.47, 0.20): arrow(ax, 0.24, 0.62, 0.29, yy)
box(ax, 0.56, 0.38, 0.19, 0.48, 'Reconstructed VO₂(t)\nnetworks: masked MSE loss,\nAdam 10⁻³, clip 1.0,\nbatch 16, ≤ 150 epochs,\nearly stopping (patience 15)\non 15% held-out\ntraining participants', fc='#ffffff', fs=5.8, n=3)
for yy in (0.74, 0.47, 0.20): arrow(ax, 0.51, yy, 0.56, 0.60)
box(ax, 0.79, 0.38, 0.205, 0.48, 'Classify flattening\nas in the main analysis:\nO₂ pulse = VO₂ / measured HR\n10-s bins, final 120 s\nslope ≤ 0 → flattening\ncompare with measured\nclassification: Cohen κ', fc='#ffffff', fs=5.8, n=4)
arrow(ax, 0.75, 0.62, 0.79, 0.62)
ep = EP.groupby(['tier', 'model']).epochs.agg(['median', 'min', 'max'])
ax.text(0.56, 0.30, 'Epochs at early stopping, median (range) over 5 folds:\n' + '\n'.join(
    f"{'HR + speed' if t == 'HR+speed' else 'HR + speed + RR + VE'}, {m}: {int(r_['median'])} ({int(r_['min'])}–{int(r_['max'])})" for (t, m), r_ in ep.iterrows()),
    fontsize=5.6, va='top', color='#333333')
# (b) 예측 기울기 대 측정 기울기 — 사분면이 곧 혼동표
gs = fig.add_gridspec(2, 2, left=0.20, right=0.86, bottom=0.10, top=0.56, wspace=0.35, hspace=0.42)
for i, tier in enumerate(['HR+speed', 'HR+speed+resp']):
    for j, m in enumerate(['Ridge', 'CNN']):   # GRU는 본문 Fig. 5f · g
        ax = fig.add_subplot(gs[i, j]); d = D2[(D2.tier == tier) & (D2.model == m)]; s_ = S2[(S2.tier == tier) & (S2.model == m)].iloc[0]
        if i == 0 and j == 0: letter(ax, 'b', -0.42, 1.08)
        ok = d.F == d.F_hat
        ax.scatter(d.slope[ok], d.slope_hat[ok], s=4, marker='o', facecolor='none', edgecolor=GREY, lw=0.35)
        ax.scatter(d.slope[~ok], d.slope_hat[~ok], s=5, marker='^', color=VERM, lw=0)
        ax.axhline(0, color=BLACK, lw=0.5, ls=':'); ax.axvline(0, color=BLACK, lw=0.5, ls=':')
        lim = (-3, 3); ax.set_xlim(lim); ax.set_ylim(lim); ax.plot(lim, lim, color=GREY, lw=0.5)
        out = ((d.slope.abs() > 3) | (d.slope_hat.abs() > 3)).sum(); CHK.append(('S5b', tier, m, 'points outside ±3', int(out)))
        n11 = int(((d.F == 1) & (d.F_hat == 1)).sum()); n10 = int(((d.F == 1) & (d.F_hat == 0)).sum())
        n01 = int(((d.F == 0) & (d.F_hat == 1)).sum()); n00 = int(((d.F == 0) & (d.F_hat == 0)).sum())
        assert n11 + n10 + n01 + n00 == s_.n and abs((n11 + n00) / s_.n - s_.agree) < 1e-12
        ax.text(-2.85, -2.85, f'{n11}', fontsize=6, ha='left', va='bottom', color=BLACK)
        ax.text(-2.85, 2.85, f'{n10}', fontsize=6, ha='left', va='top', color=VERM)
        ax.text(2.85, -2.85, f'{n01}', fontsize=6, ha='right', va='bottom', color=VERM)
        ax.text(2.85, 2.85, f'{n00}', fontsize=6, ha='right', va='top')
        ax.set_title(f"{m} · {'HR + speed' if tier == 'HR+speed' else 'HR + speed + RR + VE'}", fontsize=6.6, pad=3)
        CHK.append(('S5b', tier, m, 'confusion 11/10/01/00', f'{n11}/{n10}/{n01}/{n00}'))
        if j == 0: ax.set_ylabel('Slope from reconstructed\nO₂ pulse (mL·beat⁻¹·min⁻¹)', fontsize=6.6)
        if i == 1: ax.set_xlabel('Measured O₂ pulse slope\n(mL·beat⁻¹·min⁻¹)', fontsize=6.6)
fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc='none', mec=GREY, ms=3.5, label='same classification'),
                    Line2D([], [], marker='^', ls='', color=VERM, ms=3.5, label='different classification'),
                    Line2D([], [], ls='', label='points beyond ±3 not shown')],
           loc='lower center', ncol=3, bbox_to_anchor=(0.53, -0.01))
save(fig, 'FigureS5')

if not os.path.exists(os.path.join(OOF, 'match_check.csv')):
    pd.DataFrame(CHK, columns=['panel', 'a', 'b', 'what', 'value']).to_csv(os.path.join(OUT, 'supp_checks.csv'), index=False)
    sys.exit('OOF 재계산이 아직 없다 — S1 · S2 · S5만 그렸다')
MC = ro('match_check.csv')   # 재실행 예측과 PI 실행본의 차이(모델별) — supp_ai_oof.py가 허용 한도를 이미 확인
for _, r_ in MC.iterrows(): CHK.append(('match', r_.check, '', 'max_absdiff vs PI run', float(r_.max_absdiff)))
IMP = ra('importance.csv')
LAB = {'speed_slope': 'Speed slope', 'elapsed_c': 'Elapsed time', 'rer_c': 'RER', 'o2p_slope': 'O₂ pulse slope', 've_c': 'VE', 'vco2_c': 'VCO₂',
       'hr_slope': 'HR slope', 'hr_c': 'HR', 'vevo2_c': 'VE/VO₂', 'vevco2_c': 'VE/VCO₂', 'rr_c': 'RR', 'vo2_slope': 'VO₂ slope', 've_slope': 'VE slope',
       'weight': 'Body mass', 'speed_c': 'Speed', 'height': 'Height', 'sex': 'Sex', 'age': 'Age', 'test_min': 'Test duration', 'hr_at10': 'HR at 10 km·h⁻¹',
       'hr_at12': 'HR at 12 km·h⁻¹', 'hr_speed_slope': 'HR–speed slope', 'speed_max': 'Peak speed', 'hrmax': 'HRmax', 'hr_warm': 'Warm-up HR',
       'vo2_c': 'VO₂', 'o2p_c': 'O₂ pulse', 'phr_c': '%HRmax'}
def imp_panel(ax, task, n=10):
    d = IMP[IMP.task == task].sort_values('importance', ascending=False).head(n)[::-1]
    ax.barh(range(len(d)), d.importance, color=BLUE, height=0.6)
    ax.set_yticks(range(len(d))); ax.set_yticklabels([LAB.get(f, f) for f in d.feature], fontsize=6.3)
    for i, f in enumerate(d.feature): CHK.append(('importance', task, f, 'value', float(d.importance.iloc[i])))
def nb_err(ax, x, mu, lo, hi, c, mk):
    ax.errorbar([x], [mu], yerr=[[mu - lo], [hi - mu]], fmt=mk, color=c, ms=4, capsize=2, lw=0.8, mfc=c)

# ===================== Figure S3: A1 =====================
# (Fig. 5d 중앙값의 출처: 4모델 클래스별 중앙값을 여기서 기록 — Results가 LR · RF 값을 읽는다)
O1 = ro('A1_oof_all.csv'); M1 = ['LR', 'RF', 'HGB', 'MLP']
P1 = O1.groupby(['model', 'id_test']).agg(p=('pred', 'mean'), F=('F', 'first'), k=('pred', 'size')).reset_index()
assert (P1.k == 5).all() and P1.groupby('model').size().eq(834).all()
prev = P1[P1.model == 'LR'].F.mean()
for m in M1:
    for cls in (0, 1): CHK.append(('S3d', m, f'F={cls}', 'median predicted p', float(P1[(P1.model == m) & (P1.F == cls)].p.median())))
fig = plt.figure(figsize=(174 * MM, 64 * MM))
gs = fig.add_gridspec(1, 3, wspace=0.55, width_ratios=[1, 1, 1.2])
ax = fig.add_subplot(gs[0]); letter(ax, 'a', -0.3)
ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls=':')
for m in M1:
    d = P1[P1.model == m]; fpr, tpr, _ = roc_curve(d.F, d.p); c, mk, ls = STY[m]; s_ = S1[S1.model == m].iloc[0]
    ax.plot(fpr, tpr, color=c, ls=ls, lw=0.9, label=m)   # AUC 값은 Fig. 5a
    CHK.append(('S3a', m, 'AUC of 5-repeat mean probability', 'value', float(roc_auc_score(d.F, d.p))))
ax.set_xlabel('1 − specificity'); ax.set_ylabel('Sensitivity'); ax.set_aspect('equal'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(fontsize=5.8, loc='lower right', handlelength=2.0)
ax = fig.add_subplot(gs[1]); letter(ax, 'b', -0.3)
ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls=':')
for m in M1:
    d = P1[P1.model == m].copy(); d['q'] = pd.qcut(d.p, 10, labels=False, duplicates='drop'); g = d.groupby('q').agg(p=('p', 'mean'), o=('F', 'mean'))
    c, mk, ls = STY[m]; ax.plot(g.p, g.o, color=c, ls=ls, lw=0.8, marker=mk, ms=3, mfc='white' if m == 'LR' else c, label=m)
    for q, r_ in g.iterrows(): CHK.append(('S3b', m, f'decile {q}', 'pred/obs', f'{r_.p:.4f}/{r_.o:.4f}'))
ax.set_xlabel('Predicted probability\n(decile mean)'); ax.set_ylabel('Observed proportion'); ax.set_aspect('equal'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(fontsize=5.8, loc='upper left')
ax = fig.add_subplot(gs[2]); letter(ax, 'c', -0.3)
for i, m in enumerate(['HGB', 'MLP']):   # LR · RF는 본문 Fig. 5d
    d = P1[P1.model == m]
    for k_, (cls, c, mk, off) in enumerate(((0, BLUE, 'o', -0.18), (1, VERM, '^', 0.18))):
        y = d[d.F == cls].p.to_numpy(); vp = ax.violinplot(y, positions=[i + off], widths=0.32, showextrema=False)
        for b_ in vp['bodies']: b_.set_facecolor('#e6e6e6'); b_.set_edgecolor('none'); b_.set_alpha(1)
        x = i + off + np.random.default_rng(i * 2 + k_).uniform(-0.07, 0.07, len(y))
        if mk == 'o': ax.scatter(x, y, s=2.5, marker='o', facecolor='none', edgecolor=c, lw=0.3)
        else: ax.scatter(x, y, s=3, marker='^', color=c, lw=0)
        ax.plot([i + off - 0.13, i + off + 0.13], [np.median(y)] * 2, color=BLACK, lw=1)
ax.axhline(prev, color=GREY, lw=0.6, ls='--'); ax.text(1.55, prev, f'observed\n{prev:.2f}', fontsize=5.6, va='center')
ax.set_xticks(range(2)); ax.set_xticklabels([NAME[m].replace(' ', '\n', 1) for m in ['HGB', 'MLP']], fontsize=6.5); ax.set_xlim(-0.5, 2.0); ax.set_ylim(0, 1)
ax.set_ylabel('Predicted probability of flattening\n(out of fold, mean of 5 repeats)')
ax.legend(handles=[Line2D([], [], marker='o', ls='', mfc='none', mec=BLUE, ms=3.5, label=f'No flattening ({(P1[P1.model == "LR"].F == 0).sum()})'),
                   Line2D([], [], marker='^', ls='', color=VERM, ms=3.5, label=f'Flattening ({(P1[P1.model == "LR"].F == 1).sum()})'),
                   Line2D([], [], color=BLACK, lw=1, label='median')], loc='lower left', bbox_to_anchor=(-0.05, 1.0), ncol=1, fontsize=5.6)
save(fig, 'FigureS3')

# ===================== Figure S4: A3 =====================
O3 = ro('A3_oof_all.csv'); M3 = ['Linear', 'Ridge', 'RF', 'HGB', 'MLP']
P3 = O3.groupby(['model', 'id_test']).agg(p=('pred', 'mean'), y=('o2p_max', 'first'), sex=('sex', 'first'), k=('pred', 'size')).reset_index()
assert (P3.k == 5).all()
fig = plt.figure(figsize=(174 * MM, 112 * MM))
gs = fig.add_gridspec(1, 5, left=0.09, right=0.99, top=0.88, bottom=0.57, wspace=0.35)
gs2 = fig.add_gridspec(1, 2, left=0.09, right=0.99, top=0.42, bottom=0.08, wspace=0.75, width_ratios=[2.0, 1.1])
lim = (5, 42)
for i, m in enumerate(M3):
    ax = fig.add_subplot(gs[0, i]); d = P3[P3.model == m]; s_ = S3[S3.model == m].iloc[0]
    if i == 0: letter(ax, 'a', -0.55, 1.18)
    mn, wm = d[d.sex == 0], d[d.sex == 1]
    ax.scatter(mn.y, mn.p, s=3, marker='o', facecolor='none', edgecolor=BLUE, lw=0.3)
    ax.scatter(wm.y, wm.p, s=4, marker='^', color=VERM, lw=0)
    ax.plot(lim, lim, color=BLACK, lw=0.6, ls=':'); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
    out = int(((d.y < lim[0]) | (d.y > lim[1]) | (d.p < lim[0]) | (d.p > lim[1])).sum()); CHK.append(('S4a', m, '', 'points outside axes', out))
    ax.set_title(m, fontsize=6.6, pad=3)   # MAE · R²는 Fig. 5b
    ax.set_xlabel('Measured', fontsize=6.6); ax.set_xticks([10, 20, 30, 40]); ax.set_yticks([10, 20, 30, 40])
    if i == 0: ax.set_ylabel('Predicted peak O₂ pulse\n(mL·beat⁻¹)', fontsize=6.6)
fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc='none', mec=BLUE, ms=3.5, label=f'Men (n = {(P3[P3.model == "Linear"].sex == 0).sum()})'),
                    Line2D([], [], marker='^', ls='', color=VERM, ms=3.5, label=f'Women (n = {(P3[P3.model == "Linear"].sex == 1).sum()})'),
                    Line2D([], [], color=BLACK, ls=':', lw=0.6, label='line of identity')], loc='upper center', ncol=3, bbox_to_anchor=(0.54, 1.0))
ax = fig.add_subplot(gs2[0]); letter(ax, 'b', -0.2)
d = P3[P3.model == 'Linear']; mean_ = (d.p + d.y) / 2; diff = d.p - d.y; bias, sd = diff.mean(), diff.std(ddof=1)
ax.scatter(mean_[d.sex == 0], diff[d.sex == 0], s=3, marker='o', facecolor='none', edgecolor=BLUE, lw=0.3)
ax.scatter(mean_[d.sex == 1], diff[d.sex == 1], s=4, marker='^', color=VERM, lw=0)
for v, ls, lab in ((bias, '-', 'bias'), (bias - 1.96 * sd, '--', '−1.96 SD'), (bias + 1.96 * sd, '--', '+1.96 SD')):
    ax.axhline(v, color=BLACK, lw=0.7, ls=ls); ax.text(40.8, v + 0.25, f'{lab} {v:.2f}'.replace('-', '−'), fontsize=5.8, va='bottom', ha='right')
CHK += [('S4b', 'Linear', '', 'bias', float(bias)), ('S4b', 'Linear', '', 'LoA low', float(bias - 1.96 * sd)), ('S4b', 'Linear', '', 'LoA high', float(bias + 1.96 * sd)),
        ('S4b', 'Linear', '', 'slope of diff on mean', float(np.polyfit(mean_, diff, 1)[0]))]
ax.set_xlim(8, 41.5); ax.set_xlabel('Mean of predicted and measured (mL·beat⁻¹)'); ax.set_ylabel('Predicted − measured\n(mL·beat⁻¹), linear regression')
ax = fig.add_subplot(gs2[1]); letter(ax, 'c', -0.9); imp_panel(ax, 'A3', 8)
ax.set_xlabel('Permutation importance,\nRF (increase in MAE)')
save(fig, 'FigureS4')

# ===================== Table S1: 모델별 결과 · 선택된 하이퍼파라미터 =====================
BP = ro('best_params.csv')
fx = lambda v: f'{v:+.4f}' if abs(v) < 0.001 else f'{v:+.3f}'   # 0에 가까운 하한은 Results와 같은 자릿수(0.0003)
def hp(task, m):
    d = BP[(BP.task == task) & (BP.model == m)].params.map(json.loads)
    if not len(d) or not d.iloc[0]: return '—'
    out = []
    for k in d.iloc[0]:
        v = [x[k] for x in d]
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v if x is not None) and len(set(map(str, v))) > 6:
            out.append(f'{k} {np.median(v):.3g} [{np.percentile(v, 25):.3g}–{np.percentile(v, 75):.3g}]')
        else:
            vc = pd.Series([f'{x:.3g}' if isinstance(x, float) else str(x) for x in v]).value_counts(); out.append(f'{k} {vc.index[0]} ({vc.iloc[0]}/25)')
    return '; '.join(out)
T = []   # 본문 · Fig. 5에 없는 값만: AUC · MAE · R² · κ와 평균만 · A4 행은 뺀다(Fig. 5a–c · Results)
for m in ['Dummy'] + M1:
    s_ = S1[S1.model == m].iloc[0]; c_ = C1[C1.model == m]
    T.append(dict(Task='A1 flattening', Model='Prior only' if m == 'Dummy' else NAME[m], Other=f'Brier score {s_.brier:.3f}',
                  Comparison='' if m in ('Dummy', 'LR') else ('in Results and Fig. 5a' if m == 'RF' else f'{c_.iloc[0]["diff"]:+.3f} ({fx(c_.iloc[0].lo)} to {c_.iloc[0].hi:+.3f})\nHolm P {c_.iloc[0].p_holm:.2f}'.replace('-', '−')),
                  Selected='' if m == 'Dummy' else hp('clf', m)))
for m in M3:
    c_ = C3[C3.model == m]
    T.append(dict(Task='A3 peak O₂ pulse', Model=NAME[m], Other='',
                  Comparison='' if m == 'Linear' else f'{c_.iloc[0]["diff"]:+.3f} ({fx(c_.iloc[0].lo)} to {c_.iloc[0].hi:+.3f})\nHolm P {c_.iloc[0].p_holm:.2f}'.replace('-', '−'),
                  Selected=hp('reg', m)))
for _, s_ in S2.iterrows():
    T.append(dict(Task='A2 curve, ' + ('HR + speed' if s_.tier == 'HR+speed' else '+ RR + VE'), Model=NAME[s_.model],
                  Other=f'agreement {100 * s_.agree:.0f}%; ' + ('predicted flattening in Fig. 5' + ('f' if s_.tier == 'HR+speed' else 'g') if s_.model == 'GRU' else f'predicted flattening {100 * s_.prev_hat:.1f}%') + '; ' + ('VO₂ MAE in Results' if (s_.model == 'GRU' and s_.tier != 'HR+speed') else f'VO₂ MAE {s_.vo2_mae:.0f} (final 120 s {s_.vo2_mae_last120:.0f}) mL·min⁻¹'),
                  Comparison='', Selected='α = 1 (fixed)' if s_.model == 'Ridge' else 'fixed architecture (Fig. S5)'))
TT = pd.DataFrame(T); TT.to_csv(os.path.join(OUT, 'TableS1_models.csv'), index=False)
fig = plt.figure(figsize=(174 * MM, 128 * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
cols = [('Task', 'Task', 0.01, 0.115), ('Model', 'Model', 0.115, 0.265), ('Other', 'Other measures', 0.265, 0.50), ('Comparison', 'Difference from the linear reference (95% CI)', 0.50, 0.70), ('Selected', 'Selected settings (25 outer folds)', 0.70, 0.995)]
import textwrap
y = 0.975
for _k, nm, x0, x1 in cols: ax.text(x0, y, textwrap.fill(nm, int((x1 - x0) * 125)), fontsize=6.0, fontweight='bold', va='top')
y -= 0.06; ax.plot([0.01, 0.995], [y + 0.008] * 2, color=BLACK, lw=0.6)
prev_task = None
for _, r_ in TT.iterrows():
    wr = {c: '\n'.join(textwrap.fill(part, int((x1 - x0) * 150)) for part in str(r_[c]).replace(' -', ' −').split('\n')) for c, _h, x0, x1 in cols}
    wr['Task'] = textwrap.fill(r_.Task, 14) if r_.Task != prev_task else ''
    nl = max(v.count('\n') + 1 for v in wr.values())
    if r_.Task.split()[0] != (prev_task or '').split(' ')[0] and prev_task: ax.plot([0.01, 0.995], [y + 0.006] * 2, color='#bbbbbb', lw=0.4)
    for c, _h, x0, x1 in cols: ax.text(x0, y, wr[c], fontsize=5.6, va='top', linespacing=1.3)
    y -= 0.0165 * nl + 0.007; prev_task = r_.Task
ax.plot([0.01, 0.995], [y + 0.006] * 2, color=BLACK, lw=0.6)
ax.text(0.01, y - 0.005, 'Area under the curve, mean absolute error, R² and κ of every model are in Fig. 5a–c. Comparison = fold-wise paired difference from LR (AUC) or linear regression (MAE),\nmean of 25 outer folds with Nadeau–Bengio corrected 95% CI, Holm-adjusted. Selected settings: most frequent value (count of 25) or median [IQR] of the inner-loop choice.',
        fontsize=5.4, va='top', color='#333333')
save(fig, 'TableS1')

# ===================== Figure S6: A1 RF 사후 설명 (원고판) =====================
# 분석 산출 그림(results_o2p_ai_v2_xai/FigureS6.png)과 같은 자료 · 같은 그림. 본문과 겹치지 않게 a의 순열 중요도 막대(Fig. 5e)를 빼고 SHAP 막대 옆에 순열 순위만 숫자로 둔다.
from scipy import stats as _st
from matplotlib.colors import LinearSegmentedColormap
rx = lambda f: pd.read_csv(os.path.join(XAI, f))
FE = ra('features_A1_A3.csv').set_index('id_test'); SUM = rx('X1_shap_summary.csv'); S0 = rx('X1_shap_values_rep0.csv'); assert len(S0) == 834
GPD, GS, ALD, RBD = rx('X2_grouped.csv'), rx('X2_summary.csv'), rx('X3_ale.csv'), rx('X3_raw_bins.csv')
yv = FE.loc[S0.id_test].F.to_numpy(); jr = np.random.default_rng(20261023)
ALE_F = ['speed_slope', 'elapsed_c', 'rer_c']
UNIT = {'speed_slope': 'Speed slope over the preceding 2 min\n(km·h⁻¹·min⁻¹)', 'elapsed_c': 'Elapsed time 2 min before the end (min)', 'rer_c': 'RER 2 min before the end'}
fig = plt.figure(figsize=(174 * MM, 170 * MM))
gA = fig.add_gridspec(1, 2, left=0.13, right=0.97, top=0.95, bottom=0.66, wspace=0.75, width_ratios=[1, 1.25])
ax = fig.add_subplot(gA[0]); letter(ax, 'a', -0.6)
t10 = SUM.sort_values('rank_mean_abs_shap_rep0').head(10)[::-1]
ax.barh(range(10), t10.mean_abs_shap_rep0, color=VERM, height=0.6); ax.set_yticks(range(10)); ax.set_yticklabels([LAB[f] for f in t10.feature], fontsize=6.3)
for i, (v, r) in enumerate(zip(t10.mean_abs_shap_rep0, t10.rank_perm_importance)): ax.text(v, i, f'  {int(r)}', fontsize=5.6, va='center')
ax.set_xlabel('Mean |SHAP|\n(predicted probability)'); ax.set_xlim(0, t10.mean_abs_shap_rep0.max() * 1.25)
CHK.append(('S6a', 'top10 by SHAP', '', 'permutation ranks', ' '.join(str(int(r)) for r in t10.rank_perm_importance[::-1])))
ax = fig.add_subplot(gA[1]); letter(ax, 'b', -0.42)
cm = LinearSegmentedColormap.from_list('bv', [BLUE, '#d9d9d9', VERM])
o6 = SUM.sort_values('rank_mean_abs_shap_rep0').head(6).feature.tolist()[::-1]
for i, f in enumerate(o6):
    v = S0[f].to_numpy(); q = _st.rankdata(FE.loc[S0.id_test, f].to_numpy()) / len(v)
    ax.scatter(v, i + jr.uniform(-0.28, 0.28, len(v)), c=q, cmap=cm, s=2.2, linewidth=0, vmin=0, vmax=1); CHK.append(('S6b', f, '', 'points', len(v)))
ax.axvline(0, color=BLACK, lw=0.5); ax.set_yticks(range(6)); ax.set_yticklabels([LAB[f] for f in o6], fontsize=6.3)
ax.set_xlabel('SHAP value (change in predicted\nprobability of flattening)')
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cm), ax=ax, fraction=0.05, pad=0.02, ticks=[0, 1]); cb.ax.set_yticklabels(['low', 'high'], fontsize=6); cb.set_label('Input value (rank)', fontsize=6)
gB = fig.add_gridspec(1, 1, left=0.30, right=0.68, top=0.56, bottom=0.44)
ax = fig.add_subplot(gB[0]); letter(ax, 'c', -0.42)
GSo = GS.sort_values('mean')
for i, g in enumerate(GSo.group):
    r_ = GSo[GSo.group == g].iloc[0]; d = GPD[GPD.group == g].importance
    ax.barh(i, r_['mean'], color=BLUE, height=0.55, alpha=0.85)
    ax.scatter(d, i + jr.uniform(-0.15, 0.15, len(d)), s=7, marker='o', facecolor='white', edgecolor=BLACK, lw=0.5, zorder=3)
    ax.scatter(r_.sum_single_perm, i, s=20, marker='|', color=VERM, lw=1.2, zorder=4)
ax.set_yticks(range(len(GSo))); ax.set_yticklabels([f'{g} ({n})' for g, n in zip(GSo.group, GSo.n_features)], fontsize=6.3); ax.axvline(0, color=BLACK, lw=0.5)
ax.set_xlabel('Decrease in AUC when the whole group is permuted')
ax.legend(handles=[Line2D([], [], color=BLUE, lw=5, alpha=0.85, label='mean of 5 folds'), Line2D([], [], marker='o', ls='', mfc='white', mec=BLACK, ms=3.5, label='fold'),
                   Line2D([], [], marker='|', ls='', color=VERM, ms=7, mew=1.2, label='sum of single-input importances')], loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=5.8)
gC = fig.add_gridspec(2, 3, left=0.09, right=0.98, top=0.35, bottom=0.09, wspace=0.42, hspace=0.08, height_ratios=[1, 1.4])
for i, f in enumerate(ALE_F):
    rb = RBD[RBD.feature == f]; xr = FE[f].to_numpy(); yy_ = FE.F.to_numpy()
    ax0 = fig.add_subplot(gC[0, i]); letter(ax0, 'def'[i], -0.3, 1.08)
    ax0.scatter(xr[yy_ == 0], -0.12 + jr.uniform(-0.05, 0.05, (yy_ == 0).sum()), s=1.5, marker='o', facecolor='none', edgecolor=BLUE, lw=0.25)
    ax0.scatter(xr[yy_ == 1], 1.12 + jr.uniform(-0.05, 0.05, (yy_ == 1).sum()), s=2, marker='^', color=VERM, lw=0)
    ax0.errorbar(rb.mid, rb.prop, yerr=[rb.prop - rb.ci_lo, rb.ci_hi - rb.prop], fmt='o', color=BLACK, ms=2.5, capsize=1.5, lw=0.6)
    ax0.set_ylim(-0.25, 1.25); ax0.set_yticks([0, 0.5, 1]); ax0.tick_params(labelbottom=False); CHK.append(('S6' + 'def'[i], f, '', 'raw points', len(xr)))
    if i == 0: ax0.set_ylabel('Observed\nproportion', fontsize=6.6)
    ax1 = fig.add_subplot(gC[1, i], sharex=ax0); al = ALD[ALD.feature == f]
    for j, d in al.groupby('fold'): ax1.plot(d.edge, d.ale, color=GREY, lw=0.6, ls='--')
    mm = al.groupby('edge_index').agg(edge=('edge', 'first'), ale=('ale', 'mean')); ax1.plot(mm.edge, mm.ale, color=BLACK, lw=1.2, marker='o', ms=2.5)
    ax1.axhline(0, color=BLACK, lw=0.4, ls=':'); ax1.set_xlabel(UNIT[f], fontsize=6.5)
    if i == 0: ax1.set_ylabel('ALE (change in predicted\nprobability, exploratory)', fontsize=6.6)
    if f == 'speed_slope':
        for a_ in (ax0, ax1): a_.axvspan(0.98, 1.02, color='#e8e8e8', zorder=0, lw=0)
        ax0.set_xlim(np.quantile(xr, 0.005) - 0.05, np.quantile(xr, 0.995) + 0.05)
        out_ = (xr < ax0.get_xlim()[0]) | (xr > ax0.get_xlim()[1]); CHK.append(('S6d', 'points outside x-axis (with flattening)', '', '', f'{int(out_.sum())} ({int((out_ & (yy_ == 1)).sum())})'))
fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc='none', mec=BLUE, ms=3, label='test without flattening'), Line2D([], [], marker='^', ls='', color=VERM, ms=3, label='test with flattening'),
                    Line2D([], [], marker='o', color=BLACK, ms=3, lw=0, label='observed proportion (Wilson 95% CI)'),
                    Line2D([], [], color=GREY, ls='--', lw=0.8, label='ALE, each fold'), Line2D([], [], color=BLACK, lw=1.2, label='ALE, mean of 5 folds')],
           loc='lower center', ncol=5, fontsize=5.8, bbox_to_anchor=(0.53, -0.02), columnspacing=0.8, handletextpad=0.3)
save(fig, 'FigureS6')

pd.DataFrame(CHK, columns=['panel', 'a', 'b', 'what', 'value']).to_csv(os.path.join(OUT, 'supp_checks.csv'), index=False)
print('all done')
