# -*- coding: utf-8 -*-
"""⑫ 원고용 그림 Figure 1–5. Figure 1(표본 흐름 · 분석 창, 2026-10-23 보충 S1에서 승격) + Figure 2–5(분석 그림 G3+G5(Fig. 2) · G4(Fig. 3) · G7+G8(Fig. 4) · AI G3(Fig. 5), 2026-10-23 두 번 통합).
원칙: 그림 안 제목 없음 · 패널 문자 a/b/c · 색 + 모양(원/삼각형) + 선 모양(실선/점선)으로 구분(색각 이상 대응, Okabe–Ito)
· 값은 결과 CSV에서만 읽는다(분석 결과 폴더는 읽기만) · 600 dpi PNG + 벡터 PDF.
실행: python make_figures.py <results_o2p_v3_pi> <results_o2p_ai_v2_pi> <out_dir> <results_o2p_ai_v2_supp_oof>
Fig. 5d만 재실행 OOF(supp_ai_oof.py)를 쓴다 — LR · RF는 PI fold 값과 같음을 확인하고 쓴다. A2_per_test · 재실행 OOF는 참가자 단위(로컬 전용).
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

V3, AI, OUT, SUPP = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
BLUE, VERM, GREY, BLACK = '#0072B2', '#D55E00', '#9a9a9a', '#000000'   # Okabe–Ito
# 2026-10-26 저널 그림 규정: Arial/Helvetica, 글자 8–12 pt → Liberation Sans(Arial과 글자 폭 동일; 없는 글자 ⁻ 등은 DejaVu Sans로 대체), 모든 글자 ≥ 8 pt
plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'legend.fontsize': 8, 'legend.frameon': False, 'pdf.fonttype': 42})
MM = 1 / 25.4
r = lambda f: pd.read_csv(os.path.join(V3, f))
ra = lambda f: pd.read_csv(os.path.join(AI, f))
rng = np.random.default_rng(20261022)
LOG = []; SIZE_FAIL = []

def letter(ax, s, x=-0.16):
    ax.text(x, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')

def save(fig, name):
    for ext, kw in (('png', dict(dpi=600)), ('pdf', {})):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), bbox_inches='tight', pad_inches=0.02, **kw)
    plt.close(fig)
    from PIL import Image as _I
    im = _I.open(os.path.join(OUT, f'{name}.png')); w_mm, h_mm = (v / 600 * 25.4 for v in im.size)
    if not (w_mm <= 174.5 and h_mm <= 234): print('SIZE FAIL', name, round(w_mm, 1), round(h_mm, 1)); SIZE_FAIL.append(name)   # 폭 ≤ 174 mm, 높이 ≤ 234 mm
    im.convert('RGB').save(os.path.join(OUT, f'{name}.tif'), dpi=(600, 600), compression='tiff_lzw')   # 제출용 RGB TIFF
    LOG.append((name, 'size_mm', round(w_mm, 1), round(h_mm, 1)))

def ci_err(est, lo, hi): return np.array([[est - lo], [hi - est]])

# ---------- Figure 1: 표본 흐름 · 분석 창 (2026-10-23 보충 S1에서 승격) ----------
from matplotlib.patches import FancyBboxPatch, Rectangle
SF = r('sample_flow.csv').set_index('step'); P1c = r('P1_prevalence.csv').iloc[0]; G3c = r('figures/G3a_data.csv')
sf = lambda k: int(SF.loc[k, 'tests']); sp = lambda k: int(SF.loc[k, 'participants'])
n_m, n_w = int((G3c.sex == 'Male').sum()), int((G3c.sex == 'Female').sum())
assert sf('tests_total') - sf('excl_speed_channel_anomaly') - sf('excl_user_signal_741_1_539_1') - sf('excl_no_exercise_end') - sf('excl_age_lt18') - sf('excl_not_evaluable_main') == sf('evaluable_adult')
assert sf('screen_30pct_set_aside') + sf('sealed_tests') == sf('evaluable_adult') and n_m + n_w == sf('P1_sealed_first_tests') == int(P1c.n)
def fbox(ax, x, y, w, h, head, body, fc='#ffffff', ec='#555555', lw=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.01', fc=fc, ec=ec, lw=lw))
    pt = ax.figure.get_size_inches()[1] * 72 * ax.get_position().height
    ax.text(x + 0.012, y + h - 4 / pt, head, fontsize=8, fontweight='bold', va='top')
    if body: ax.text(x + 0.012, y + h - 4 / pt - 1.6 * 7.6 / pt, body, fontsize=8, va='top', linespacing=1.35)
def farrow(ax, x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.7, color='#333333', mutation_scale=7))
fig = plt.figure(figsize=(172 * MM, 150 * MM))
ax = fig.add_axes([0, 0.40, 1, 0.60]); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.text(0.0, 0.985, 'a', fontsize=10, fontweight='bold', va='top')
fbox(ax, 0.04, 0.84, 0.34, 0.13, 'Open registry (PhysioNet)', f"{sf('tests_total')} maximal treadmill tests\n{sp('tests_total')} amateur and professional athletes")
fbox(ax, 0.52, 0.80, 0.45, 0.17, 'Excluded tests',
     f"signal artefacts: {sf('excl_speed_channel_anomaly') + sf('excl_user_signal_741_1_539_1')} (implausible gas signals {sf('excl_user_signal_741_1_539_1')}, post hoc)\n"
     f"age < 18 years: {sf('excl_age_lt18')}\n< 8 valid 10-s bins in the final 120 s: {sf('excl_not_evaluable_main')}")
farrow(ax, 0.21, 0.84, 0.21, 0.70); farrow(ax, 0.21, 0.77, 0.52, 0.885)
fbox(ax, 0.04, 0.58, 0.34, 0.12, 'Evaluable adult tests', f"{sf('evaluable_adult')} tests from {sp('evaluable_adult')} participants")
fbox(ax, 0.52, 0.56, 0.45, 0.15, 'Secondary machine-learning analyses', f"all {sf('evaluable_adult')} evaluable tests ({sp('evaluable_adult')} participants),\nparticipant-grouped cross-validation (Fig. 5)", fc='#f2f2f2')
farrow(ax, 0.38, 0.64, 0.52, 0.64)
farrow(ax, 0.12, 0.58, 0.12, 0.49); farrow(ax, 0.34, 0.58, 0.34, 0.49)
fbox(ax, 0.02, 0.31, 0.235, 0.18, 'Screening subset (30%)', f"{sf('screen_30pct_set_aside')} tests, {sp('screen_30pct_set_aside')} participants\nfeasibility and definitions\nbefore the plan was fixed", fc='#f2f2f2')
fbox(ax, 0.27, 0.31, 0.27, 0.18, 'Sealed subset (70%)', f"{sf('sealed_tests')} tests, {sp('sealed_tests')} participants\nopened after the plan was\nrecorded (participant-level split)")
farrow(ax, 0.34, 0.31, 0.22, 0.17); farrow(ax, 0.48, 0.31, 0.62, 0.17)
fbox(ax, 0.04, 0.03, 0.36, 0.14, 'Prevalence (first test per participant)', f"{sf('P1_sealed_first_tests')} tests ({n_m} men, {n_w} women)\nflattening in {int(P1c.k)} (Figs. 2–4)")
fbox(ax, 0.50, 0.03, 0.36, 0.14, 'Test–retest agreement', f"{sf('P2_sealed_pairs')} participants with two tests\n(first two tests; Fig. 2b)")
LOG.append(('Fig1a', 'flow', f"{sf('tests_total')}/{sf('evaluable_adult')}/{sf('sealed_tests')}/{sf('P1_sealed_first_tests')}/{sf('P2_sealed_pairs')}", int(P1c.k)))
# (b) 분석 창 — 운동 종료 기준
ax = fig.add_axes([0.17, 0.07, 0.78, 0.27]); ax.text(-0.2, 1.06, 'b', transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')
ax.set_xlim(-300, 20); ax.set_ylim(0.2, 6.3); ax.spines['left'].set_visible(False); ax.set_yticks([])
rows = [(5.0, 'Primary', [(-120, 0, BLACK)], '10-s bins, least-squares slope of O₂ pulse; slope ≤ 0 = flattening'),
        (4.0, 'Window', [(-60, 0, GREY), (-180, 0, GREY)], 'sensitivity: 60-s and 180-s windows (pre-specified)'),
        (3.0, 'Bin width', [(-120, 0, GREY)], 'sensitivity: 30-s bins over the final 120 s (pre-specified)'),
        (2.0, 'Protocol', [(-120, 0, BLUE)], 'rate of speed increase over the final 120 s (data-informed categories)'),
        (1.0, 'Prediction', [(-240, -120, VERM)], 'A1 inputs: means and slopes before the prediction time')]
for y, lab, bars, note in rows:
    for k_, (a, b, c) in enumerate(bars):
        hh = 0.42 if len(bars) == 1 else 0.3
        yy = y if len(bars) == 1 else y + (0.17 if k_ == 0 else -0.17)
        ax.add_patch(Rectangle((a, yy - hh / 2), b - a, hh, fc=c, ec='none', alpha=0.9 if c != GREY else 0.6))
    if lab == 'Primary':
        for t in range(-120, 1, 10): ax.plot([t, t], [y - 0.21, y + 0.21], color='white', lw=0.6)
    ax.text(-305, y, lab, ha='right', va='center', fontsize=8, fontweight='bold')
    ax.text(-295, y + (0.35 if len(bars) > 1 else 0.24), note, fontsize=8, va='bottom', ha='left')   # 글자가 막대 위에(겹침 없음)
ax.axvline(0, color=BLACK, lw=0.8); ax.text(-3, 5.95, 'end of exercise', fontsize=8, ha='right', va='bottom')
ax.axvline(-120, color=VERM, lw=0.7, ls='--', ymax=0.27); ax.text(-124, 0.3, 'prediction time', fontsize=8, color=VERM, ha='right', va='bottom')
ax.set_xticks([-300, -240, -180, -120, -60, 0]); ax.set_xlabel('Time relative to the end of exercise (s)')
save(fig, 'Figure1')

# ---------- Figure 2: 일차 결과(a 기울기 분포 · b 재검사 쌍) + 견고성(c 유병률 · d κ 숲 그림) — 2026-10-23 기존 Fig. 2 · 3 통합, 패널에 Results 수치 ----------
G3a = r('figures/G3a_data.csv'); G3b = r('figures/G3b_data.csv'); P1 = r('P1_prevalence.csv').iloc[0]; P2 = r('P2_kappa.csv').iloc[0]
S = r('sensitivity.csv'); PH = r('posthoc.csv'); PH = PH[PH.analysis.isin(['P1', 'P2'])]
fig = plt.figure(figsize=(174 * MM, 150 * MM))
gt = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.35, top=0.97, bottom=0.66, left=0.09, right=0.98)
gb = fig.add_gridspec(1, 2, wspace=0.95, top=0.53, bottom=0.12, left=0.30, right=0.80)
# (a) 510 첫 검사의 기울기(성별은 Fig. 3a)
ax = fig.add_subplot(gt[0]); letter(ax, 'a', x=-0.13)
d = G3a.slope.to_numpy(); f = d <= 0
assert len(d) == int(P1.n) and int(f.sum()) == int(P1.k)
vp = ax.violinplot(d, positions=[0], widths=0.9, showextrema=False, vert=False)
for b_ in vp['bodies']: b_.set_facecolor('#e6e6e6'); b_.set_edgecolor('none'); b_.set_alpha(1)
yj = rng.uniform(-0.28, 0.28, len(d))
ax.scatter(d[~f], yj[~f], s=4, marker='o', facecolor='none', edgecolor=BLUE, linewidth=0.4)
ax.scatter(d[f], yj[f], s=5, marker='^', color=VERM, linewidth=0)
m, se_ = d.mean(), d.std(ddof=1) / np.sqrt(len(d)); t = stats.t.ppf(0.975, len(d) - 1)
ax.errorbar(m, -0.45, xerr=t * se_, fmt='D', ms=4, color=BLACK, capsize=2, lw=0.8)
ax.axvline(0, color=BLACK, lw=0.6, ls=':')
ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_ylim(-0.6, 1.05)
ax.set_xlabel('O₂ pulse slope, final 120 s (mL·beat⁻¹·min⁻¹)')
ax.text(0.01, 0.99, f'slope ≤ 0: {int(P1.k)} of {int(P1.n)}\n{100 * P1.p:.1f}% (95% CI {100 * P1.lo:.1f}–{100 * P1.hi:.1f})',
        transform=ax.transAxes, fontsize=8, va='top', ha='left', color=VERM)
ax.legend(handles=[Line2D([], [], marker='^', ls='', color=VERM, ms=4, label='Flattening (slope ≤ 0)'),
                   Line2D([], [], marker='o', ls='', mfc='none', mec=BLUE, ms=4, label='No flattening'),
                   Line2D([], [], marker='D', ls='', color=BLACK, ms=3.5, label=f'Mean (95% CI) {m:.2f}')], loc='upper right', fontsize=8)
LOG.append(('Fig2a', int(P1.n), int(P1.k), round(m, 3)))
# (b) 재검사 59쌍
ax = fig.add_subplot(gt[1]); letter(ax, 'b', x=-0.22)
for _, q in G3b.iterrows():
    ch = str(q.F1) != str(q.F2)
    ax.plot([0, 1], [q.slope1, q.slope2], color=VERM if ch else GREY, lw=0.8 if ch else 0.5, ls='-' if ch else '--', alpha=0.9 if ch else 0.6, zorder=2 if ch else 1)
ax.axhline(0, color=BLACK, lw=0.6, ls=':')
ax.set_xticks([0, 1]); ax.set_xticklabels(['Test 1', 'Test 2']); ax.set_xlim(-0.2, 1.2); ax.set_ylabel('O₂ pulse slope (mL·beat⁻¹·min⁻¹)')
yl_ = ax.get_ylim(); ax.set_ylim(yl_[0] - 0.35 * (yl_[1] - yl_[0]), yl_[1])   # 아래는 범례 자리
ax.text(0.5, 1.0, f'κ {P2.kappa:.2f} ({P2.lo:.2f} to {P2.hi:.2f}); {int(P2.n_pairs)} pairs; agreement {100 * P2.agree:.0f}%'.replace('-', '−'),
        transform=ax.transAxes, ha='center', va='bottom', fontsize=8)
ax.legend(handles=[Line2D([], [], color=VERM, lw=0.9, label=f'Classification changed ({int(P2.discordant)})'),
                   Line2D([], [], color=GREY, lw=0.6, ls='--', label=f'Unchanged: both flattening {int(P2.both_pos)}, neither {int(P2.both_neg)}')], loc='lower left', fontsize=8)
assert int(P2.discordant) == sum(str(a) != str(b) for a, b in zip(G3b.F1, G3b.F2)) and len(G3b) == int(P2.n_pairs)
assert int(P2.both_pos) + int(P2.both_neg) + int(P2.discordant) == int(P2.n_pairs)
# (c, d) 견고성 숲 그림 — 주 분석 줄 음영
LAB = {'main': 'Primary (120 s, 10-s bins)', 'SE1': '30-s bins', 'SE2': '60-s window', 'SE3': '180-s window', 'SE4': 'All ages (incl. < 18 y)',
       'SE5': 'All sealed tests (clustered CI)', 'SE6': 'Full data set (incl. screening subset)', 'SE7': 'Peak RER ≥ 1.05 only',
       'SE8': 'Standard ramp only', 'PH1': 'Excl. peak RER outside 0.9–1.6', 'PH2': 'Excl. all flagged outlier candidates'}
ORDER = ['main', 'SE1', 'SE2', 'SE3', 'SE4', 'SE5', 'SE6', 'SE7', 'SE8', 'PH1', 'PH2']
D = pd.concat([S, PH[['id', 'label', 'analysis', 'est', 'lo', 'hi', 'n']]])
axc = fig.add_axes([0.31, 0.12, 0.14, 0.41]); axd = fig.add_axes([0.665, 0.12, 0.14, 0.41], sharey=axc)   # 값 열(8 pt)이 들어갈 자리
for ax, an in ((axc, 'P1'), (axd, 'P2')):
    ax.axhspan(len(ORDER) - 1.5, len(ORDER) - 0.5, color='#eeeeee', zorder=0)
    for yi, k in enumerate(ORDER):
        q = D[(D.id == k) & (D.analysis == an)]; y = len(ORDER) - 1 - yi
        if q.empty or pd.isna(q.est.iloc[0]):
            ax.text(1.03, y, 'not applicable', transform=ax.get_yaxis_transform(), fontsize=8, va='center', color='#555555'); continue
        q = q.iloc[0]
        mk, fc = ('D', BLACK) if k == 'SE8' else (('o', BLACK) if k.startswith(('main', 'SE')) else ('o', 'white'))
        sc = 100 if an == 'P1' else 1
        ax.errorbar(sc * q.est, y, xerr=sc * ci_err(q.est, q.lo, q.hi), fmt=mk, mfc=fc, mec=BLACK, ecolor=BLACK, ms=4, capsize=2, lw=0.8, zorder=3)
        txt = (f'{100 * q.est:.1f} ({100 * q.lo:.1f}–{100 * q.hi:.1f}); {int(q.n)}' if an == 'P1'
               else f'{q.est:.2f} ({q.lo:.2f} to {q.hi:.2f}); {int(q.n)}'.replace('-', '−'))
        ax.text(1.03, y, txt, transform=ax.get_yaxis_transform(), fontsize=8, va='center', fontweight='bold' if k == 'main' else 'normal')
        LOG.append(('Fig2' + ('c' if an == 'P1' else 'd'), k, txt))
axc.text(1.03, len(ORDER) - 0.35, '% (95% CI); tests', transform=axc.get_yaxis_transform(), fontsize=8, va='bottom', color='#555555')
axd.text(1.03, len(ORDER) - 0.35, 'κ (95% CI); pairs', transform=axd.get_yaxis_transform(), fontsize=8, va='bottom', color='#555555')
axc.axvline(10, color=VERM, ls='--', lw=0.7)
for xv, ls in ((20, ':'), (35, '-.')):
    axc.axvline(xv, color=GREY, lw=0.7, ls=ls)
axd.axvline(0.40, color=VERM, ls='--', lw=0.7); axd.axvline(0, color=GREY, lw=0.5, ls=':')
axc.set_yticks(range(len(ORDER))); axc.set_yticklabels([LAB[k] for k in ORDER][::-1]); axc.get_yticklabels()[-1].set_fontweight('bold')
axc.set_ylim(-0.6, len(ORDER) - 0.4); axc.set_xlim(0, 72); axd.set_xlim(-0.32, 0.56)
plt.setp(axd.get_yticklabels(), visible=False)
axc.set_xlabel('Prevalence (%)'); axd.set_xlabel('Cohen κ'); letter(axc, 'c', x=-1.95); letter(axd, 'd', x=-0.14)
fig.legend(handles=[Line2D([], [], marker='o', ls='', color=BLACK, ms=4, label='Pre-specified'),
                    Line2D([], [], marker='D', ls='', color=BLACK, ms=4, label='Data-informed'),
                    Line2D([], [], marker='o', ls='', mfc='white', mec=BLACK, ms=4, label='Post hoc'),
                    Line2D([], [], color=VERM, ls='--', lw=0.7, label='Decision threshold'),
                    Line2D([], [], color=GREY, ls=':', lw=0.7, label='Perim et al. 20%'),
                    Line2D([], [], color=GREY, ls='-.', lw=0.7, label='Mainzer et al. 35%')], loc='lower center', ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.01), handlelength=1.8, columnspacing=1.0)
save(fig, 'Figure2')

# ---------- Figure 3 (이전 Fig. 4) ----------
G4 = r('G4_strata.csv'); G4d = r('figures/G4_data.csv')
LV = {'sex': (['Male', 'Female'], ['Men', 'Women']), 'age': (['18–29', '30–39', '≥40'], ['18–29 y', '30–39 y', '≥ 40 y']),
      'ramp': (['slow (≤0.98)', 'standard (0.98–1.02]', 'fast (>1.02)'], ['Slower\n(≤ 0.98)', 'Standard\n(0.98–1.02)', 'Faster\n(> 1.02)'])}
fig, axs = plt.subplots(1, 3, figsize=(174 * MM, 62 * MM), sharey=True, gridspec_kw=dict(width_ratios=[2, 3, 3], wspace=0.12))
for ax, (st, (lvls, labs)), L in zip(axs, LV.items(), 'abc'):
    for i, lv in enumerate(lvls):
        q = G4[(G4.stratifier == st) & (G4.level == lv)].iloc[0]; pts = G4d[(G4d.stratifier == st) & (G4d.level == lv)]
        assert len(pts) == int(q.n) and int(pts.F.sum()) == int(q.k)
        x = i + rng.uniform(-0.25, 0.25, len(pts)); yv = 100 * pts.F.to_numpy() + rng.uniform(-2.5, 2.5, len(pts))
        f = pts.F.to_numpy() == 1
        ax.scatter(x[f], yv[f], s=2.5, marker='^', color=VERM, alpha=0.5, linewidth=0)
        ax.scatter(x[~f], yv[~f], s=2.5, marker='o', facecolor='none', edgecolor=BLUE, alpha=0.5, linewidth=0.3)
        ax.errorbar(i, 100 * q.p, yerr=100 * ci_err(q.p, q.lo, q.hi), fmt='o', color=BLACK, ms=4.5, capsize=2.5, lw=0.9, zorder=5)
        ax.text(i + 0.12, 100 * q.p, f'{100 * q.p:.1f}%', fontsize=8, va='center')
    ax.set_xticks(range(len(lvls))); ax.set_xticklabels([f'{lb}\nn = {int(G4[(G4.stratifier == st) & (G4.level == lv)].n.iloc[0])}' for lb, lv in zip(labs, lvls)])
    ax.set_xlim(-0.6, len(lvls) - 0.4); letter(ax, L)
axs[0].set_ylabel('Flattening (%)'); axs[0].set_ylim(-6, 106)
axs[2].set_xlabel('Speed increase, final 120 s\n(km·h⁻¹·min⁻¹)', fontsize=8)
save(fig, 'Figure3')

# ---------- Figure 4: 정의 의존성(a, b) + 마지막 120 s 반응(c–e) — 2026-10-23 기존 Fig. 5 · 6 통합(같은 Results 소절), 패널에 Results 수치 ----------
S3 = r('S3_definitions.csv'); K3 = r('S3_def_kappa.csv'); S1v = r('S1_vo2plateau.csv').set_index('group')
K3o = K3[K3.def1 != K3.def2]; K3p = K3o[K3o.def1 == 'D120 (primary)'].set_index('def2')
G8 = r('figures/G8_data.csv'); G8['vl'] = G8.v / 1000
fig = plt.figure(figsize=(174 * MM, 122 * MM))
gt = fig.add_gridspec(1, 2, wspace=0.08, width_ratios=[1, 1], top=0.97, bottom=0.62, left=0.13, right=0.97)
gb = fig.add_gridspec(1, 3, wspace=0.42, top=0.47, bottom=0.08, left=0.07, right=0.97)
axa = fig.add_subplot(gt[0]); axb = fig.add_subplot(gt[1], sharey=axa)
defs = list(S3.definition); Y = {d: len(defs) - 1 - i for i, d in enumerate(defs)}
for i, q in enumerate(S3.itertuples()):
    axa.errorbar(100 * q.p, Y[q.definition], xerr=100 * ci_err(q.p, q.lo, q.hi), fmt='o' if i == 0 else 's', color=BLACK, mfc=BLACK if i == 0 else 'white', ms=4.5, capsize=2, lw=0.8)
    axa.text(100 * q.hi + 1.2, Y[q.definition], f'{100 * q.p:.1f}% ({int(q.k)}/{int(q.n)})', fontsize=8, va='center')
axa.set_yticks([Y[d] for d in defs]); axa.set_yticklabels(defs); axa.set_xlabel('Prevalence (%)'); axa.set_xlim(0, 74); axa.set_ylim(-0.6, len(defs) - 0.4)
for d in defs[1:]:
    q = K3p.loc[d]
    axb.errorbar(q.kappa, Y[d], xerr=ci_err(q.kappa, q.lo, q.hi), fmt='s', mfc='white', color=BLACK, ms=4.5, capsize=2, lw=0.8)
    axb.text(q.hi + 0.02, Y[d], f'{q.kappa:.2f} ({q.lo:.2f}–{q.hi:.2f})', fontsize=8, va='center')
axb.text(0.02, Y[defs[0]], 'reference definition', fontsize=8, va='center', color='#555555')
axb.text(0.98, 0.99, f'any two of the five\ndefinitions: κ {K3o.kappa.min():.2f}–{K3o.kappa.max():.2f}', transform=axb.transAxes, fontsize=8, ha='right', va='top', color='#333333')
axb.set_xlim(0, 1); axb.set_xlabel('Cohen κ with D120'); plt.setp(axb.get_yticklabels(), visible=False)
letter(axa, 'a', x=-0.30); letter(axb, 'b', x=-0.04)
LOG.append(('Fig4ab', f'{100 * S3.p.iloc[1:].min():.1f}–{100 * S3.p.iloc[1:].max():.1f}', f'{K3p.kappa.min():.2f}–{K3p.kappa.max():.2f}', f'{K3o.kappa.min():.2f}–{K3o.kappa.max():.2f}'))
pos, neg = S1v.loc['F_pos'], S1v.loc['F_neg']
nF = G8[G8.main_F == 1].id_test.nunique(); nN = G8[G8.main_F == 0].id_test.nunique()
assert (nF, nN) == (int(pos.n), int(neg.n)), (nF, nN)
NOTE = {'vl': [('VO₂ slope ≤ 0, % (95% CI)', '#333333'), (f'{100 * pos.p:.1f} ({100 * pos.lo:.1f}–{100 * pos.hi:.1f}); {int(pos.vo2_plateau)}/{int(pos.n)}', VERM),
               (f'{100 * neg.p:.1f} ({100 * neg.lo:.1f}–{100 * neg.hi:.1f}); {int(neg.vo2_plateau)}/{int(neg.n)}', BLUE)],
        'h': [('HR slope, median (IQR)', '#333333'), (f'{pos.hr_slope_median:.1f} ({pos.hr_slope_q1:.1f}–{pos.hr_slope_q3:.1f})', VERM),
              (f'{neg.hr_slope_median:.1f} ({neg.hr_slope_q1:.1f}–{neg.hr_slope_q3:.1f})', BLUE)]}
for k, (col, yl, L) in enumerate((('o2p', 'O₂ pulse (mL·beat⁻¹)', 'c'), ('vl', 'VO₂ (L·min⁻¹)', 'd'), ('h', 'Heart rate (beats·min⁻¹)', 'e'))):
    ax = fig.add_subplot(gb[k])
    for _, g in G8.groupby('id_test'): ax.plot(g.tsec, g[col], color='#d9d9d9', lw=0.25, zorder=1)
    for fv, c, ls, mk, lab in ((0.0, BLUE, '-', 'o', 'No flattening'), (1.0, VERM, '--', '^', 'Flattening')):
        a_ = G8[G8.main_F == fv].groupby('tsec')[col].agg(['mean', 'std', 'count'])
        h = stats.t.ppf(0.975, a_['count'] - 1) * a_['std'] / np.sqrt(a_['count'])
        ax.fill_between(a_.index, a_['mean'] - h, a_['mean'] + h, color=c, alpha=0.2, lw=0, zorder=2)
        ax.plot(a_.index, a_['mean'], color=c, ls=ls, marker=mk, ms=2.5, lw=1.1, zorder=3, label=f'{lab} (n = {G8[G8.main_F == fv].id_test.nunique()})')
    ax.set_xlabel('Time before end (s)'); ax.set_ylabel(yl); ax.set_xlim(-120, 0); letter(ax, L, x=-0.30)
    lo_, hi_ = np.nanpercentile(G8[col], [1, 99]); ax.set_ylim(lo_, hi_ + 0.42 * (hi_ - lo_))   # 위 30%는 수치 자리
    for j, (t, c) in enumerate(NOTE.get(col, [])):
        ax.text(0.03, 0.97 - 0.075 * j, t, transform=ax.transAxes, fontsize=8, color=c, va='top', ha='left',
                bbox=dict(facecolor='white', edgecolor='none', pad=0.6, alpha=0.9), zorder=6)
    if col == 'o2p': ax.legend(loc='upper left', fontsize=8, handlelength=2.2, borderaxespad=0.3)
    pass   # 단위(beats·min⁻¹ per min)는 범례에
LOG.append(('Fig4c-e', nF, nN, f'{int(pos.vo2_plateau)}/{int(neg.vo2_plateau)}'))
save(fig, 'Figure4')

# ---------- Figure 5 (2026-10-23 이전 Fig. 7 → 6 → 5) ----------
A1f = ra('A1_folds.csv'); A1s = ra('A1_summary.csv').set_index('model'); A3f = ra('A3_folds.csv'); A3s = ra('A3_summary.csv').set_index('model'); A2 = ra('A2_summary.csv')
# 2026-10-26 배치(글자 ≥ 8 pt): 세 줄 — a · b(모델별 값은 x축 눈금 글자로) / c · d / e · f · g
fig = plt.figure(figsize=(171 * MM, 210 * MM))
g1 = fig.add_gridspec(1, 2, width_ratios=[4, 5.3], wspace=0.32, top=0.975, bottom=0.725, left=0.085, right=0.995)
g2 = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.45, top=0.60, bottom=0.41, left=0.085, right=0.995)
g3 = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.62, top=0.255, bottom=0.055, left=0.165, right=0.995)
for pos, F, Sm, col, lo, hi, models, yl, L in ((0, A1f, A1s, 'auc', 'lo', 'hi', ['LR', 'RF', 'HGB', 'MLP'], 'AUC (outer folds)', 'a'),
                                               (1, A3f, A3s, 'mae', 'mae_lo', 'mae_hi', ['Linear', 'Ridge', 'RF', 'HGB', 'MLP'], 'MAE, peak O₂ pulse\n(mL·beat⁻¹)', 'b')):
    ax = fig.add_subplot(g1[pos]); letter(ax, L, -0.2 if pos == 0 else -0.17)
    labs = []
    for i, m in enumerate(models):
        v = F[F.model == m][col].to_numpy(); assert len(v) == int(Sm.loc[m, 'n_folds'])
        ax.scatter(i - 0.12 + rng.uniform(-0.08, 0.08, len(v)), v, s=5, marker='o', facecolor='none', edgecolor=GREY, linewidth=0.5)
        est = Sm.loc[m, col]; ax.errorbar(i + 0.15, est, yerr=ci_err(est, Sm.loc[m, lo], Sm.loc[m, hi]), fmt='D', color=BLACK, ms=3.5, capsize=2, lw=0.8)
        labs.append(f'{m}\n{est:.2f}\n{Sm.loc[m, lo]:.2f}–{Sm.loc[m, hi]:.2f}' + (f'\nR² {Sm.loc[m, "r2"]:.2f}' if pos == 1 else ''))
        LOG.append(('Fig5' + L, m, round(est, 2), f'{Sm.loc[m, lo]:.2f}–{Sm.loc[m, hi]:.2f}'))
    ax.set_xticks(range(len(models))); ax.set_xticklabels(labs, linespacing=1.15); ax.set_ylabel(yl); ax.set_xlim(-0.6, len(models) - 0.4)
    if pos == 0:
        ax.axhline(0.5, color=VERM, ls='--', lw=0.7); c1 = ra('A1_compare.csv').set_index('model').loc['RF']
        ax.set_ylim(0.49, 0.80); ax.text(-0.5, 0.795, f'RF − LR {c1["diff"]:.3f}, Holm P = {c1.p_holm:.2f}', fontsize=8, va='top', color='#222222')
    else:
        ax.axhline(A3s.loc['Dummy', 'mae'], color=GREY, ls=':', lw=0.7); c3 = ra('A3_compare.csv')
        ax.set_ylim(2.1, 4.35); ax.text(-0.5, 4.32, f'Mean-only model {A3s.loc["Dummy", "mae"]:.2f} (dotted line)\nML vs linear: Holm P ≥ {c3.p_holm.min():.2f}', fontsize=8, va='top', color='#222222')
ax = fig.add_subplot(g2[0]); letter(ax, 'c', -0.16)
for i, q in enumerate(A2.itertuples()):
    y = len(A2) - 1 - i; resp = q.tier.endswith('resp')
    ax.errorbar(q.kappa, y, xerr=ci_err(q.kappa, q.lo, q.hi), fmt='^' if resp else 'o', mfc=BLACK if resp else 'white', color=BLACK, ms=4, capsize=2, lw=0.8)
    ax.text(q.hi + 0.03, y, f'{q.kappa:.2f} ({q.lo:.2f}–{q.hi:.2f})', fontsize=8, va='center', color='#222222', zorder=4,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.3))   # 0.40 선 위에서도 읽히게
ax.set_yticks(range(len(A2))); ax.set_yticklabels([f'{q.model}' for q in A2.itertuples()][::-1]); ax.axvline(0.40, color=VERM, ls='--', lw=0.7, zorder=1)
ax.set_xlim(0, 1); ax.set_ylim(-0.6, len(A2) - 0.4); ax.set_xlabel('Cohen κ vs measured')
ax.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec=BLACK, ms=4, label='HR + speed'),
                   Line2D([], [], marker='^', ls='', color=BLACK, ms=4, label='HR + speed + RR + VE')], loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=8, columnspacing=0.8, handletextpad=0.2, borderaxespad=0.2)
MC = pd.read_csv(os.path.join(SUPP, 'match_check.csv')).set_index('check').max_absdiff
assert max(MC[f'A1_folds.csv {c} {m}'] for c in ('auc', 'brier') for m in ('LR', 'RF')) < 1e-9   # LR · RF = PI 실행과 같은 예측
O1 = pd.read_csv(os.path.join(SUPP, 'A1_oof_all.csv')); P1 = O1[O1.model.isin(['LR', 'RF'])].groupby(['model', 'id_test']).agg(p=('pred', 'mean'), F=('F', 'first'), k=('pred', 'size')).reset_index()
assert (P1.k == 5).all() and P1.groupby('model').size().eq(len(P1) // 2).all()
ax = fig.add_subplot(g2[1]); letter(ax, 'd', -0.24)
for i, m in enumerate(['LR', 'RF']):
    d = P1[P1.model == m]
    for cls, c, mk, off in ((0, BLUE, 'o', -0.2), (1, VERM, '^', 0.2)):
        y = d[d.F == cls].p.to_numpy(); vp = ax.violinplot(y, positions=[i + off], widths=0.34, showextrema=False)
        for b_ in vp['bodies']: b_.set_facecolor('#e6e6e6'); b_.set_edgecolor('none'); b_.set_alpha(1)
        x = i + off + rng.uniform(-0.08, 0.08, len(y))
        if mk == 'o': ax.scatter(x, y, s=2.5, marker='o', facecolor='none', edgecolor=c, linewidth=0.3)
        else: ax.scatter(x, y, s=3, marker='^', color=c, linewidth=0)
        ax.plot([i + off - 0.14, i + off + 0.14], [np.median(y)] * 2, color=BLACK, lw=1)
        LOG.append(('Fig5d', m, int(cls), len(y)))
ax.set_xticks([0, 1]); ax.set_xticklabels([f'LR\nAUC {A1s.loc["LR", "auc"]:.2f}', f'RF\nAUC {A1s.loc["RF", "auc"]:.2f}']); ax.set_xlim(-0.55, 1.55); ax.set_ylim(0, 1)
ax.set_ylabel('Predicted probability\nof flattening')
ax.legend(handles=[Line2D([], [], marker='o', ls='', mfc='none', mec=BLUE, ms=3.5, label='No flattening'),
                   Line2D([], [], marker='^', ls='', color=VERM, ms=3.5, label='Flattening')], loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=8, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.2)
IMP = ra('importance.csv'); IMP = IMP[IMP.task == 'A1'].sort_values('importance', ascending=False).head(6)[::-1]
LAB = {'speed_slope': 'Speed slope', 'elapsed_c': 'Elapsed time', 'rer_c': 'RER', 'o2p_slope': 'O₂ pulse slope', 've_c': 'VE', 'vco2_c': 'VCO₂',
       'hr_slope': 'HR slope', 'hr_c': 'HR', 'vevo2_c': 'VE/VO₂', 'vevco2_c': 'VE/VCO₂'}
ax = fig.add_subplot(g3[0]); letter(ax, 'e', -0.9)
ax.barh(range(len(IMP)), IMP.importance, color=BLUE, height=0.6)
for k_, v_ in enumerate(IMP.importance): ax.text(v_ + 0.001, k_, f'{v_:.3f}', fontsize=8, va='center')
ax.set_xlim(0, IMP.importance.max() * 1.55); ax.set_xticks([0, 0.02, 0.04]); ax.set_yticks(range(len(IMP))); ax.set_yticklabels([LAB.get(f, f) for f in IMP.feature])
ax.set_xlabel('Permutation importance\n(decrease in AUC, RF)')
D2 = ra('A2_per_test.csv')
for j, (tier, L) in enumerate((('HR+speed', 'f'), ('HR+speed+resp', 'g'))):
    ax = fig.add_subplot(g3[1 + j]); letter(ax, L, -0.42 if j == 0 else -0.3)
    d = D2[(D2.tier == tier) & (D2.model == 'GRU')]; q = A2[(A2.tier == tier) & (A2.model == 'GRU')].iloc[0]; same = d.F == d.F_hat
    ax.scatter(d.slope[same], d.slope_hat[same], s=3, marker='o', facecolor='none', edgecolor=GREY, linewidth=0.3)
    ax.scatter(d.slope[~same], d.slope_hat[~same], s=4, marker='^', color=VERM, linewidth=0)
    ax.axhline(0, color=BLACK, lw=0.5, ls=':'); ax.axvline(0, color=BLACK, lw=0.5, ls=':'); ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
    n = {(a_, b_): int(((d.F == a_) & (d.F_hat == b_)).sum()) for a_ in (0, 1) for b_ in (0, 1)}
    ax.text(-2.85, -2.85, n[1, 1], fontsize=8, va='bottom'); ax.text(-2.85, 2.85, n[1, 0], fontsize=8, va='top', color=VERM)
    ax.text(2.85, -2.85, n[0, 1], fontsize=8, va='bottom', ha='right', color=VERM); ax.text(2.85, 2.85, n[0, 0], fontsize=8, va='top', ha='right')
    ax.set_title(('GRU, HR + speed' if j == 0 else 'GRU, + RR + VE') + f'\nκ {q.kappa:.2f} ({q.lo:.2f}–{q.hi:.2f})\nflattening {100 * q.prev_hat:.1f}%\n(measured {100 * d.F.mean():.1f}%)', fontsize=8, pad=4, linespacing=1.15)
    LOG.append(('Fig5' + L + ' title', tier, f'{q.kappa:.2f} ({q.lo:.2f}–{q.hi:.2f})', f'{100 * q.prev_hat:.1f}/{100 * d.F.mean():.1f}'))
    ax.set_xlabel('Measured slope')
    if j == 0: ax.set_ylabel('Slope of reconstructed\nO₂ pulse')
    LOG.append(('Fig5' + L, tier, f"{n[1,1]}/{n[1,0]}/{n[0,1]}/{n[0,0]}", int(((d.slope.abs() > 3) | (d.slope_hat.abs() > 3)).sum())))
save(fig, 'Figure5')
pd.DataFrame(LOG).to_csv(os.path.join(OUT, 'figure_checks.csv'), index=False)
assert not SIZE_FAIL, SIZE_FAIL
print('Figures 1–5 written to', OUT)
