"""ph1 — 심사 뒤 추가한 사후 분석(OQ-21 · 22 · 25). 사전지정: ../analysis_plan.md 'ph1 사전지정'.
입력은 주 분석 노트북이 만든 per_test.csv(읽기만; 환경변수 O2P_V3, 기본 ../results_o2p_v3). 사용: python ph1b.py <결과 폴더>"""
import sys, os, json, hashlib, platform, datetime
from importlib import metadata
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.environ.get('O2P_V3') or os.path.join(HERE, '..', 'results_o2p_v3')   # per_test.csv · P2_kappa.csv
sys.path.insert(0, os.path.join(HERE, '..', 'checks'))
from runinfo import start, finish
OUT = sys.argv[1]
SEED, NB, Z = 20261021, 2000, stats.norm.ppf(.975)
EXPECTED = ['run_info.json', 'engine_check.csv', 'ph1_icc.csv', 'ph1_ba.csv', 'ph1_cat3.csv', 'ph1_rer.csv', 'ph1_rer_excl.csv',
            'ph1_interval.csv', 'ph1_vo2up.csv', 'figures/F1_ba.png', 'figures/F1_data.csv']
start(OUT, EXPECTED)

def sha(p):
    h = hashlib.sha256(); h.update(open(p, 'rb').read()); return h.hexdigest()

# ── 통계 함수 ──
def icc21(x, y):
    """ICC(2,1) 절대 일치 = McGraw & Wong ICC(A,1). 행 = 대상, 열 = 검사. CI는 McGraw & Wong(1996) F 기반."""
    Y = np.column_stack([x, y]).astype(float) if np.ndim(x) == 1 else np.asarray(x, float)
    n, k = Y.shape; gm = Y.mean()
    ssr = k * ((Y.mean(1) - gm) ** 2).sum(); ssc = n * ((Y.mean(0) - gm) ** 2).sum(); sse = ((Y - gm) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    icc = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    a = k * icc / (n * (1 - icc)); b = 1 + k * icc * (n - 1) / (n * (1 - icc))
    v = (a * msc + b * mse) ** 2 / ((a * msc) ** 2 / (k - 1) + (b * mse) ** 2 / ((n - 1) * (k - 1)))
    Fl, Fu = stats.f.ppf(.975, n - 1, v), stats.f.ppf(.975, v, n - 1)
    lo = n * (msr - Fl * mse) / (Fl * (k * msc + (k * n - k - n) * mse) + n * msr)
    hi = n * (Fu * msr - mse) / (k * msc + (k * n - k - n) * mse + n * Fu * msr)
    return dict(icc=icc, lo=lo, hi=hi, sem=np.sqrt(mse), mdc95=Z * np.sqrt(2) * np.sqrt(mse), msr=msr, msc=msc, mse=mse)
def icc_other(Y):   # 엔진 검증용 ICC(1,1) · ICC(3,1)
    Y = np.asarray(Y, float); n, k = Y.shape; gm = Y.mean()
    ssr = k * ((Y.mean(1) - gm) ** 2).sum(); ssc = n * ((Y.mean(0) - gm) ** 2).sum(); sse = ((Y - gm) ** 2).sum() - ssr - ssc
    msr, mse = ssr / (n - 1), sse / ((n - 1) * (k - 1)); msw = (ssc + sse) / (n * (k - 1))
    return (msr - msw) / (msr + (k - 1) * msw), (msr - mse) / (msr + (k - 1) * mse)
def koo(lo, hi):
    lab = lambda v: 'poor' if v < .5 else 'moderate' if v < .75 else 'good' if v < .9 else 'excellent'
    return lab(lo) if lab(lo) == lab(hi) else f'{lab(lo)}–{lab(hi)}'
def ba(x, y):
    d = y - x; m = (x + y) / 2; n = len(d); md, sd = d.mean(), d.std(ddof=1); se_b = sd / np.sqrt(n); se_l = np.sqrt(3 * sd**2 / n); t = stats.t.ppf(.975, n - 1)
    lr = stats.linregress(m, d); tq = stats.t.ppf(.975, n - 2)
    return dict(n=n, bias=md, bias_lo=md - t * se_b, bias_hi=md + t * se_b, sd_diff=sd,
                loa_lo=md - Z * sd, loa_lo_lo=md - Z * sd - t * se_l, loa_lo_hi=md - Z * sd + t * se_l,
                loa_hi=md + Z * sd, loa_hi_lo=md + Z * sd - t * se_l, loa_hi_hi=md + Z * sd + t * se_l,
                prop_slope=lr.slope, prop_lo=lr.slope - tq * lr.stderr, prop_hi=lr.slope + tq * lr.stderr)
def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); po = np.mean(a == b); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return np.nan if pe >= 1 else (po - pe) / (1 - pe)
def wkappa(a, b, K=3, w='linear'):
    O = np.zeros((K, K)); np.add.at(O, (a, b), 1); O /= O.sum(); E = np.outer(O.sum(1), O.sum(0))
    i, j = np.indices((K, K)); W = np.abs(i - j) / (K - 1) if w == 'linear' else ((i - j) / (K - 1)) ** 2
    de = (W * E).sum(); return np.nan if de == 0 else 1 - (W * O).sum() / de
def ac1(a, b, K=3):
    po = np.mean(a == b); pi = np.array([(np.mean(a == q) + np.mean(b == q)) / 2 for q in range(K)]); pe = (pi * (1 - pi)).sum() / (K - 1)
    return (po - pe) / (1 - pe)
def boot(fn, *arrs, nb=NB, seed=SEED):
    r = np.random.default_rng(seed); n = len(arrs[0]); est = fn(*arrs); bs = []
    for _ in range(nb):
        i = r.integers(0, n, n); bs.append(fn(*[x[i] for x in arrs]))
    bs = np.array(bs, float); ok = ~np.isnan(bs)
    return dict(est=est, lo=np.percentile(bs[ok], 2.5), hi=np.percentile(bs[ok], 97.5), boot_undefined=int((~ok).sum()))
def wilson(k, n): return proportion_confint(k, n, method='wilson')
def p2_dec(lo, hi): return '개인 고유 특성으로 볼 수 없다(상한 < 0.40)' if hi < .40 else '재현된다(하한 ≥ 0.40)' if lo >= .40 else '판정 불가'

# ── 엔진 검증 ──
SF = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]])   # Shrout & Fleiss 1979 Table 1
i1, i3 = icc_other(SF); i2 = icc21(SF, None)['icc']
eng = [dict(check='S&F ICC(1,1)=0.17', a=round(i1, 2), b=.17), dict(check='S&F ICC(2,1)=0.29', a=round(i2, 2), b=.29),
       dict(check='S&F ICC(3,1)=0.71', a=round(i3, 2), b=.71)]
r = np.random.default_rng(SEED)
for s in range(3):
    a = r.integers(0, 3, 60); b = np.where(r.random(60) < .6, a, r.integers(0, 3, 60))
    from sklearn.metrics import cohen_kappa_score
    eng.append(dict(check=f'wkappa linear sim{s}', a=wkappa(a, b), b=cohen_kappa_score(a, b, weights='linear')))
    eng.append(dict(check=f'wkappa quadratic sim{s}', a=wkappa(a, b, w='q'), b=cohen_kappa_score(a, b, weights='quadratic')))
E = pd.DataFrame(eng); E['absdiff'] = (E.a - E.b).abs()

# ── 쌍 만들기(v3 규칙) ──
T = pd.read_csv(os.path.join(V3, 'per_test.csv')); T['fail'] = T['fail'].fillna('')
ok = (T.fail == '') & (T.adult == True) & (T.sealed == True)
def pairs(col_eval):
    D = T[ok & (T[col_eval] == True)].sort_values(['subj', 'age', 'k'])
    g = D.groupby('subj'); first = g.nth(0).set_index('subj'); second = g.nth(1).set_index('subj')
    return first.loc[second.index], second
A, B = pairs('main_evaluable')
k0 = kappa(A.main_F.astype(bool).values, B.main_F.astype(bool).values)
p2v3 = pd.read_csv(os.path.join(V3, 'P2_kappa.csv')).iloc[0]
eng.append(dict(check='v3 P2 kappa reproduce', a=k0, b=p2v3.kappa)); eng.append(dict(check='v3 P2 n_pairs', a=len(A), b=p2v3.n_pairs))
eng.append(dict(check='v3 P2 discordant', a=int((A.main_F.astype(bool).values != B.main_F.astype(bool).values).sum()), b=p2v3.discordant))
_x, _y = A.main_slope.values, B.main_slope.values; _q, _d = ba(_x, _y), [v - u for u, v in zip(_x, _y)]   # BA 대조: 정의대로 직접 계산
_m = sum(_d) / len(_d); _s = (sum((v - _m) ** 2 for v in _d) / (len(_d) - 1)) ** .5; _b = np.polyfit((_x + _y) / 2, _y - _x, 1)[0]
eng += [dict(check='BA bias', a=_q['bias'], b=_m), dict(check='BA LoA lower', a=_q['loa_lo'], b=_m - Z * _s),
        dict(check='BA LoA upper', a=_q['loa_hi'], b=_m + Z * _s), dict(check='BA proportional slope', a=_q['prop_slope'], b=_b)]
E = pd.DataFrame(eng); E['absdiff'] = (E.a - E.b).abs(); E.to_csv(os.path.join(OUT, 'engine_check.csv'), index=False)
assert (E.absdiff < 1e-10).all(), E

P1S = T[ok & (T.main_evaluable == True)].sort_values(['subj', 'age', 'k']).drop_duplicates('subj')
assert len(P1S) == 510

# ── A1 연속 ICC · BA · SEM · MDC ──
ICC, BA = [], []
for nm, lab in [('main', '120 s, 10 s bins (primary)'), ('b30', '120 s, 30 s bins (SE1)'), ('w60', '60 s window (SE2)'), ('w180', '180 s window (SE3)')]:
    a, b = pairs(f'{nm}_evaluable'); x, y = a[f'{nm}_slope'].values, b[f'{nm}_slope'].values
    q = icc21(x, y); f1 = T[ok & (T[f'{nm}_evaluable'] == True)].sort_values(['subj', 'age', 'k']).drop_duplicates('subj')[f'{nm}_slope']
    ICC.append(dict(window=nm, label=lab, n_pairs=len(x), **{k: q[k] for k in ['icc', 'lo', 'hi', 'sem', 'mdc95']}, koo_li=koo(q['lo'], q['hi']),
                    first_test_n=len(f1), first_test_sd=f1.std(ddof=1), first_test_median=f1.median(),
                    mdc95_lt_abs_median=q['mdc95'] < abs(f1.median())))
    BA.append(dict(window=nm, label=lab, **ba(x, y)))
pd.DataFrame(ICC).to_csv(os.path.join(OUT, 'ph1_icc.csv'), index=False); pd.DataFrame(BA).to_csv(os.path.join(OUT, 'ph1_ba.csv'), index=False)

# ── A2 · A3 세 범주 · Dci ──
def cat3(D):
    lo = D.main_slope - (D.main_slope_hi - D.main_slope)
    return np.where(D.main_slope_hi < 0, 0, np.where(lo > 0, 2, 1))   # 0 감소 · 1 고원 · 2 상승
c1, c2 = cat3(A), cat3(B)
d1, d2 = (c1 == 0), (c2 == 0)
CAT = []
for nm, fn, arrs in [('weighted kappa (linear)', lambda a, b: wkappa(a, b), (c1, c2)), ('weighted kappa (quadratic)', lambda a, b: wkappa(a, b, w='q'), (c1, c2)),
                     ('Gwet AC1 (3 categories)', ac1, (c1, c2)), ('Dci kappa (decline vs not)', kappa, (d1, d2))]:
    q = boot(fn, *arrs); CAT.append(dict(statistic=nm, n_pairs=len(c1), estimate=q['est'], lo=q['lo'], hi=q['hi'], boot_undefined=q['boot_undefined'], decision=p2_dec(q['lo'], q['hi'])))
names = ['decline', 'plateau', 'rise']
for i in range(3):
    for j in range(3): CAT.append(dict(statistic=f'crosstab test1={names[i]} test2={names[j]}', n_pairs=len(c1), estimate=int(((c1 == i) & (c2 == j)).sum())))
for i in range(3):
    CAT.append(dict(statistic=f'first-test prevalence {names[i]} (n=510)', n_pairs=np.nan, estimate=float((cat3(P1S) == i).mean()),
                    lo=wilson(int((cat3(P1S) == i).sum()), 510)[0], hi=wilson(int((cat3(P1S) == i).sum()), 510)[1]))
pd.DataFrame(CAT).to_csv(os.path.join(OUT, 'ph1_cat3.csv'), index=False)

# ── A4 최고 RER · 간격 ──
dR = B.rer_peak.values - A.rer_peak.values; disc = A.main_F.astype(bool).values != B.main_F.astype(bool).values; ad = np.abs(dR)
def q3(v): return dict(median=np.nanmedian(v), q1=np.nanpercentile(v, 25), q3=np.nanpercentile(v, 75))
RER = [dict(item='rer_peak test1', n=int(np.isfinite(A.rer_peak).sum()), mean=A.rer_peak.mean(), sd=A.rer_peak.std(), min=A.rer_peak.min(), max=A.rer_peak.max()),
       dict(item='rer_peak test2', n=int(np.isfinite(B.rer_peak).sum()), mean=B.rer_peak.mean(), sd=B.rer_peak.std(), min=B.rer_peak.min(), max=B.rer_peak.max()),
       dict(item='delta RER (test2 - test1)', n=int(np.isfinite(dR).sum()), mean=np.nanmean(dR), sd=np.nanstd(dR, ddof=1), min=np.nanmin(dR), max=np.nanmax(dR)),
       dict(item='|delta RER| all pairs', n=int(np.isfinite(ad).sum()), **q3(ad)),
       dict(item='|delta RER| class changed', n=int(disc.sum()), **q3(ad[disc])), dict(item='|delta RER| class kept', n=int((~disc).sum()), **q3(ad[~disc]))]
r = np.random.default_rng(SEED); bs = []
for _ in range(NB):
    x_ = r.choice(ad[disc], disc.sum()); y_ = r.choice(ad[~disc], (~disc).sum()); bs.append(np.nanmedian(x_) - np.nanmedian(y_))
RER.append(dict(item='median |dRER| changed - kept (bootstrap CI)', n=len(ad), estimate=np.nanmedian(ad[disc]) - np.nanmedian(ad[~disc]), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
RER.append(dict(item='pairs |dRER| > 0.10', n=int((ad > .10).sum())))
pd.DataFrame(RER).to_csv(os.path.join(OUT, 'ph1_rer.csv'), index=False)
keep = np.isfinite(ad) & (ad <= .10)
kq = boot(kappa, A.main_F.astype(bool).values[keep], B.main_F.astype(bool).values[keep]); iq = icc21(A.main_slope.values[keep], B.main_slope.values[keep])
pd.DataFrame([dict(analysis='P2 kappa, |dRER|<=0.10', n_pairs=int(keep.sum()), estimate=kq['est'], lo=kq['lo'], hi=kq['hi'], decision=p2_dec(kq['lo'], kq['hi'])),
              dict(analysis='ICC(2,1) main_slope, |dRER|<=0.10', n_pairs=int(keep.sum()), estimate=iq['icc'], lo=iq['lo'], hi=iq['hi'], decision=koo(iq['lo'], iq['hi']))]
             ).to_csv(os.path.join(OUT, 'ph1_rer_excl.csv'), index=False)
iv = B.age.values - A.age.values
pd.DataFrame([dict(item='interval years (age difference, 0.1 y resolution)', n=len(iv), **q3(iv), min=iv.min(), max=iv.max(), mean=iv.mean())]).to_csv(os.path.join(OUT, 'ph1_interval.csv'), index=False)

# ── A5 VO2 상승 하위군 ──
fv = lambda D: ((D.main_slope <= 0) & (D.main_vo2_slope > 0)).values
f1 = fv(P1S); fF = P1S.main_F.astype(bool).values
kv = boot(kappa, fv(A), fv(B))
pd.DataFrame([dict(item='F_vo2up / all first tests', k=int(f1.sum()), n=len(f1), p=f1.mean(), lo=wilson(f1.sum(), len(f1))[0], hi=wilson(f1.sum(), len(f1))[1]),
              dict(item='F_vo2up / flattening first tests', k=int(f1[fF].sum()), n=int(fF.sum()), p=f1[fF].mean(), lo=wilson(f1[fF].sum(), fF.sum())[0], hi=wilson(f1[fF].sum(), fF.sum())[1]),
              dict(item='F_vo2up retest kappa (59 pairs)', k=np.nan, n=len(A), p=kv['est'], lo=kv['lo'], hi=kv['hi'])]).to_csv(os.path.join(OUT, 'ph1_vo2up.csv'), index=False)

# ── 그림 F1 ──
x, y = A.main_slope.values, B.main_slope.values; q = BA[0]; ic = ICC[0]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.3))
ax = axs[0]; lim = [min(x.min(), y.min()) - .2, max(x.max(), y.max()) + .2]
ax.scatter(x, y, s=14, c=np.where(disc, '#eb6834', '#2a78d6')); ax.plot(lim, lim, color='#8a8a8a', lw=.8); ax.axhline(0, color='k', lw=.5, ls='--'); ax.axvline(0, color='k', lw=.5, ls='--')
ax.set_xlabel('Test 1 O$_2$ pulse slope (mL/beat per min)'); ax.set_ylabel('Test 2 O$_2$ pulse slope (mL/beat per min)')
ax.set_title(f'a  n = {len(x)} pairs; ICC(2,1) {ic["icc"]:.2f} [{ic["lo"]:.2f}, {ic["hi"]:.2f}]\norange = class changed (n = {int(disc.sum())}); blue = kept (n = {int((~disc).sum())})', loc='left', fontsize=9)
ax = axs[1]; m, d = (x + y) / 2, y - x; ax.scatter(m, d, s=14, c=np.where(disc, '#eb6834', '#2a78d6'))
for v, l_, h_ in [(q['bias'], q['bias_lo'], q['bias_hi']), (q['loa_lo'], q['loa_lo_lo'], q['loa_lo_hi']), (q['loa_hi'], q['loa_hi_lo'], q['loa_hi_hi'])]:
    ax.axhline(v, color='k', lw=.8); ax.axhspan(l_, h_, color='#dddddd', alpha=.6, lw=0, zorder=0)
ax.set_xlabel('Mean of tests (mL/beat per min)'); ax.set_ylabel('Test 2 − Test 1')
ax.set_title(f'b  bias {q["bias"]:.2f}; 95% LoA {q["loa_lo"]:.2f} to {q["loa_hi"]:.2f}\nshaded = 95% CI; MDC95 {ic["mdc95"]:.2f}', loc='left', fontsize=9)
for a_ in axs: a_.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'figures/F1_ba.png'), dpi=200); plt.close(fig)
pd.DataFrame(dict(subj=A.index, slope1=x, slope2=y, class_changed=disc)).to_csv(os.path.join(OUT, 'figures/F1_data.csv'), index=False)   # 로컬 전용

finish(OUT, 'ph1b', seed=SEED, inputs=[os.path.join(V3, 'per_test.csv'), os.path.join(V3, 'P2_kappa.csv')],
       packages=['numpy', 'pandas', 'scipy', 'statsmodels', 'scikit-learn', 'matplotlib'], n_boot=NB, plan='analysis_plan.md ph1b', marker='post hoc (after peer review)')
print('ph1b done')
