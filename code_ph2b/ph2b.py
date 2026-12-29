"""ph2 — 심사 뒤 추가한 사후 분석(OQ-23 · 24): 운동 끝 재정의 · 프로토콜 분류. 사전지정: ../analysis_plan.md 'ph2 사전지정'.
검사별 지표 함수는 code_o2p_v3/o2p_flattening.ipynb(셀 2–6)에서 그대로 옮겼다. 사용: python ph2b.py <결과 폴더>"""
import sys, os, json, hashlib, platform, datetime, math
from importlib import metadata
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get('O2P_RAW') or os.path.join(HERE, '..', 'raw')
V3 = os.environ.get('O2P_V3') or os.path.join(HERE, '..', 'results_o2p_v3')   # per_test.csv · P2_kappa.csv
SCREEN_IDS = os.environ.get('O2P_SCREEN_IDS')   # 저자 실행의 선별 ID 목록(공개하지 않음) — 없으면 seed로만 재현
sys.path.insert(0, os.path.join(HERE, '..', 'checks'))
from runinfo import start, finish
OUT = sys.argv[1]
SEED, NB, Z = 20261021, 2000, stats.norm.ppf(.975)
SHA = {'subject-info.csv': 'e9ca5ba20eb1272df56c11d3e584ec3997d5484454812bd94966e58082415f16',
       'test_measure.csv': '3b5ed5586dc7412ccdfb26f804e29c06482a2a1df2060399c2731ebc68d4613d'}
EXCLUDE_USER = {'741_1', '539_1'}
ENDS = {'v3': 'v3 end (peak − 2 km/h)', 'dec': 'Deceleration onset (peak − 0.2 km/h)', 'dec10': 'Deceleration onset − 10 s', 'dec20': 'Deceleration onset − 20 s'}
EXPECTED = ['run_info.json', 'engine_check.csv', 'ph2_reproduce.csv', 'ph2_end_sens.csv', 'ph2_decel.csv', 'ph2_protocol.csv',
            'ph2_protocol_steps.csv', 'ph2_loadinc.csv', 'ph2_vs_v3_class.csv', 'per_test_ph2.csv',
            'figures/F2_end_sens.png', 'figures/F2_data.csv', 'figures/F3_decel_protocol.png', 'figures/F3_data.csv']
start(OUT, EXPECTED)

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def wilson(k, n): return proportion_confint(k, n, method='wilson') if n else (np.nan, np.nan)
def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); po = np.mean(a == b); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return np.nan if pe >= 1 else (po - pe) / (1 - pe)
def kboot(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); n = len(a); r = np.random.default_rng(SEED)
    bs = np.array([kappa(a[i], b[i]) for i in (r.integers(0, n, n) for _ in range(NB))]); ok = ~np.isnan(bs)
    return kappa(a, b), np.percentile(bs[ok], 2.5), np.percentile(bs[ok], 97.5)
def icc21(x, y):   # ph1과 같은 식(ph1 엔진 검증: Shrout & Fleiss 1979)
    Y = np.column_stack([x, y]).astype(float); n, k = Y.shape; gm = Y.mean()
    ssr = k * ((Y.mean(1) - gm) ** 2).sum(); ssc = n * ((Y.mean(0) - gm) ** 2).sum(); sse = ((Y - gm) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    icc = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    a = k * icc / (n * (1 - icc)); b = 1 + k * icc * (n - 1) / (n * (1 - icc))
    v = (a * msc + b * mse) ** 2 / ((a * msc) ** 2 / (k - 1) + (b * mse) ** 2 / ((n - 1) * (k - 1)))
    Fl, Fu = stats.f.ppf(.975, n - 1, v), stats.f.ppf(.975, v, n - 1)
    lo = n * (msr - Fl * mse) / (Fl * (k * msc + (k * n - k - n) * mse) + n * msr)
    hi = n * (Fu * msr - mse) / (k * msc + (k * n - k - n) * mse + n * Fu * msr)
    return icc, lo, hi, np.sqrt(mse) * Z * np.sqrt(2)
def koo(lo, hi):
    lab = lambda v: 'poor' if v < .5 else 'moderate' if v < .75 else 'good' if v < .9 else 'excellent'
    return lab(lo) if lab(lo) == lab(hi) else f'{lab(lo)}–{lab(hi)}'
def p2_dec(lo, hi): return '개인 고유 특성으로 볼 수 없다(상한 < 0.40)' if hi < .40 else '재현된다(하한 ≥ 0.40)' if lo >= .40 else '판정 불가'

# ── v3 함수(그대로) ──
def window(t, v, h, te, win=120, bw=10):
    k = (t >= te - win) & (t < te)
    d = pd.DataFrame(dict(b=np.floor((t[k] - (te - win)) / bw).astype(int), v=v[k], h=h[k], t=t[k])).groupby('b').mean()
    d = d[d.v.notna() & d.h.notna() & (d.h > 0)]
    nb = int(round(win / bw)); need = max(3, math.ceil(2 * nb / 3))
    r = dict(nbins=len(d), evaluable=len(d) >= need)
    if len(d) >= 3:
        x = d.t.to_numpy() / 60; o2p = (d.v / d.h).to_numpy(); lr = stats.linregress(x, o2p)
        r.update(slope=lr.slope, slope_hi=lr.slope + stats.t.ppf(.975, len(d) - 2) * lr.stderr, vo2_slope=np.polyfit(x, d.v.to_numpy(), 1)[0])
    return r
def rate120(t, sp, te):
    kr = (t >= te - 120) & (t < te)
    dr = pd.DataFrame(dict(b=np.floor((t[kr] - (te - 120)) / 10).astype(int), s=sp[kr], t=t[kr])).groupby('b').mean()
    return np.polyfit(dr.t / 60, dr.s, 1)[0] if len(dr) >= 3 else np.nan
def protocol(t, sp, ip):
    """증가 구간(처음 속도가 오른 시점 ~ ip)의 증분 · 일정 구간 길이. 단계식 · 램프 · 기타 · 분류 불가(사전지정 ph2 §5)."""
    s0 = sp[0]; up = np.where(sp[:ip + 1] > s0)[0]
    if len(up) == 0: return dict(proto='unclassifiable', n_changes=0)
    seg_t, seg_s = t[up[0] - 1:ip + 1] if up[0] > 0 else t[:ip + 1], sp[up[0] - 1:ip + 1] if up[0] > 0 else sp[:ip + 1]
    ch = np.where(np.diff(seg_s) != 0)[0] + 1; inc = seg_s[ch] - seg_s[ch - 1]; tc = seg_t[ch]; dwell = np.diff(tc)
    if len(inc) < 3: return dict(proto='unclassifiable', n_changes=len(inc))
    mi, md = float(np.median(inc)), float(np.median(dwell))
    p = 'step' if (mi >= .5 and md >= 30) else 'ramp' if (mi <= .2 and md < 20) else 'other'
    return dict(proto=p, n_changes=len(inc), inc_median=mi, dwell_median=md, inc_max=float(inc.max()), dwell_max=float(dwell.max()))

# ── 원자료 · 봉인 분할 ──
for fn, ex in SHA.items(): assert sha(os.path.join(RAW, fn)) == ex, f'SHA-256 불일치 {fn}'
s = pd.read_csv(os.path.join(RAW, 'subject-info.csv'))
m = pd.read_csv(os.path.join(RAW, 'test_measure.csv')).sort_values(['ID_test', 'time'], kind='stable')
ids = np.sort(s.ID.unique()); S_IDS = set(np.random.default_rng(SEED).choice(ids, size=int(round(.3 * len(ids))), replace=False).tolist())
assert not SCREEN_IDS or S_IDS == set(pd.read_csv(SCREEN_IDS).screen_ID), '봉인 분할 재현 실패'
s['sealed'] = ~s.ID.isin(S_IDS); info = s.set_index('ID_test')

rows = []
for tid, g in m.groupby('ID_test'):
    g = g[g.HR.between(30, 230) | g.HR.isna()]
    t = (g.time - g.time.min()).to_numpy(float); hr = g.HR.to_numpy(float); sp = g.Speed.to_numpy(float); vo2 = g.VO2.to_numpy(float)
    r = dict(id_test=tid, subj=int(info.at[tid, 'ID']), k=int(str(tid).split('_')[1]), age=float(info.at[tid, 'Age']), sealed=bool(info.at[tid, 'sealed']), fail='')
    ip = int(np.nanargmax(sp)); smax = np.nanmax(sp)
    aft = np.where((t > t[ip]) & (sp < smax - 2.0))[0]; dec = np.where((t > t[ip]) & (sp <= smax - .2 + 1e-9))[0]
    if tid == '218_1': r['fail'] = 'speed_channel_anomaly'
    elif tid in EXCLUDE_USER: r['fail'] = 'user_excluded_signal'
    elif len(aft) == 0: r['fail'] = 'no_exercise_end'
    if r['fail']: rows.append(r); continue
    te = {'v3': t[aft[0]]}
    if len(dec): te.update(dec=t[dec[0]], dec10=t[dec[0]] - 10, dec20=t[dec[0]] - 20)
    else: r['fail_dec'] = 'no_decel_end'
    r.update(t_end_v3=te['v3'], t_dec=te.get('dec', np.nan), t_peak=t[ip], speed_max=smax)
    for nm, e in te.items():
        for kk, vv in window(t, vo2, hr, e).items(): r[f'{nm}_{kk}'] = vv
    r['rate_dec120'] = rate120(t, sp, te['dec']) if 'dec' in te else np.nan
    r.update(protocol(t, sp, ip)); rows.append(r)
T = pd.DataFrame(rows); T['fail_dec'] = T.get('fail_dec', pd.Series('', index=T.index, dtype=object)).astype(object).fillna('')
T['adult'] = T.age >= 18
for nm in ENDS: T[f'{nm}_F'] = np.where(T[f'{nm}_evaluable'] == True, T[f'{nm}_slope'] <= 0, np.nan)
T['decel_len'] = T.t_end_v3 - T.t_dec
T.to_csv(os.path.join(OUT, 'per_test_ph2.csv'), index=False)   # 검사별 파생자료 — 로컬 전용(DUA), 공개 금지
ok = (T.fail == '') & T.adult & T.sealed

def first(D): return D.sort_values(['subj', 'age', 'k']).drop_duplicates('subj')
def pairs(D):
    D = D.sort_values(['subj', 'age', 'k']); g = D.groupby('subj'); a = g.nth(0).set_index('subj'); b = g.nth(1).set_index('subj')
    return a.loc[b.index], b

# ── 재현 점검(v3) ──
v3 = pd.read_csv(V3 + '/per_test.csv'); mm = T.merge(v3[['id_test', 'main_slope', 'main_evaluable']], on='id_test', how='inner')
mm = mm[mm.main_evaluable == True]
Dv = T[ok & (T.v3_evaluable == True)]; F1v = first(Dv); Av, Bv = pairs(Dv)
RP = pd.DataFrame([dict(check='main_slope max |diff| vs v3 per_test', a=float((mm.v3_slope - mm.main_slope).abs().max()), b=0.0),
                   dict(check='P1 k (v3 = 217)', a=int(F1v.v3_F.sum()), b=217), dict(check='P1 n (v3 = 510)', a=len(F1v), b=510),
                   dict(check='P2 kappa (v3 = 0.036432)', a=kappa(Av.v3_F.astype(bool), Bv.v3_F.astype(bool)), b=pd.read_csv(V3 + '/P2_kappa.csv').kappa[0]),
                   dict(check='P2 n_pairs (v3 = 59)', a=len(Av), b=59)])
RP['absdiff'] = (RP.a - RP.b).abs(); RP.to_csv(os.path.join(OUT, 'ph2_reproduce.csv'), index=False); RP.to_csv(os.path.join(OUT, 'engine_check.csv'), index=False)
assert (RP.absdiff < 1e-9).all(), RP

# ── B1 · B2 끝 정의별 P1 · P2 · ICC ──
def summarize(nm, D, label, sub=None):
    F1 = first(D); A, B = pairs(D)
    if sub is not None: F1 = F1[sub(F1)]; keep = sub(A).values & sub(B).values; A, B = A[keep], B[keep]
    f = F1[f'{nm}_F'].astype(bool); lo, hi = wilson(int(f.sum()), len(f)); kp, klo, khi = kboot(A[f'{nm}_F'], B[f'{nm}_F'])
    ic, ilo, ihi, mdc = icc21(A[f'{nm}_slope'].values, B[f'{nm}_slope'].values)
    return dict(end=nm, label=label, n_tests=len(D) if sub is None else int(sub(D).sum()), P1_k=int(f.sum()), P1_n=len(f), P1=f.mean(), P1_lo=lo, P1_hi=hi,
                P1_decision='흔하다(하한 ≥ 10%)' if lo >= .10 else '흔하다고 말할 수 없음', P2_n_pairs=len(A), P2_kappa=kp, P2_lo=klo, P2_hi=khi,
                P2_decision=p2_dec(klo, khi), ICC=ic, ICC_lo=ilo, ICC_hi=ihi, ICC_koo_li=koo(ilo, ihi), MDC95=mdc, marker='○ post hoc')
ES = [summarize(nm, T[ok & (T.fail_dec == '') & (T[f'{nm}_evaluable'] == True)] if nm != 'v3' else Dv, lab) for nm, lab in ENDS.items()]
ES.append(summarize('dec', T[ok & (T.fail_dec == '') & (T.dec_evaluable == True)], 'Deceleration onset, load still rising (last 120 s > 0.5 km/h/min)',
                    sub=lambda D: D.rate_dec120 > .5))
ES[-1]['end'] = 'dec_loadinc'
for nm, lab in ENDS.items():   # ph2b 추가: 램프 검사만
    ES.append(dict(summarize(nm, T[ok & (T.fail_dec == '') & (T[f'{nm}_evaluable'] == True)], 'Ramp only: ' + lab, sub=lambda D: D.proto == 'ramp'), end=nm + '_ramp'))
ESD = pd.DataFrame(ES); ESD.to_csv(os.path.join(OUT, 'ph2_end_sens.csv'), index=False)
ESD[ESD.end == 'dec_loadinc'].to_csv(os.path.join(OUT, 'ph2_loadinc.csv'), index=False)

# 검사별 v3 대 감속 시작 분류 일치
both = T[ok & (T.fail_dec == '') & (T.v3_evaluable == True) & (T.dec_evaluable == True)]
a_, b_ = both.v3_F.astype(bool).values, both.dec_F.astype(bool).values; kk = kboot(a_, b_)
pd.DataFrame([dict(n=len(both), both_F=int((a_ & b_).sum()), v3_only=int((a_ & ~b_).sum()), dec_only=int((~a_ & b_).sum()), neither=int((~a_ & ~b_).sum()),
                   kappa=kk[0], lo=kk[1], hi=kk[2])]).to_csv(os.path.join(OUT, 'ph2_vs_v3_class.csv'), index=False)

# ── B3 감속 길이 ──
DL = T[(T.fail == '') & T.decel_len.notna()]
def q(v): return dict(n=len(v), median=np.median(v), q1=np.percentile(v, 25), q3=np.percentile(v, 75), min=v.min(), max=v.max())
pd.DataFrame([dict(item='decel length v3 end − decel onset (s), all valid tests', **q(DL.decel_len.values), share_gt0=(DL.decel_len > 0).mean()),
              dict(item='decel share of v3 120 s window, all valid tests', **q(np.clip(DL.decel_len.values, 0, 120) / 120)),
              dict(item='decel length (s), sealed adult first tests', **q(first(DL[DL.adult & DL.sealed]).decel_len.values)),
              dict(item='no_decel_end (excluded from new-end analyses)', n=int((T.fail_dec != '').sum()))]).to_csv(os.path.join(OUT, 'ph2_decel.csv'), index=False)

# ── B4 프로토콜 ──
V_ = T[T.fail == '']; F1d = first(T[ok & (T.fail_dec == '') & (T.dec_evaluable == True)])
PR = []
for scope, D in [('all valid tests', V_), ('sealed adult first tests (dec end)', F1d)]:
    for p, d in D.groupby('proto'):
        r = dict(scope=scope, protocol=p, n=len(d), pct=len(d) / len(D), inc_median=d.inc_median.median(), inc_q1=d.inc_median.quantile(.25), inc_q3=d.inc_median.quantile(.75), dwell_median=d.dwell_median.median(),
                 dwell_q1=d.dwell_median.quantile(.25), dwell_q3=d.dwell_median.quantile(.75), rate_dec120_median=d.rate_dec120.median())
        if scope.startswith('sealed'):
            f = d.dec_F.astype(bool); lo, hi = wilson(int(f.sum()), len(f)); r.update(P1_k=int(f.sum()), P1=f.mean(), P1_lo=lo, P1_hi=hi)
        PR.append(r)
pd.DataFrame(PR).to_csv(os.path.join(OUT, 'ph2_protocol.csv'), index=False)
pd.concat({sc: D.groupby('proto')[['n_changes', 'inc_median', 'dwell_median', 'inc_max', 'dwell_max', 'rate_dec120']].describe().stack(0, future_stack=True)
           for sc, D in [('all valid tests', V_), ('sealed adult first tests (dec end)', F1d)]}, names=['scope', 'proto', 'variable']).to_csv(os.path.join(OUT, 'ph2_protocol_steps.csv'))

# ── 그림 ──
fig, axs = plt.subplots(1, 3, figsize=(14, 5.6), sharey=True)
for ax, (c, lo, hi, xl, ref) in zip(axs, [('P1', 'P1_lo', 'P1_hi', 'P1 prevalence', .10), ('P2_kappa', 'P2_lo', 'P2_hi', 'P2 Cohen κ', .40), ('ICC', 'ICC_lo', 'ICC_hi', 'ICC(2,1) continuous slope', .5)]):
    for i, r in ESD.iterrows():
        ax.errorbar([r[c]], [-i], xerr=[[r[c] - r[lo]], [r[hi] - r[c]]], fmt='o', color='k', ms=4, capsize=2)
        ax.text(r[hi], -i + .2, f" n={r.P1_n if c == 'P1' else r.P2_n_pairs}", fontsize=7, color='#666666')
    ax.axvline(ref, color='#eb6834', lw=.7, ls='--'); ax.set_xlabel(xl); ax.spines[['top', 'right']].set_visible(False)
axs[0].set_yticks(-np.arange(len(ESD)), ESD.label, fontsize=7.5)
fig.suptitle('Post hoc: exercise-end definition (○ post hoc, after peer review)', x=.01, ha='left', fontsize=9, fontweight='bold'); fig.tight_layout()
fig.savefig(os.path.join(OUT, 'figures/F2_end_sens.png'), dpi=200, bbox_inches='tight'); plt.close(fig); ESD.to_csv(os.path.join(OUT, 'figures/F2_data.csv'), index=False)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
axs[0].hist(DL.decel_len, bins=np.arange(-.5, DL.decel_len.max() + 1.5), color='#2a78d6'); axs[0].set_yscale('log'); axs[0].set_xlabel('v3 end − deceleration onset (s)'); axs[0].set_ylabel('Tests'); axs[0].set_title(f'a  n = {len(DL)} tests; {int((DL.decel_len == 0).sum())} at 0 s (log scale)', loc='left', fontsize=9)
P = pd.DataFrame(PR); P = P[P.scope.str.startswith('sealed')].reset_index(drop=True)
axs[1].errorbar(range(len(P)), P.P1, yerr=[P.P1 - P.P1_lo, P.P1_hi - P.P1], fmt='o', color='k', capsize=3)
axs[1].set_xticks(range(len(P)), [f'{p}\nn={n}' for p, n in zip(P.protocol, P.n)]); axs[1].set_ylabel('Flattening prevalence'); axs[1].set_title('b  by protocol (deceleration-onset end)', loc='left', fontsize=9)
for a in axs: a.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'figures/F3_decel_protocol.png'), dpi=200); plt.close(fig)
pd.DataFrame(dict(decel_len=DL.decel_len.values, proto=DL.proto.values)).to_csv(os.path.join(OUT, 'figures/F3_data.csv'), index=False)

finish(OUT, 'ph2b', seed=SEED, inputs=[os.path.join(RAW, f) for f in SHA] + [V3 + '/per_test.csv', V3 + '/P2_kappa.csv'],
       packages=['numpy', 'pandas', 'scipy', 'statsmodels', 'matplotlib'], n_boot=NB, plan='analysis_plan.md ph2b', marker='post hoc (after peer review)')
print('ph2b done')
