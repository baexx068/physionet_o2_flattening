# -*- coding: utf-8 -*-
"""Main-text Figures 1-4 of the current manuscript.

Usage: python make_figures_rev1.py <results_o2p_v3> <ph1b output folder> <results_ph2b> <out_dir>

Figures 1-3 reuse the drawing code of make_figures.py (its Figures 1, 2 and 4) with updated labels and, in
Figure 2c-d, the post hoc rows; Figure 4 (test-retest scatter and Bland-Altman plot) is drawn here.
Participant-level inputs are not part of this repository: figures/G3a_data.csv, G3b_data.csv and G8_data.csv are
written by o2p_flattening.ipynb, and figures/F1_data.csv is written by ph1b.py.
Only the input paths and the source of Figure 3 differ from the author's script.
"""
import os, sys
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) != 5: sys.exit(__doc__)
V3, PH1, PH2, OUT = sys.argv[1:5]
sys.argv = ['x', V3, '', OUT, '']   # make_figures.py uses the 2nd and 4th arguments only for its Figure 5
src = open(os.path.join(H, 'make_figures.py'), encoding='utf-8').read()
i3, i4, i5 = (src.index(f'# ---------- Figure {k}') for k in (3, 4, 5))
fig3 = src[i4:i5]; assert fig3.count("save(fig, 'Figure4')") == 1
src = src[:i3]
def sub(a, b):
    global src
    assert a in src, a; src = src.replace(a, b)
sub("'Liberation Sans'", "'Arial', 'Liberation Sans'")
sub('(Fig. 5)', '(Fig. S8)')
sub('linespacing=1.35', 'linespacing=1.12'); sub('columnspacing=1.0', 'columnspacing=0.7')
sub('(Figs. 2–4)', '(Figs. 2, 3)')
sub('Fig. 2b)', 'Figs. 2b, 4)')
sub("'SE8': 'Standard ramp only'", "'SE8': 'Speed rise 0.98–1.02 km·h⁻¹·min⁻¹', 'RAMP': 'Ramp tests only', 'E10': 'Final 10 s removed', 'E20': 'Final 20 s removed', 'RER10': 'Pairs with RER difference ≤ 0.10'")
sub("'SE8', 'PH1', 'PH2']\n", "'SE8', 'RAMP', 'E10', 'E20', 'RER10', 'PH1', 'PH2']\n")
sub("D = pd.concat([S, PH[['id', 'label', 'analysis', 'est', 'lo', 'hi', 'n']]])", "D = pd.concat([S, PH[['id', 'label', 'analysis', 'est', 'lo', 'hi', 'n']], NEW])")
sub("if k == 'SE8' else", "if k in ('SE8', 'RAMP') else")
sub('figsize=(174 * MM, 150 * MM)', 'figsize=(173 * MM, 172 * MM)')
sub('top=0.97, bottom=0.66', 'top=0.97, bottom=0.70')
sub('[0.31, 0.12, 0.14, 0.41]', '[0.31, 0.105, 0.14, 0.485]'); sub('[0.665, 0.12, 0.14, 0.41]', '[0.665, 0.105, 0.14, 0.485]')
E = pd.read_csv(os.path.join(PH2, 'ph2_end_sens.csv')).set_index('end')
X = pd.read_csv(os.path.join(PH1, 'ph1_rer_excl.csv')).iloc[0]; assert X.analysis.startswith('P2 kappa')
rows = []
for i, e in (('RAMP', 'dec_ramp'), ('E10', 'dec10'), ('E20', 'dec20')):
    q = E.loc[e]; rows += [dict(id=i, analysis='P1', est=q.P1, lo=q.P1_lo, hi=q.P1_hi, n=q.P1_n), dict(id=i, analysis='P2', est=q.P2_kappa, lo=q.P2_lo, hi=q.P2_hi, n=q.P2_n_pairs)]
rows.append(dict(id='RER10', analysis='P2', est=X.estimate, lo=X.lo, hi=X.hi, n=X.n_pairs))
g = {'NEW': pd.DataFrame(rows), '__name__': 'fig'}
exec(compile(src, 'make_figures.py', 'exec'), g)   # Figures 1 and 2

# ---------- Figure 3 (Figure 4 of make_figures.py) ----------
plt = g['plt']
with plt.rc_context({'font.family': ['Liberation Sans', 'Arial', 'DejaVu Sans']}):
    exec(compile(fig3.replace("save(fig, 'Figure4')", "save(fig, 'Figure3')"), 'make_figures.py', 'exec'), g)

# ---------- Figure 4 ----------
MM, Line2D, VERM, BLUE, BLACK, GREY = (g[k] for k in ('MM', 'Line2D', 'VERM', 'BLUE', 'BLACK', 'GREY'))
D = pd.read_csv(os.path.join(PH1, 'figures', 'F1_data.csv')); B = pd.read_csv(os.path.join(PH1, 'ph1_ba.csv')).iloc[0]; I = pd.read_csv(os.path.join(PH1, 'ph1_icc.csv')).iloc[0]
assert B.window == I.window == 'main' and len(D) == 59
ch = D.class_changed.astype(bool); assert ch.sum() == 26
diff, mean = D.slope2 - D.slope1, (D.slope1 + D.slope2) / 2
assert abs(diff.mean() - B.bias) < 1e-9
mn = lambda v: f'{v:.2f}'.replace('-', '−')
fig, (a, b) = plt.subplots(1, 2, figsize=(174 * MM, 84 * MM), gridspec_kw=dict(wspace=0.3))
def pts(ax, x, y):
    ax.scatter(x[~ch], y[~ch], s=14, marker='o', facecolor='none', edgecolor=BLUE, linewidth=0.8, zorder=3)
    ax.scatter(x[ch], y[ch], s=16, marker='^', color=VERM, linewidth=0, zorder=3)
L = 4.8
pts(a, D.slope1, D.slope2); a.plot([-L, L], [-L, L], color=GREY, lw=0.8)
a.axhline(0, color=BLACK, lw=0.6, ls=':'); a.axvline(0, color=BLACK, lw=0.6, ls=':')
a.set_xlim(-L, L); a.set_ylim(-L, L); a.set_aspect('equal'); a.set_xticks([-4, -2, 0, 2, 4]); a.set_yticks([-4, -2, 0, 2, 4])
a.set_xlabel('Slope, test 1 (mL·beat⁻¹·min⁻¹)'); a.set_ylabel('Slope, test 2 (mL·beat⁻¹·min⁻¹)')
a.text(0.5, 1.02, f'ICC(2,1) {mn(I.icc)} (95% CI {mn(I.lo)} to {mn(I.hi)})', transform=a.transAxes, ha='center', va='bottom', fontsize=8)
for y, lo, hi, ls in ((B.bias, B.bias_lo, B.bias_hi, '-'), (B.loa_lo, B.loa_lo_lo, B.loa_lo_hi, '--'), (B.loa_hi, B.loa_hi_lo, B.loa_hi_hi, '--')):
    b.axhspan(lo, hi, color='#ececec', zorder=0); b.axhline(y, color=BLACK, lw=0.8, ls=ls, zorder=1)
    b.text(1.02, y, mn(y), transform=b.get_yaxis_transform(), fontsize=8, va='center')
pts(b, mean, diff); b.set_ylim(-5, 5); b.set_xlim(-2.4, 2.4); b.set_box_aspect(1)
b.set_xlabel('Mean of the two tests (mL·beat⁻¹·min⁻¹)'); b.set_ylabel('Difference, test 2 − test 1 (mL·beat⁻¹·min⁻¹)')
b.text(0.5, 1.02, f'Bias {mn(B.bias)}; 95% LoA {mn(B.loa_lo)} to {mn(B.loa_hi)}; MDC95 {mn(I.mdc95)}', transform=b.transAxes, ha='center', va='bottom', fontsize=8)
for ax, s in ((a, 'a'), (b, 'b')): ax.text(-0.17, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')
fig.legend(handles=[Line2D([], [], marker='^', ls='', color=VERM, ms=4.5, label=f'Classification changed ({ch.sum()})'),
                    Line2D([], [], marker='o', ls='', mfc='none', mec=BLUE, ms=4.5, label=f'Classification unchanged ({(~ch).sum()})')],
           loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.1))
g['save'](fig, 'Figure4'); assert not g['SIZE_FAIL']
print('Figures 1–4 written to', OUT)
