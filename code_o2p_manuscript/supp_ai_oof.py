# -*- coding: utf-8 -*-
"""⑫ 보충 그림용: A1 · A3의 참가자별 바깥 fold 예측(OOF)과 fold별 선택 하이퍼파라미터를 다시 만든다.
o2p_ai.ipynb cell 6–8의 분할 · 모델 · 탐색 공간 · seed를 그대로 옮겼다(Python 3.12 · scikit-learn 1.9.0 · numpy 2.4.6 · scipy 1.18.0 · pandas 3.0.3 = PI 실행 버전).
PI 실행본(Windows)과의 일치를 모델별로 match_check.csv에 남긴다. 2026-10-22 첫 실행(Linux 컨테이너, 같은 라이브러리 버전): Linear는 1e-14로 같고
A1 HGB(fold AUC 최대 0.0046)와 A3 RF(fold MAE 최대 0.0054)만 다르고 나머지 모델은 PI와 같다(운영체제 부동소수 차이로 보임) → 그림의 요약 수치는 PI CSV에서만 읽고,
참가자별 예측값 그림은 '재실행 예측'으로 표시한다. 차이가 0.01(AUC) · 0.05(MAE)를 넘으면 멈춘다. 출력은 참가자 단위라 로컬 전용(PhysioNet DUA) — GitHub에 올리지 않는다.
실행: python supp_ai_oof.py <results_o2p_ai_v2_pi> <out_dir>
"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, mean_absolute_error, r2_score
from scipy.stats import loguniform
import warnings; warnings.filterwarnings('ignore')

RES, OUT = sys.argv[1:3]
assert not os.path.exists(OUT), f'출력 폴더가 이미 있다: {OUT}'; os.makedirs(OUT)
SEED, REPEATS, KOUT, KIN, NITER = 20261022, 5, 5, 3, 20
A = pd.read_csv(os.path.join(RES, 'features_A1_A3.csv'))
A1_X = ['age', 'sex', 'weight', 'height', 'hr_c', 'vo2_c', 'vco2_c', 've_c', 'rr_c', 'speed_c', 'o2p_c', 'rer_c', 'vevco2_c', 'vevo2_c',
        'hr_slope', 'vo2_slope', 've_slope', 'speed_slope', 'o2p_slope', 'elapsed_c', 'phr_c']
A3_X = ['age', 'sex', 'weight', 'height', 'hrmax', 'speed_max', 'test_min', 'hr_at10', 'hr_at12', 'hr_speed_slope', 'hr_warm']

def outer_splits(groups):
    ug = np.unique(groups); out = []
    for r in range(REPEATS):
        perm = np.random.default_rng(SEED + r).permutation(ug)
        for j, fold in enumerate(np.array_split(perm, KOUT)):
            te_ = np.isin(groups, fold); assert not set(groups[te_]) & set(groups[~te_])
            out.append((r, j, np.where(~te_)[0], np.where(te_)[0]))
    return out
def pre(scale=True): return [('imp', SimpleImputer(strategy='median'))] + ([('sc', StandardScaler())] if scale else [])
CLF = {'LR': (Pipeline(pre() + [('m', LogisticRegression(max_iter=5000))]), {'m__C': loguniform(1e-3, 1e2)}),
       'RF': (Pipeline(pre(False) + [('m', RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=2))]),
              {'m__max_depth': [None, 3, 5, 8], 'm__min_samples_leaf': [1, 5, 10, 20], 'm__max_features': ['sqrt', .5, 1.0]}),
       'HGB': (HistGradientBoostingClassifier(random_state=SEED),
               {'learning_rate': loguniform(.01, .3), 'max_depth': [None, 3, 5], 'max_leaf_nodes': [7, 15, 31], 'min_samples_leaf': [10, 20, 40], 'l2_regularization': [0, .1, 1]}),
       'MLP': (Pipeline(pre() + [('m', MLPClassifier(max_iter=2000, early_stopping=True, random_state=SEED))]),
               {'m__hidden_layer_sizes': [(16,), (32,), (32, 16), (64, 32)], 'm__alpha': loguniform(1e-4, 1), 'm__learning_rate_init': loguniform(1e-4, 1e-2)})}
REG = {'Linear': (Pipeline(pre() + [('m', LinearRegression())]), None),
       'Ridge': (Pipeline(pre() + [('m', Ridge())]), {'m__alpha': loguniform(1e-3, 1e3)}),
       'RF': (Pipeline(pre(False) + [('m', RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=2))]),
              {'m__max_depth': [None, 3, 5, 8], 'm__min_samples_leaf': [1, 5, 10, 20], 'm__max_features': ['sqrt', .5, 1.0]}),
       'HGB': (HistGradientBoostingRegressor(random_state=SEED),
               {'learning_rate': loguniform(.01, .3), 'max_depth': [None, 3, 5], 'max_leaf_nodes': [7, 15, 31], 'min_samples_leaf': [10, 20, 40], 'l2_regularization': [0, .1, 1]}),
       'MLP': (Pipeline(pre() + [('m', MLPRegressor(max_iter=3000, early_stopping=True, random_state=SEED))]),
               {'m__hidden_layer_sizes': [(16,), (32,), (32, 16), (64, 32)], 'm__alpha': loguniform(1e-4, 1), 'm__learning_rate_init': loguniform(1e-4, 1e-2)})}

def nested(task, X, y, G, models, scoring):
    rows, oof, params = [], [], []
    for (r, j, tr, te_) in outer_splits(G):
        for nm, (est, space) in models.items():
            if space is None: mdl = est.fit(X[tr], y[tr]); bp = {}
            else:
                rs = RandomizedSearchCV(est, space, n_iter=NITER, cv=GroupKFold(KIN), scoring=scoring, random_state=SEED + 100 * r + j, n_jobs=1)
                rs.fit(X[tr], y[tr], groups=G[tr]); mdl = rs.best_estimator_; bp = {k.replace('m__', ''): v for k, v in rs.best_params_.items()}
            if task == 'clf':
                p = mdl.predict_proba(X[te_])[:, 1]; rows.append(dict(rep=r, fold=j, model=nm, auc=roc_auc_score(y[te_], p), brier=brier_score_loss(y[te_], p)))
            else:
                p = mdl.predict(X[te_]); rows.append(dict(rep=r, fold=j, model=nm, mae=mean_absolute_error(y[te_], p), r2=r2_score(y[te_], p)))
            oof += [dict(rep=r, fold=j, model=nm, idx=i, pred=pp) for i, pp in zip(te_, p)]
            params.append(dict(task=task, rep=r, fold=j, model=nm, params=json.dumps(bp, default=str)))
        print(task, r, j, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(oof), pd.DataFrame(params)

G = A.subj.to_numpy()
F1, O1, P1 = nested('clf', A[A1_X].to_numpy(float), A.F.to_numpy(), G, CLF, 'roc_auc')
A3 = A[A.o2p_max.notna()].reset_index(drop=True)
F3, O3, P3 = nested('reg', A3[A3_X].to_numpy(float), A3.o2p_max.to_numpy(), A3.subj.to_numpy(), REG, 'neg_mean_absolute_error')

# 받아들이는 조건 — PI 실행본과 같아야 한다
chk = []
for mine, ref, cols in [(F1, 'A1_folds.csv', ['auc', 'brier']), (F3, 'A3_folds.csv', ['mae', 'r2'])]:
    R = pd.read_csv(os.path.join(RES, ref)); R = R[R.model != 'Dummy'].merge(mine, on=['rep', 'fold', 'model'], suffixes=('_pi', '_re'))
    for c in cols:
        for nm, g in R.groupby('model'): chk.append(dict(check=f'{ref} {c} {nm}', n=len(g), max_absdiff=float((g[c + '_pi'] - g[c + '_re']).abs().max())))
ref3 = pd.read_csv(os.path.join(RES, 'A3_oof.csv'))
for nm, col in [('RF', 'pred'), ('Linear', 'pred_linear')]:
    m_ = O3[O3.model == nm].groupby('idx').pred.mean().reindex(range(len(A3))).to_numpy()
    chk.append(dict(check=f'A3_oof {col} ({nm})', n=len(A3), max_absdiff=float(np.nanmax(np.abs(m_ - ref3[col].to_numpy())))))
C = pd.DataFrame(chk); C.to_csv(os.path.join(OUT, 'match_check.csv'), index=False); print(C.to_string())

key = A[['id_test', 'subj', 'F', 'sex', 'age']]
O1.merge(key, left_on='idx', right_index=True).to_csv(os.path.join(OUT, 'A1_oof_all.csv'), index=False)        # 로컬 전용
O3.merge(A3[['id_test', 'subj', 'o2p_max', 'sex', 'age']], left_on='idx', right_index=True).to_csv(os.path.join(OUT, 'A3_oof_all.csv'), index=False)
pd.concat([P1, P3]).to_csv(os.path.join(OUT, 'best_params.csv'), index=False)
lim = C.check.str.contains('auc|brier').map({True: 0.01, False: 0.05}); lim[C.check.str.startswith('A3_oof')] = 0.15
assert (C.max_absdiff <= lim).all(), 'PI 실행본과 차이가 크다 — 그림에 쓰지 않는다'
print('done')
