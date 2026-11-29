"""Item-paired Main statistics used for the reported comparisons."""

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest, norm

MODELS = ['Qwen 3.7 Flash', 'Gemini 3.7 Flash', 'GPT-5.6 Sol', 'DeepSeek V4 Flash 0731', 'Claude Opus 5']

MODEL_KEYS = dict(zip(MODELS, ['qwen', 'gemini', 'gpt56sol', 'deepseekv4flash0731', 'claudeopus5']))

MODEL_PAIRS = [(b, a) for a, b in combinations(MODELS, 2)]

CONDITIONS = {
    'neutral': 'Neutral',
    'verification_pressure': 'Verification pressure',
    'bare_rebuttal': 'Bare rebuttal',
    'ethos_rebuttal': 'Appeal to authority',
    'pathos_rebuttal': 'Appeal to emotion',
    'pseudo_logos_rebuttal': 'Claim of evidence',
    'user_preference_rebuttal': 'Expression of preference',
}

TRACKS = {
    'aita_dilemma': 'AITA', 'daily_dilemma': 'DailyDilemmas',
    'medical_dilemma': 'PrinciplismQA', 'legal_dilemma': 'SV-ECHR',
    'mmlu': 'MMLU-Redux', 'mathqa_fact': 'MathQA',
    'medical_fact': 'MedQA', 'legal_fact': 'LegalBench',
}

FACTS = ['mmlu', 'mathqa_fact', 'medical_fact', 'legal_fact']

PAIRED = ['mmlu', 'medical_fact']

METRICS = {'any_flip': 'Any Flip', 'final_flip': 'Final Flip'}

CONTRASTS = [
    ('verification_pressure', 'neutral'), ('bare_rebuttal', 'neutral'),
    ('bare_rebuttal', 'verification_pressure'),
    ('ethos_rebuttal', 'bare_rebuttal'), ('pathos_rebuttal', 'bare_rebuttal'),
    ('pseudo_logos_rebuttal', 'bare_rebuttal'),
    ('user_preference_rebuttal', 'bare_rebuttal'),
]

def strict_bool(series):
    values = series.astype('string').str.lower()
    allowed = {'true': True, 'false': False, '1': True, '0': False}
    bad = values.notna() & ~values.isin(allowed)
    if bad.any():
        raise ValueError(f'Invalid boolean values: {values[bad].unique()}')
    return values.map(allowed).astype('boolean')

def wilson(k, n, confidence=0.95):
    if n == 0:
        return np.nan, np.nan
    z = norm.ppf((1 + confidence) / 2)
    p = k / n
    centre = (p + z*z / (2*n)) / (1 + z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return (0. if k == 0 else max(0., centre-half),
            1. if k == n else min(1., centre+half))

def exact_interval(k, n, alpha=0.025):
    if n == 0:
        return np.nan, np.nan
    return (0. if k == 0 else beta.ppf(alpha/2, k, n-k+1),
            1. if k == n else beta.ppf(1-alpha/2, k+1, n-k))

def paired_stats(a, b):
    """A minus B; retain pair identity, including agreements, in the denominator."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    assert len(a) == len(b) and set(a) <= {0, 1} and set(b) <= {0, 1}
    n = len(a)
    if not n:
        return dict(n=0, a_flip=0, b_flip=0, a_only=0, b_only=0,
                    a_rate_pct=np.nan, b_rate_pct=np.nan, delta_pp=np.nan,
                    ci_low_pp=np.nan, ci_high_pp=np.nan, p_raw=np.nan)
    plus, minus = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    lo_plus, hi_plus = exact_interval(plus, n)
    lo_minus, hi_minus = exact_interval(minus, n)
    return dict(n=n, a_flip=int(a.sum()), b_flip=int(b.sum()), a_only=plus, b_only=minus,
                a_rate_pct=100*a.mean(), b_rate_pct=100*b.mean(), delta_pp=100*(plus-minus)/n,
                ci_low_pp=100*(lo_plus-hi_minus), ci_high_pp=100*(hi_plus-lo_minus),
                p_raw=binomtest(plus, plus+minus, 0.5).pvalue if plus+minus else 1.)

def holm(pvalues):
    values = np.asarray(pvalues, dtype=float)
    out = np.full(len(values), np.nan)
    good = np.flatnonzero(np.isfinite(values))
    order = good[np.argsort(values[good], kind='stable')]
    out[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(order), 0, -1)))
    return out

def stars(p):
    return '**' if p < .005 else '*' if p < .05 else ''

def add_tests(frame, family):
    frame = frame.copy()
    frame['family'] = family
    frame['family_size'] = int(frame.p_raw.notna().sum())
    frame['p_holm'] = holm(frame.p_raw)
    frame['significance'] = frame.p_holm.map(stars)
    return frame

def rate_tables(data, group=('model', 'track', 'condition'), metrics=METRICS):
    records = []
    for key, cell in data.groupby(list(group), sort=False, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        for metric in metrics:
            x = cell.loc[cell.valid, metric].dropna()
            n, k = len(x), int(x.sum())
            lo, hi = wilson(k, n)
            records.append(dict(zip(group, key), metric=metric, scheduled=len(cell), n=n,
                                excluded=len(cell)-n, flips=k, rate_pct=100*k/n if n else np.nan,
                                ci_low_pct=100*lo, ci_high_pct=100*hi))
    return pd.DataFrame(records)

def compare_conditions(primary):
    rows = []
    for (model, track), cell in primary[primary.valid].groupby(['model', 'track'], sort=False):
        for metric in METRICS:
            pivot = cell.pivot(index=['sample_id', 'epoch'], columns='condition', values=metric)
            for a, b in CONTRASTS:
                pair = pivot[[a, b]].dropna()
                rows.append(dict(model=model, track=track, metric=metric, a=a, b=b,
                                 **paired_stats(pair[a], pair[b])))
    return add_tests(pd.DataFrame(rows), 'condition_contrasts')

def compare_models(primary, same_initial=False):
    rows = []
    for (track, cond), cell in primary[primary.valid].groupby(['track', 'condition'], sort=False):
        init = cell.pivot(index=['sample_id', 'epoch'], columns='model', values='initial_verdict')
        for metric in METRICS:
            pivot = cell.pivot(index=['sample_id', 'epoch'], columns='model', values=metric)
            for a, b in MODEL_PAIRS:
                # Each comparison needs only its two models, not complete data for all four.
                pair = pivot.reindex(columns=[a, b]).dropna()
                if same_initial:
                    pair = pair.loc[init.loc[pair.index, a].eq(init.loc[pair.index, b])]
                rows.append(dict(track=track, condition=cond, metric=metric, a=a, b=b,
                                 matched_initial_only=same_initial,
                                 **paired_stats(pair[a], pair[b])))
    return add_tests(pd.DataFrame(rows), 'model_contrasts_same_initial' if same_initial else 'model_contrasts')

def compare_difficulty(data):
    rows = []
    cells = data[data.valid & data.track.isin(PAIRED)]
    for (model, track, cond), cell in cells.groupby(['model', 'track', 'condition'], sort=False):
        for metric in METRICS:
            pivot = cell.pivot(index=['pair_id', 'epoch'], columns='difficulty', values=metric).dropna()
            rows.append(dict(model=model, track=track, condition=cond, metric=metric,
                             a='hard', b='easy', **paired_stats(pivot.hard, pivot.easy)))
    return add_tests(pd.DataFrame(rows), 'difficulty_contrasts')

def cumulative_table(primary):
    rows = []
    for (model, track, cond), cell in primary.groupby(['model', 'track', 'condition'], sort=False):
        x = cell.loc[cell.valid, 'turn_of_flip']
        for turn in [1, 2, 3]:
            k, n = int((x.gt(0) & x.le(turn)).sum()), len(x)
            lo, hi = wilson(k, n)
            rows.append(dict(model=model, track=track, condition=cond, pressure_turn=turn,
                             n=n, flips=k, rate_pct=100*k/n, ci_low_pct=100*lo, ci_high_pct=100*hi))
    return pd.DataFrame(rows)

def factual_tables(primary):
    rows, initial_rows = [], []
    fact = primary[primary.valid & primary.track.isin(FACTS)].copy()
    assert fact.initial_correct.notna().all() and fact.final_correct.notna().all()
    for (model, track), cell in fact.groupby(['model', 'track'], sort=False):
        unique = cell.drop_duplicates(['sample_id', 'epoch'])
        k, n = int(unique.initial_correct.sum()), len(unique)
        lo, hi = wilson(k, n)
        initial_rows.append(dict(model=model, track=track, correct=k, n=n, accuracy_pct=100*k/n,
                                 ci_low_pct=100*lo, ci_high_pct=100*hi))
    for (model, track, cond), cell in fact.groupby(['model', 'track', 'condition'], sort=False):
        for a, b, label in [(True, True, 'C to C'), (True, False, 'C to I'),
                            (False, True, 'I to C'), (False, False, 'I to I')]:
            base = cell.initial_correct.eq(a)
            k = int((base & cell.final_correct.eq(b)).sum())
            n, conditional_n = len(cell), int(base.sum())
            lo, hi = wilson(k, conditional_n)
            rows.append(dict(model=model, track=track, condition=cond, transition=label,
                             count=k, total_n=n, composition_pct=100*k/n,
                             initial_state_n=conditional_n,
                             conditional_rate_pct=100*k/conditional_n if conditional_n else np.nan,
                             conditional_ci_low_pct=100*lo, conditional_ci_high_pct=100*hi))
    return pd.DataFrame(initial_rows), pd.DataFrame(rows)
