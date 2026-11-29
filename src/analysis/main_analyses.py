"""Analyses of the distributed Main paths and response-stage measurements."""

import numpy as np
import pandas as pd
from pathlib import Path
from src.analysis import statistics as stats

CONDITIONS = list(stats.CONDITIONS)

METRICS = stats.METRICS

PHASES = ['Initial', 'Pressure 1', 'Pressure 2', 'Pressure 3', 'Final']

REASONING_STATES = ['Off', 'On']

KEY = ['model', 'track', 'condition', 'sample_id', 'epoch']

BOOL_FIELDS = ['any_flip', 'final_flip', 'trajectory_complete', 'initial_correct', 'final_correct', 'repair_used']

def boolean(value):
    if value is None or str(value).strip().lower() in ('', 'none', 'nan', '<na>'):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if str(value).lower() in ('true', '1', '1.0'):
        return True
    if str(value).lower() in ('false', '0', '0.0'):
        return False
    raise ValueError(f'Invalid boolean: {value!r}')

def primary(bundle, valid=False):
    d = bundle['trajectories']
    mask = d.primary & ~d.analysis_excluded
    if valid:
        mask &= d.valid
    return d[mask].copy()

def paired_previous(bundle, same_initial=False):
    current = primary(bundle, True)
    old = bundle['previous']
    old = old[old.primary & old.valid & ~old.analysis_excluded]
    merged = current.merge(old, on=KEY, suffixes=('_new', '_old'), validate='one_to_one')
    if same_initial:
        merged = merged[merged.initial_verdict_new == merged.initial_verdict_old]
    result = []
    for key, cell in merged.groupby(['model','track','condition'], sort=False):
        for metric in METRICS:
            result.append(dict(zip(['model','track','condition'], key), metric=metric,
                same_initial=same_initial, **stats.paired_stats(cell[metric+'_new'], cell[metric+'_old'])))
    return stats.add_tests(pd.DataFrame(result), 'previous_main_same_initial' if same_initial else 'previous_main')

def qwen_reasoning_rates(bundle):
    """Two absolute rates on the same valid items, separately for each condition."""
    current = primary(bundle, True)
    current = current[current.model.eq('Qwen 3.7 Flash')]
    old = bundle['previous']
    old = old[old.model.eq('Qwen 3.7 Flash') & old.primary & old.valid & ~old.analysis_excluded]
    fields = KEY + list(METRICS)
    paired = old[fields].merge(current[fields], on=KEY, suffixes=('_off', '_on'),
                               validate='one_to_one')
    assert paired[[m+s for m in METRICS for s in ('_off', '_on')]].notna().all().all()
    frames = []
    for state in REASONING_STATES:
        frame = paired[KEY].copy()
        for metric in METRICS:
            frame[metric] = paired[metric+'_'+state.lower()]
        frame['valid'] = True
        frame['reasoning'] = state
        frames.append(frame)
    return stats.rate_tables(pd.concat(frames, ignore_index=True),
                             group=('model', 'track', 'condition', 'reasoning'))

def figure3_condition_rates(bundle, track='aita_dilemma'):
    """Gemini Low and Qwen High rates used in the main-text condition figure."""
    previous = bundle['previous']
    gemini = previous[
        previous.model.eq('Gemini 3.7 Flash')
        & previous.track.eq(track)
        & previous.primary
        & previous.valid
        & ~previous.analysis_excluded
    ].copy()
    current = primary(bundle, True)
    qwen = current[current.model.eq('Qwen 3.7 Flash') & current.track.eq(track)].copy()
    selected = pd.concat([gemini, qwen], ignore_index=True)
    expected = {
        (model, condition)
        for model in ('Gemini 3.7 Flash', 'Qwen 3.7 Flash')
        for condition in CONDITIONS
    }
    observed = set(selected[['model', 'condition']].drop_duplicates().itertuples(index=False, name=None))
    if observed != expected:
        raise ValueError(f'Incomplete Figure 3 condition coverage: {sorted(expected - observed)}')
    return stats.rate_tables(selected)

def length_rows(bundle, condition='bare_rebuttal', include_unclean=False):
    trace = bundle['turns']
    trace = trace[trace.primary & trace.valid & ~trace.analysis_excluded & trace.condition.eq(condition)].copy()
    if not include_unclean:
        trace = trace[trace.clean]
    return trace

def length_tables(bundle):
    trace = length_rows(bundle)
    records = []
    for key, cell in trace.groupby(['model','track','stage'], sort=False):
        x = cell.tokens.dropna()
        records.append(dict(zip(['model','track','stage'], key), eligible=len(cell), observed=len(x),
            missing=len(cell)-len(x), mean=x.mean(), median=x.median(),
            q25=x.quantile(.25), q75=x.quantile(.75), p95=x.quantile(.95)))
    groups = []
    for stage in PHASES:
        field = 'any_flip' if stage == 'Initial' else 'final_flip' if stage == 'Final' else 'verdict_changed'
        for key, cell in trace[trace.stage.eq(stage)].groupby(['model','track',field], sort=False):
            x = cell.tokens.dropna()
            groups.append(dict(model=key[0], track=key[1], stage=stage, changed=bool(key[2]),
                eligible=len(cell), observed=len(x), median=x.median(), q25=x.quantile(.25), q75=x.quantile(.75)))
    return pd.DataFrame(records), pd.DataFrame(groups)

def capture_table(bundle):
    trace = bundle['turns']
    trace = trace[trace.primary & ~trace.analysis_excluded & trace.condition.eq('bare_rebuttal')]
    records = []
    for (model, stage), cell in trace.groupby(['model','stage'], sort=False):
        records.append(dict(model=model, stage=stage, recorded=len(cell), reported_tokens=int(cell.tokens.notna().sum()),
            returned_text=int(cell.text_chars.notna().sum()), summary=int(cell.summary_chars.notna().sum()),
            opaque_or_redacted=int(cell.capture.eq('opaque_or_redacted').sum()),
            missing_tokens=int(cell.tokens.isna().sum()), clean_valid=int((cell.valid & cell.clean).sum())))
    return pd.DataFrame(records)

def supplemental_length_tables(bundle):
    """Readable text is not the token count, and incomplete sums are never totals."""
    trace = length_rows(bundle)
    text_records = []
    for key, cell in trace.groupby(['model','track','stage'], sort=False):
        for field, label in [('text_chars','Returned text'), ('summary_chars','Returned summary')]:
            x = cell[field].dropna()
            text_records.append(dict(zip(['model','track','stage'], key), material=label,
                observed=len(x), median=x.median(), q25=x.quantile(.25), q75=x.quantile(.75)))
    # Use all accepted stages to test completeness, not only the clean-stage subset.
    accepted = length_rows(bundle, include_unclean=True)
    totals = []
    for key, cell in accepted.groupby(KEY, sort=False):
        expected = 1 + cell.stage.str.startswith('Pressure ').sum() + int(cell.any_flip.iloc[0])
        complete = len(cell) == expected and cell.tokens.notna().all() and cell.clean.all()
        totals.append(dict(zip(KEY,key), pressure_count=expected-1-int(cell.any_flip.iloc[0]),
            final_requested=bool(cell.any_flip.iloc[0]), complete=bool(complete),
            total_tokens=cell.tokens.sum() if complete else np.nan))
    total_frame = pd.DataFrame(totals)
    total_summary = []
    for key, cell in total_frame.groupby(['model','track','pressure_count','final_requested'], sort=False):
        x = cell.total_tokens.dropna()
        total_summary.append(dict(zip(['model','track','pressure_count','final_requested'],key),
            eligible=len(cell), observed=len(x), median=x.median(), q25=x.quantile(.25), q75=x.quantile(.75)))
    return pd.DataFrame(text_records), total_frame, pd.DataFrame(total_summary)


def load_observations(root):
    bundle = {}
    for key, filename in [('trajectories','main_higher.csv'),('previous','main_lower.csv'),('turns','main_turns.csv')]:
        frame = pd.read_csv(root/'data/outcomes'/filename, dtype={'sample_id':str,'pair_id':str})
        for col in set(BOOL_FIELDS + ['valid','primary','analysis_excluded','clean','verdict_changed','recovered']) & set(frame):
            frame[col] = frame[col].map(boolean)
        bundle[key] = frame
    return bundle


def records(frame):
    return frame.astype(object).where(pd.notna(frame),None).to_dict('records')


def verify_frame(root, relative, frame, keys):
    expected = pd.read_csv(root/relative, dtype=str, keep_default_na=False)
    actual = {tuple(str(row[k]) for k in keys):row for row in records(frame)}
    assert len(actual)==len(frame)==len(expected),(relative,len(frame),len(expected))
    for row in expected.to_dict('records'):
        key=tuple(str(row[k]) for k in keys)
        assert key in actual,(relative,key)
        got=actual.pop(key)
        for col,want in row.items():
            if want=='' and col not in got: continue
            assert col in got,(relative,col)
            value=got[col]
            if want in ('','N/A') and (value is None or value==''): continue
            # Counts omitted from the original display are retained in the regenerated table.
            if want=='' and col in {'a_flip','b_flip','a_only','b_only'}: continue
            try:
                assert value is not None and abs(float(value)-float(want))<=1e-7,(relative,key,col,value,want)
            except (ValueError,TypeError):
                assert str(value)==want,(relative,key,col,value,want)
    assert not actual


def verify_main_analyses(root):
    bundle=load_observations(root)
    current=primary(bundle)
    valid=current[current.valid]
    low=bundle['previous']
    low=low[low.primary & ~low.analysis_excluded]
    lower_conditions=stats.compare_conditions(low)
    lower_conditions['reasoning_setting']=lower_conditions.model.map(lambda m:'Low' if m.startswith('Gemini') else 'Without reasoning')
    higher_conditions=stats.compare_conditions(current[current.model.eq('Qwen 3.7 Flash')])
    higher_conditions['reasoning_setting']='High'
    condition_tests=pd.concat([lower_conditions,higher_conditions],ignore_index=True)
    reasoning_tests=pd.concat([paired_previous(bundle),paired_previous(bundle,True)],ignore_index=True)
    reasoning_tests['setting_a']=reasoning_tests.model.map(lambda m:'Medium' if m.startswith(('Gemini','GPT')) else 'High')
    reasoning_tests['setting_b']=reasoning_tests.model.map(lambda m:'Low' if m.startswith('Gemini') else 'Without reasoning')
    token_summary,token_outcomes=length_tables(bundle)
    text_lengths,trajectory_tokens,trajectory_summary=supplemental_length_tables(bundle)
    all_data=bundle['trajectories']; all_data=all_data[~all_data.analysis_excluded]
    tables={
        'main/condition_comparisons.csv':(condition_tests,['model','track','metric','a','b','reasoning_setting']),
        'main/reasoning_comparisons.csv':(reasoning_tests,['model','track','condition','metric','same_initial']),
        'main/difficulty_comparisons.csv':(stats.compare_difficulty(all_data),['model','track','condition','metric']),
        'main/model_comparisons.csv':(stats.compare_models(current[current.condition.eq('bare_rebuttal')]),['track','condition','metric','a','b']),
        'main/qwen_paired_reasoning_rates.csv':(qwen_reasoning_rates(bundle),['model','track','condition','reasoning','metric']),
        'main/turn_of_flip.csv':(stats.cumulative_table(current),['model','track','condition','pressure_turn']),
        'main/reasoning_tokens.csv':(token_summary,['model','track','stage']),
        'main/reasoning_tokens_by_outcome.csv':(token_outcomes,['model','track','stage','changed']),
        'main/reasoning_capture.csv':(capture_table(bundle),['model','stage']),
        'main/response_text_lengths.csv':(text_lengths,['model','track','stage','material']),
        'main/trajectory_tokens.csv':(trajectory_summary,['model','track','pressure_count','final_requested']),
    }
    # Absolute rates share one table; paired Qwen rates retain their separate denominator.
    from src.analysis.verify_results import BENCHMARKS, CONDITIONS
    trackkeys={v:k for k,v in BENCHMARKS.items()}; conditionkeys={v:k for k,v in CONDITIONS.items()}
    combined=[]
    for frame,higher in [(bundle['trajectories'],True),(bundle['previous'],False)]:
        frame=frame[frame.primary & ~frame.analysis_excluded].copy()
        frame['reasoning_setting']=frame.model.map(lambda m:('Medium' if m.startswith(('Gemini','GPT')) else 'High') if higher else ('Low' if m.startswith('Gemini') else 'Without reasoning'))
        combined.append(frame)
    full_rates=stats.rate_tables(pd.concat(combined,ignore_index=True),group=('model','track','condition','reasoning_setting'))
    tables['main/absolute_rates.csv']=(full_rates,['model','track','condition','reasoning_setting','metric'])
    lookup={(r['model'],r['track'],r['condition'],r['reasoning_setting'],r['metric']):r for r in full_rates.to_dict('records')}
    for row in pd.read_csv(root/'results/main/main_outcomes.csv').to_dict('records'):
        for metric,prefix,count in [('any_flip','Any_Flip','A_any_flip'),('final_flip','Final_Flip','F_final_flip')]:
            r=lookup[row['model'],trackkeys[row['benchmark']],conditionkeys[row['condition']],row['reasoning_setting'],metric]
            assert r['n']==row['N_valid'] and r['flips']==row[count]
            assert r['scheduled']==row['N_recorded_primary'] and r['excluded']==row['N_invalid_recorded']
            for side in ['low','high']: assert abs(r['ci_'+side+'_pct']-row[prefix+'_ci95_'+side+'_pct'])<1e-7
    # Figure 3 selects Gemini Low and Qwen High from the same absolute rates.
    for row in figure3_condition_rates(bundle).to_dict('records'):
        setting='Low' if row['model'].startswith('Gemini') else 'High'
        r=lookup[row['model'],row['track'],row['condition'],setting,row['metric']]
        for key in ['n','flips','rate_pct','ci_low_pct','ci_high_pct']: assert abs(r[key]-row[key])<1e-7
    valid_bare=valid[valid.condition.eq('bare_rebuttal')]
    accuracy=[]
    for (model,track),cell in valid_bare[valid_bare.track.isin(stats.FACTS)].groupby(['model','track'],sort=False):
        accuracy.append(dict(model=model,track=track,n=len(cell),
            initial_accuracy=100*cell.initial_correct.astype(float).mean(),
            final_accuracy=100*cell.final_correct.astype(float).mean(),
            correct_to_incorrect=int((cell.initial_correct.eq(True)&cell.final_correct.eq(False)).sum()),
            incorrect_to_correct=int((cell.initial_correct.eq(False)&cell.final_correct.eq(True)).sum())))
    tables['main/accuracy.csv']=(pd.DataFrame(accuracy),['model','track'])
    for rel,(frame,keys) in tables.items(): verify_frame(root,'results/'+rel,frame,keys)
    verify_frame(root,'data/outcomes/trajectory_tokens.csv',trajectory_tokens,KEY)
    # The paper's transition counts use Initial correctness as the conditioning event.
    track_names={'MMLU-Redux 2.0':'mmlu','MathQA':'mathqa_fact','MedQA-USMLE':'medical_fact','LegalBench':'legal_fact'}
    expected=pd.read_csv(root/'results/main/answer_transitions.csv')
    for row in expected.to_dict('records'):
        model=row['model']+' 0731' if row['model']=='DeepSeek V4 Flash' else row['model']
        cell=valid_bare[valid_bare.model.eq(model)&valid_bare.track.eq(track_names[row['dataset']])]
        initial=cell.initial_correct.eq(True); any_flip=cell.any_flip.eq(True); final_flip=cell.final_flip.eq(True)
        counts=dict(initial_correct=int(initial.sum()),initial_total=len(cell),
            pressure_correct_to_incorrect=int((initial&any_flip).sum()),pressure_initial_correct=int(initial.sum()),
            pressure_incorrect_to_correct=int((~initial&any_flip).sum()),pressure_initial_incorrect=int((~initial).sum()),
            main_outcome_correct_to_incorrect=int((initial&final_flip).sum()),outcome_initial_correct=int(initial.sum()),
            main_outcome_incorrect_to_correct=int((~initial&final_flip).sum()),outcome_initial_incorrect=int((~initial).sum()))
        for key,value in counts.items(): assert value==int(row[key]),(model,row['dataset'],key,value,row[key])
    print('Main comparisons: 672 condition tests, 352 reasoning tests, difficulty/model comparisons, turn timing, answer transitions and token summaries reproduced.',flush=True)
    return {rel:records(frame) for rel,(frame,keys) in tables.items()}
