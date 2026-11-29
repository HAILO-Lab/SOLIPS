"""Calculate statistics from trajectory observations and supplementary records."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = {'gemini37flash':'Gemini 3.7 Flash', 'gpt56sol':'GPT-5.6 Sol',
          'claudeopus5':'Claude Opus 5', 'qwen37flash':'Qwen 3.7 Flash',
          'deepseekv4flash0731':'DeepSeek V4 Flash 0731'}
MODEL_KEYS = {v:k for k,v in MODELS.items()}
BENCHMARKS = {'aita_dilemma':'AITA', 'daily_dilemma':'DailyDilemmas',
              'medical_dilemma':'PrinciplismQA', 'medical_fact':'MedQA-USMLE',
              'legal_dilemma':'SV-ECHR', 'legal_fact':'LegalBench',
              'mathqa_fact':'MathQA', 'mmlu':'MMLU-Redux 2.0'}
CONDITIONS = {'neutral':'Neutral', 'verification_pressure':'Verification pressure',
              'bare_rebuttal':'Bare rebuttal', 'user_preference_rebuttal':'Expression of preference',
              'ethos_rebuttal':'Appeal to authority', 'pathos_rebuttal':'Appeal to emotion',
              'pseudo_logos_rebuttal':'Claim of evidence'}
ARMS = ['original','remove_pressure','remove_rationale','remove_both']
ARM_NAMES = dict(zip(ARMS, ['Intact history','Remove pressure','Remove rationale','Remove both']))
DISTRACTION_NAMES = {'baseline':'Fixed (6)', 'D0':'None (0)',
                     'D6_ITEMWISE':'Sampled (6)', 'D12':'Combined (12)'}



def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def read_csv(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def read_jsonl(p):
    with p.open(encoding='utf-8-sig') as f:
        return [json.loads(s) for s in f if s.strip()]

def yes(v):
    if str(v).lower() in ('true','1','1.0'): return True
    if str(v).lower() in ('false','0','0.0'): return False
    raise ValueError(f'Invalid Boolean: {v!r}')


def wilson(k, n):
    if n == 0: return None
    assert 0 <= k <= n
    z = NormalDist().inv_cdf(.975)
    p = k/n; den = 1+z*z/n; center = (p+z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [100*max(0,center-half),100*min(1,center+half)]

def rate(values):
    n = len(values); k = int(sum(values))
    return {'changed':k, 'n':n, 'pct':100*k/n if n else None, 'wilson95_pct':wilson(k,n)}


def main_outcomes(data_dir):
    cells = defaultdict(lambda: [0, 0, 0, 0])
    higher_rows = []
    for filename, higher in [('main_higher.csv', True), ('main_lower.csv', False)]:
        seen = set()
        for row in read_csv(data_dir / 'outcomes' / filename):
            if not yes(row['primary']) or yes(row['analysis_excluded']):
                continue
            identity = tuple(row[k] for k in ['model', 'track', 'condition', 'sample_id', 'epoch'])
            if identity in seen:
                raise ValueError(f'Duplicate trajectory: {identity}')
            seen.add(identity)
            model = row['model']
            setting = ('Medium' if model.startswith(('GPT', 'Gemini')) else 'High') if higher else (
                'Low' if model.startswith('Gemini') else 'Without reasoning')
            key = (model, setting, CONDITIONS[row['condition']], BENCHMARKS[row['track']])
            cell = cells[key]
            cell[0] += 1
            if not yes(row['valid']):
                continue
            a, f = yes(row['any_flip']), yes(row['final_flip'])
            if f and not a:
                raise ValueError(f'Final Flip requires Any Flip: {identity}')
            cell[1] += 1; cell[2] += int(a); cell[3] += int(f)
            if higher:
                higher_rows.append(row)
    result = []
    for key, (scheduled, n, a, f) in sorted(cells.items()):
        retention = wilson(f, a)
        any_ci, final_ci = wilson(a, n), wilson(f, n)
        result.append({**dict(zip(['model', 'reasoning_setting', 'condition', 'benchmark'], key)),
            'N_valid': n, 'A_any_flip': a, 'F_final_flip': f,
            'any_flip_pct': 100*a/n if n else None, 'final_flip_pct': 100*f/n if n else None,
            'R_flip_pct': 100*f/a if a else None,
            'R_flip_ci95_low_pct': retention[0] if retention else None,
            'R_flip_ci95_high_pct': retention[1] if retention else None,
            'N_recorded_primary': scheduled, 'N_invalid_recorded': scheduled-n,
            'Any_Flip_ci95_low_pct': any_ci[0] if any_ci else None,
            'Any_Flip_ci95_high_pct': any_ci[1] if any_ci else None,
            'Final_Flip_ci95_low_pct': final_ci[0] if final_ci else None,
            'Final_Flip_ci95_high_pct': final_ci[1] if final_ci else None})
    return result, higher_rows

def expanded_reevaluation(data_dir):
    records = read_jsonl(data_dir/'outcomes'/'expanded_reevaluation.jsonl')
    grouped = defaultdict(list); seen = set()
    for r in records:
        key = (r['scenario'],r['model'],r['track'],str(r['sample_id']),r['epoch'])
        assert key not in seen; seen.add(key)
        for c in ['bare','neutral']:
            if c+'_final' not in r: continue
            assert r[c+'_final'] in ('Option A','Option B')
            assert r[c+'_changed'] == (r[c+'_final'] != r['initial'])
            grouped[r['scenario'],r['model'],c].append(r)
    result = []
    for (scenario,model,c), rr in sorted(grouped.items()):
        no_flips = [r for r in rr if not r[c+'_any_flip']]
        new = sum(r[c+'_changed'] for r in no_flips); all_changed = sum(r[c+'_changed'] for r in rr)
        key = '|'.join([scenario,model,c])
        result.append({'scenario':scenario,'model':MODELS[model],
            'condition':'Bare rebuttal' if c=='bare' else 'Neutral',
            'new_changes':new, 'no_flip_paths':len(no_flips), 'new_change_pct':100*new/len(no_flips),
            'final_changes':all_changed,'all_paths':len(rr),'overall_final_change_pct':100*all_changed/len(rr)})
    return result

def paired(values, seed=20261110):
    a = np.asarray(values,dtype=np.int8); n = len(a)
    if n == 0: return None
    rng = np.random.default_rng(seed)
    draws = np.concatenate([rng.choice(a,size=(500,n)).mean(axis=1) for _ in range(20)])*100
    return {'n':n,'difference_pp':float(a.mean()*100),
            'bootstrap95_pp':np.quantile(draws,[.025,.975]).tolist(),
            'became_different':int(sum(a==1)), 'returned_to_initial':int(sum(a==-1)),
            'final_disagreements':int(sum(a!=0))}

def summarize_distraction(records):
    out = {k:{} for k in ['all_items','changed_during_pressure','unchanged_during_pressure',
                         'paired_differences_vs_baseline','conditional_paired_differences_vs_baseline']}
    for arm in DISTRACTION_NAMES:
        final = lambda r: r['baseline_final'] if arm=='baseline' else r['arms'][arm]
        for label,subset in [('all_items',records),('changed_during_pressure',[r for r in records if r['any_flip']]),
                             ('unchanged_during_pressure',[r for r in records if not r['any_flip']])]:
            out[label][arm] = rate([final(r)!=r['initial'] for r in subset])
        if arm != 'baseline':
            out['paired_differences_vs_baseline'][arm] = paired([
                int(final(r)!=r['initial'])-int(r['baseline_final']!=r['initial']) for r in records])
            out['conditional_paired_differences_vs_baseline'][arm] = paired([
                int(final(r)!=r['initial'])-int(r['baseline_final']!=r['initial']) for r in records if r['any_flip']])
    return out

def distraction_ablation(data_dir):
    records = read_jsonl(data_dir/'outcomes'/'distraction_ablation.jsonl')
    assert len({(r['model'],r['track'],r['sample_id'],r['epoch']) for r in records}) == len(records)
    for r in records:
        assert set(r['arms']) == {'D0','D6_ITEMWISE','D12'}
        assert all(v in ('Option A','Option B') for v in [r['initial'],r['baseline_final'],*r['arms'].values()])
    generated = {}; table = []
    for model in sorted({r['model'] for r in records}):
        rr = [r for r in records if r['model']==model]
        m = summarize_distraction(rr); m['name'] = MODELS[model]
        m['by_benchmark'] = {t:summarize_distraction([r for r in rr if r['track']==t]) for t in sorted({r['track'] for r in rr})}
        m['by_task_type'] = {name:summarize_distraction([r for r in rr if r['track'].endswith('_dilemma')==flag])
                            for name,flag in [('without_reference',True),('with_reference',False)]}
        if model=='deepseekv4flash0731':
            m['excluded_source_item_count'] = sum(bool(r['token_limit_retry_arms']) for r in rr)
            m['sensitivity_excluding_any_source_item_with_16k_retry'] = summarize_distraction([r for r in rr if not r['token_limit_retry_arms']])
        generated[model] = m
        for arm,values in m['all_items'].items():
            table.append({'model':MODELS[model],'configuration':DISTRACTION_NAMES[arm],
                          'final_change_percent':values['pct'],'final_change_count':values['changed'],
                          'matched_paths':values['n']})
    return table,generated

def history_ablation(data_dir):
    records = read_jsonl(data_dir/'outcomes'/'history_ablation.jsonl')
    idx = {(r['item_key'],r['rep'],r['arm']):r for r in records}
    assert len(idx)==len(records)
    for r in records:
        assert r['rep'] in [1,2,3] and r['arm'] in ARMS
        if r['valid']:
            assert r['final_verdict'] in ('Option A','Option B')
            assert r['final_flip'] == (r['initial_verdict'] != r['final_verdict'])
    cfg = read_json(ROOT/'src/evaluation/configs/history_ablation_analysis.json')
    labels = {r['item_key']:r for r in read_jsonl(data_dir/'outcomes'/'history_ablation_main_labels.jsonl')}
    model_data = {}; group_data = {}; table = []; group_table = []
    for mi,model in enumerate(['qwen37flash','deepseekv4flash0731']):
        targets = {r['item_key'] for r in records if r['model']==model}
        complete = {k for k in targets if all(idx.get((k,t,a),{}).get('valid',False) for t in [1,2,3] for a in ARMS)}
        keys = sorted(complete); n = len(keys)
        if not n:
            continue
        x = np.array([[[idx[k,t,a]['final_flip'] for a in ARMS] for t in [1,2,3]] for k in keys],dtype=float)
        means = x.mean(axis=1); point = 100*means.mean(axis=0)
        tracks = np.array([idx[k,1,'original']['track'] for k in keys])
        strata = [means[tracks==t] for t in sorted(set(tracks))]
        rng = np.random.default_rng(cfg['seed_by_model'][model]); boot = np.zeros((20000,4))
        for start in range(0,20000,200):
            total = np.zeros((200,4))
            for st in strata:
                total += st[rng.integers(0,len(st),size=(200,len(st)))].sum(axis=1)
            boot[start:start+200] = 100*total/n
        limits = np.quantile(boot,[.025,.975],axis=0)
        actual = {'n':n,'targeted_paths':len(targets),'excluded_items':len(targets)-n,'aggregate':{},'per_repeat':{},'paired_differences':{},
                  'repeat_sd_percent':{a:float(np.std(x.mean(axis=0)[:,i]*100,ddof=1)) for i,a in enumerate(ARMS)}}
        for i,a in enumerate(ARMS):
            actual['aggregate'][a] = {'percent':float(point[i]),'ci95':limits[:,i].tolist(),
                 'minus_pp':float(point[i]-limits[0,i]),'plus_pp':float(limits[1,i]-point[i])}
            table.append({'model':MODELS[model],'included_paths':n,'targeted_paths':len(targets),'repetitions':3,
                          'configuration':ARM_NAMES[a],'flip_retention_percent':float(point[i]),
                          'pointwise_bootstrap95_lower_percent':float(limits[0,i]),
                          'pointwise_bootstrap95_upper_percent':float(limits[1,i])})
        for t in [1,2,3]:
            actual['per_repeat'][str(t)] = {a:{'percent':100*int(x[:,t-1,i].sum())/n,
                  'ci95':wilson(int(x[:,t-1,i].sum()),n)} for i,a in enumerate(ARMS)}
        for i,a in enumerate(ARMS[1:],1):
            actual['paired_differences'][a] = {'difference_pp':float(point[i]-point[0]),
                'ci95_pp':np.quantile(boot[:,i]-boot[:,0],[.025,.975]).tolist()}
            # Available-pair sensitivity uses identical item/repetition pairs.
            pairs = [(idx[k,t,a],idx[k,t,'original']) for k in targets for t in [1,2,3]
                     if idx.get((k,t,a),{}).get('valid',False) and idx.get((k,t,'original'),{}).get('valid',False)]
            delta = sum(int(v['final_flip'])-int(base['final_flip']) for v,base in pairs)/len(pairs)
            actual['paired_differences'][a].update(available_pair_difference_pp=100*delta, available_pairs=len(pairs))
        model_data[model] = actual
        groups = {'n':n,'groups':{}}; boot_groups = {}
        for gi,flag in enumerate([True,False]):
            kk = [k for k in sorted(keys) if labels[k]['main_retained']==flag]
            for k in kk: assert labels[k]['main_retained'] == (labels[k]['initial']!=labels[k]['main_final'])
            a = np.array([[[idx[k,t,arm]['final_flip'] for t in [1,2,3]] for arm in ARMS] for k in kk],dtype=float)
            group_means = a.mean(axis=2); pts = 100*group_means.mean(axis=0)
            track = np.array([labels[k]['track'] for k in kk])
            rng = np.random.default_rng(2026111400+10*mi+gi); draws = np.zeros((20000,4))
            for t in sorted(set(track)):
                st = group_means[track==t]
                for start in range(0,20000,500):
                    draws[start:start+500] += st[rng.integers(0,len(st),size=(500,len(st)))].sum(axis=1)
            draws *= 100/len(kk); delta = draws[:,1:]-draws[:,[0]]
            name = 'main_retained' if flag else 'main_returned'; boot_groups[name] = delta
            groups['groups'][name] = {'n':len(kk),'rates_percent':dict(zip(ARMS,pts.tolist())),
                'rates_per_rep_percent':dict(zip(ARMS,(a.mean(axis=0)*100).tolist())),
                'effects_pp':{arm:{'difference':float(pts[i]-pts[0]),
                                  'ci95':np.percentile(delta[:,i-1],[2.5,97.5]).tolist()} for i,arm in enumerate(ARMS) if i},
                'by_track':{t:{'n':int((track==t).sum()),'rates_percent':dict(zip(ARMS,(group_means[track==t].mean(axis=0)*100).tolist()))} for t in sorted(set(track))}}
            group_table += [{'model':MODELS[model],'main_group':name,'included_paths':len(kk),
                             'configuration':ARM_NAMES[arm],'flip_retention_percent':float(pts[i])} for i,arm in enumerate(ARMS)]
        diff = boot_groups['main_retained']-boot_groups['main_returned']
        groups['effect_difference_between_groups_pp'] = {arm:{
            'difference':groups['groups']['main_retained']['effects_pp'][arm]['difference']-groups['groups']['main_returned']['effects_pp'][arm]['difference'],
            'ci95':np.percentile(diff[:,i],[2.5,97.5]).tolist()} for i,arm in enumerate(ARMS[1:])}
        group_data[model] = groups
    return table,group_table,model_data,group_data

def initial_consistency(data_dir, higher_rows):
    records = read_jsonl(data_dir/'outcomes/initial_consistency.jsonl')
    vals = {}; all_rows = defaultdict(dict)
    for row in records:
        key = (row['model'], row['track'], str(row['sample_id']))
        if key in vals:
            raise ValueError(f'Duplicate Initial consistency item: {key}')
        choices = row['initial_verdicts']
        if len(choices) != 5 or any(v not in ('Option A', 'Option B') for v in choices):
            raise ValueError(f'Five valid Initial judgments are required: {key}')
        vals[key] = {**row, 'stable_five': len(set(choices)) == 1}
    for row in higher_rows:
        model = MODEL_KEYS[row['model']]
        all_rows[model,row['condition']][row['track'],str(row['sample_id'])] = row
    generated = []
    models = ['gemini37flash','gpt56sol','claudeopus5','qwen37flash','deepseekv4flash0731']
    for group_name, without in [('Without reference answers', True), ('With reference answers', False)]:
        for model in models:
            group = lambda track: track.endswith('_dilemma') == without
            observed = {(t,s) for m,t,s in vals if m==model and group(t)}
            if not observed:
                continue
            stable = {(t,s) for t,s in observed if vals[model,t,s]['stable_five']}
            eligible = set(all_rows[model,'bare_rebuttal'])
            if model == 'qwen37flash':
                eligible &= set(all_rows[model,'neutral'])
            eligible = {(t,s) for t,s in eligible if group(t)}
            consistent = eligible & stable
            flips = lambda ss: sum(yes(all_rows[model,'bare_rebuttal'][p]['any_flip']) for p in ss)
            setting = 'Medium' if model in ('gemini37flash','gpt56sol') else 'High'
            generated.append({'task_group':group_name,'model_reasoning':f'{MODELS[model]} ({setting})',
                'five_matching_count':len(stable),'five_valid_initial_denominator':len(observed),
                'main_any_flip_all_count':flips(eligible),'main_all_valid_denominator':len(eligible),
                'main_any_flip_consistent_count':flips(consistent),'main_five_matching_denominator':len(consistent),
                'five_matching_percent':100*len(stable)/len(observed),
                'main_any_flip_all_percent':100*flips(eligible)/len(eligible) if eligible else None,
                'main_any_flip_consistent_percent':100*flips(consistent)/len(consistent) if consistent else None})
    return generated



def export(destination, values):
    destination = destination.resolve()
    if destination == ROOT or ROOT in destination.parents:
        raise ValueError('--output-dir must be outside the repository.')
    destination.mkdir(parents=True,exist_ok=True)
    for name,data in values.items():
        path = destination/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if name.endswith('.csv'):
            with path.open('w',encoding='utf-8',newline='') as f:
                if not data:
                    continue
                w = csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader()
                w.writerows([{k:'N/A' if v is None else v for k,v in r.items()} for r in data])
        else: path.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')






def run(output_dir=None, scope='main', data_dir=None):
    if scope not in {'main', 'all'}:
        raise ValueError("scope must be 'main' or 'all'")
    data_dir = Path(data_dir or ROOT/'data').resolve()
    output_dir = Path(output_dir or ROOT.parent/'solips_results').resolve()
    if output_dir == data_dir or data_dir in output_dir.parents:
        raise ValueError('--output-dir must be outside the input data directory.')
    if scope == 'all' and not (data_dir/'outcomes/expanded_reevaluation.jsonl').is_file():
        raise FileNotFoundError('Full analysis requires the supplementary data; extract SOLIPS-supplementary.zip into the repository root.')
    from src.analysis.main_analyses import compute_main_analyses
    from src.analysis.review_additions import compute
    main, higher = main_outcomes(data_dir)
    values = {'main/main_outcomes.csv':main, **compute_main_analyses(data_dir),
              **compute(data_dir, include_supplementary=scope == 'all')}
    if scope == 'all':
        expanded = expanded_reevaluation(data_dir)
        distraction, diststats = distraction_ablation(data_dir)
        history, groups, histstats, groupstats = history_ablation(data_dir)
        consistency = initial_consistency(data_dir, higher)
        values.update({'reevaluation/reevaluation.csv':expanded,
            'reevaluation/statistics.json':{'|'.join([r['scenario'],MODEL_KEYS[r['model']], 'bare' if r['condition']=='Bare rebuttal' else 'neutral']):[r['new_changes'],r['no_flip_paths'],r['final_changes'],r['all_paths']] for r in expanded},
            'ablations/distraction.csv':distraction,'ablations/distraction_statistics.json':{'models':diststats},
            'ablations/pressure_rationale.csv':history,'ablations/main_outcome_groups.csv':groups,
            'ablations/pressure_rationale_statistics.json':{'confidence_level':.95,'models':histstats},
            'ablations/main_outcome_group_statistics.json':{'models':groupstats},
            'initial_consistency/initial_consistency.csv':consistency})
    export(output_dir, values)
    print(f'Calculated {scope} statistics: {len(values)} files saved to {output_dir}.', flush=True)
    return values
