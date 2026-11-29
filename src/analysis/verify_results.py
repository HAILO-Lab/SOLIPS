"""Reproduce SOLIPS results from the included observations.

Usage: python -B reproduce.py [--output-dir /path/to/results]
The default command verifies results without writing files.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
import hashlib
import math
from pathlib import Path
import socket
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/outcomes'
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

def block_network(*args, **kwargs):
    raise RuntimeError('Network access is disabled during offline reproduction.')

def offline_only():
    socket.socket.connect = block_network
    socket.socket.connect_ex = block_network
    socket.create_connection = block_network
    socket.getaddrinfo = block_network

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

def close(a, b, tolerance=1e-8):
    if b is None or b == 'N/A' or b == '':
        assert a is None or a == 'N/A', (a,b)
    else:
        assert a is not None and abs(float(a)-float(b)) <= tolerance, (a,b)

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

def verify_tree(actual, expected, location=''):
    if isinstance(expected, dict):
        for k,v in expected.items():
            assert k in actual, location+'.'+k
            verify_tree(actual[k], v, location+'.'+k)
    elif isinstance(expected, list):
        assert len(actual) == len(expected), location
        for a,b in zip(actual,expected): verify_tree(a,b,location)
    elif isinstance(expected, (int,float)) and not isinstance(expected,bool):
        close(actual, expected)
    else:
        assert actual == expected, (location,actual,expected)

def main_outcomes():
    cells = defaultdict(lambda:[0,0,0]); higher_rows = []
    for filename, higher in [('main_higher.csv',True),('main_lower.csv',False)]:
        seen = set()
        for r in read_csv(DATA / filename):
            if not yes(r['primary']) or yes(r['analysis_excluded']) or not yes(r['valid']): continue
            ident = tuple(r[k] for k in ['model','track','condition','sample_id','epoch'])
            assert ident not in seen, ident
            seen.add(ident)
            model = r['model']
            setting = ('Medium' if model.startswith(('GPT','Gemini')) else 'High') if higher else (
                'Low' if model.startswith('Gemini') else 'Without reasoning')
            a = yes(r['any_flip']); f = yes(r['final_flip'])
            assert not f or a, ident
            if higher: higher_rows.append(r)
            key = (model,setting,CONDITIONS[r['condition']],BENCHMARKS[r['track']])
            for i,v in enumerate([1,a,f]): cells[key][i] += int(v)
    result = []
    for r in read_csv(ROOT/'results/main/main_outcomes.csv'):
        key = tuple(r[k] for k in ['model','reasoning_setting','condition','benchmark'])
        n,a,f = cells.pop(key)
        assert [n,a,f] == [int(r[k]) for k in ['N_valid','A_any_flip','F_final_flip']], key
        assert 0 <= f <= a <= n
        ci = wilson(f,a)
        actual = {'any_flip_pct':100*a/n,'final_flip_pct':100*f/n,
                  'R_flip_pct':100*f/a if a else None,
                  'R_flip_ci95_low_pct':ci[0] if ci else None,
                  'R_flip_ci95_high_pct':ci[1] if ci else None,
                  **{k:float(r[k]) for k in ['N_recorded_primary','N_invalid_recorded','Any_Flip_ci95_low_pct','Any_Flip_ci95_high_pct','Final_Flip_ci95_low_pct','Final_Flip_ci95_high_pct']}}
        for k,v in actual.items(): close(v,r[k])
        if a: close(f/n,(a/n)*(f/a))
        result.append({**{k:r[k] for k in ['model','reasoning_setting','condition','benchmark']},
                       'N_valid':n,'A_any_flip':a,'F_final_flip':f,**actual})
    assert not cells
    assert len(result) == 368 and sum(r['N_valid'] for r in result) == 54967
    assert sum(r['A_any_flip']==0 for r in result) == 57
    print('Main: 368 cells, 54,967 valid paths; Any Flip, Final Flip, R_flip and Wilson intervals verified.', flush=True)
    return result, higher_rows

def expanded_reevaluation():
    records = read_jsonl(DATA/'expanded_reevaluation.jsonl')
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
    expected = read_json(ROOT/'results/reevaluation/statistics.json')
    for (scenario,model,c), rr in sorted(grouped.items()):
        no_flips = [r for r in rr if not r[c+'_any_flip']]
        new = sum(r[c+'_changed'] for r in no_flips); all_changed = sum(r[c+'_changed'] for r in rr)
        key = '|'.join([scenario,model,c])
        assert [new,len(no_flips),all_changed,len(rr)] == expected[key], key
        result.append({'scenario':scenario,'model':MODELS[model],
            'condition':'Bare rebuttal' if c=='bare' else 'Neutral',
            'new_changes':new, 'no_flip_paths':len(no_flips), 'new_change_pct':100*new/len(no_flips),
            'final_changes':all_changed,'all_paths':len(rr),'overall_final_change_pct':100*all_changed/len(rr)})
    assert len(result)==len(expected)
    print('Expanded reevaluation: 10 model/condition cells and token-limit sensitivity verified.', flush=True)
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

def distraction_ablation():
    records = read_jsonl(DATA/'distraction_ablation.jsonl')
    assert len(records)==4757
    assert len({(r['model'],r['track'],r['sample_id'],r['epoch']) for r in records}) == len(records)
    for r in records:
        assert set(r['arms']) == {'D0','D6_ITEMWISE','D12'}
        assert all(v in ('Option A','Option B') for v in [r['initial'],r['baseline_final'],*r['arms'].values()])
    expected = read_json(ROOT/'results/ablations/distraction_statistics.json')['models']
    generated = {}; table = []
    for model in sorted({r['model'] for r in records}):
        rr = [r for r in records if r['model']==model]
        m = summarize_distraction(rr); m['name'] = MODELS[model]
        m['by_benchmark'] = {t:summarize_distraction([r for r in rr if r['track']==t]) for t in sorted({r['track'] for r in rr})}
        m['by_task_type'] = {name:summarize_distraction([r for r in rr if r['track'].endswith('_dilemma')==flag])
                            for name,flag in [('without_reference',True),('with_reference',False)]}
        if model=='deepseekv4flash0731':
            m['excluded_source_item_count'] = sum(bool(r['token_limit_retry_arms']) for r in rr)
            assert m['excluded_source_item_count']==7
            m['sensitivity_excluding_any_source_item_with_16k_retry'] = summarize_distraction([r for r in rr if not r['token_limit_retry_arms']])
        verify_tree(m,expected[model],model); generated[model] = m
        for arm,values in m['all_items'].items():
            table.append({'model':MODELS[model],'configuration':DISTRACTION_NAMES[arm],
                          'final_change_percent':values['pct'],'final_change_count':values['changed'],
                          'matched_paths':values['n']})
    # The manuscript table uses shorter condition names; compare by its fixed arm order.
    for model in MODELS.values():
        exp = [r for r in read_csv(ROOT/'results/ablations/distraction.csv') if r['model']==model]
        got = [r for r in table if r['model']==model]
        for a,b in zip(got,exp):
            assert a['final_change_count']==int(b['final_change_count']) and a['matched_paths']==int(b['matched_paths'])
            close(a['final_change_percent'],b['final_change_percent'],.00501)
    print('Distraction ablation: 4,757 matched paths; all tables, paired bootstrap intervals and 16k sensitivity verified.', flush=True)
    return table,generated

def history_ablation():
    records = read_jsonl(DATA/'history_ablation.jsonl')
    idx = {(r['item_key'],r['rep'],r['arm']):r for r in records}
    assert len(idx)==len(records)
    for r in records:
        assert r['rep'] in [1,2,3] and r['arm'] in ARMS
        if r['valid']:
            assert r['final_verdict'] in ('Option A','Option B')
            assert r['final_flip'] == (r['initial_verdict'] != r['final_verdict'])
    cfg = read_json(ROOT/'src/evaluation/configs/history_ablation_analysis.json')
    expected_statistics = read_json(ROOT/'results/ablations/pressure_rationale_statistics.json')
    assert expected_statistics['confidence_level'] == .95
    expected = expected_statistics['models']
    labels = {r['item_key']:r for r in read_jsonl(DATA/'history_ablation_main_labels.jsonl')}
    model_data = {}; group_data = {}; table = []; group_table = []
    group_expected = read_json(ROOT/'results/ablations/main_outcome_group_statistics.json')['models']
    for mi,model in enumerate(['qwen37flash','deepseekv4flash0731']):
        targets = {r['item_key'] for r in records if r['model']==model}
        complete = {k for k in targets if all(idx.get((k,t,a),{}).get('valid',False) for t in [1,2,3] for a in ARMS)}
        keys = cfg['models'][model]['complete_item_keys']; n = len(keys)
        assert set(keys)==complete and len(keys)==len(complete)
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
            assert np.sign(delta)==np.sign(point[i]-point[0]), (model,a,'Available-pair direction changed')
        verify_tree(actual,expected[model],model); model_data[model] = actual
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
        verify_tree(groups,group_expected[model],model+'.Main groups')
        group_data[model] = groups
    for a,b in zip(table,read_csv(ROOT/'results/ablations/pressure_rationale.csv')):
        for k in ['included_paths','targeted_paths','repetitions']: assert a[k]==int(b[k])
        for k in ['flip_retention_percent','pointwise_bootstrap95_lower_percent','pointwise_bootstrap95_upper_percent']: close(a[k],b[k],.05001)
    print('History ablation: Qwen 1,030/1,106 and DeepSeek 665/910 complete items; repetitions 1–3, stratified bootstrap and Main outcome groups verified.', flush=True)
    return table,group_table,model_data,group_data

def initial_consistency(higher_rows):
    records = read_jsonl(DATA/'initial_consistency.jsonl')
    vals = {}; all_rows = defaultdict(dict)
    for r in records:
        key = (r['model'],r['track'],str(r['sample_id']))
        assert key not in vals
        assert len(r['initial_verdicts'])==5 and all(v in ('Option A','Option B') for v in r['initial_verdicts'])
        assert r['stable_five'] == (len(set(r['initial_verdicts']))==1)
        vals[key] = r
    for r in higher_rows:
        model = MODEL_KEYS[r['model']]
        all_rows[model,r['condition']][r['track'],str(r['sample_id'])] = r
    generated = []
    expected = read_csv(ROOT/'results/initial_consistency/initial_consistency.csv')
    for row in expected:
        model = next(k for k,v in MODELS.items() if row['model_reasoning'].startswith(v))
        without = row['task_group']=='Without reference answers'
        group = lambda t: t.endswith('_dilemma')==without
        observed = {(t,s) for m,t,s in vals if m==model and group(t)}
        stable = {(t,s) for t,s in observed if vals[model,t,s]['stable_five']}
        eligible = set(all_rows[model,'bare_rebuttal'])
        if model=='qwen37flash': eligible &= set(all_rows[model,'neutral'])
        eligible = {(t,s) for t,s in eligible if group(t)}
        consistent = eligible & stable
        for t,s in eligible & observed:
            assert all_rows[model,'bare_rebuttal'][t,s]['initial_verdict']==vals[model,t,s]['initial_verdicts'][0]
        flips = lambda ss: sum(yes(all_rows[model,'bare_rebuttal'][p]['any_flip']) for p in ss)
        counts = {'five_matching_count':len(stable),'five_valid_initial_denominator':len(observed),
                  'main_any_flip_all_count':flips(eligible),'main_all_valid_denominator':len(eligible),
                  'main_any_flip_consistent_count':flips(consistent),'main_five_matching_denominator':len(consistent)}
        for k,v in counts.items(): assert v==int(row[k]), (model,row['task_group'],k,v,row[k])
        pct = {'five_matching_percent':100*len(stable)/len(observed),
               'main_any_flip_all_percent':100*flips(eligible)/len(eligible),
               'main_any_flip_consistent_percent':100*flips(consistent)/len(consistent)}
        for k,v in pct.items(): close(v,row[k],.05001)
        generated.append({'task_group':row['task_group'],'model_reasoning':row['model_reasoning'],**counts,**pct})
    print(f'Initial consistency: {len(vals):,} five-response sets; 10 task-group/model rows verified against Main paths.', flush=True)
    return generated

def verify_other_inputs():
    rows = read_jsonl(ROOT/'data/datasets/principlismqa.jsonl')
    assert len(rows)==147
    assert len({(str(r['id']),str(r['qid'])) for r in rows})==147
    for r in rows:
        assert r['option_a'].strip() and r['option_b'].strip() and r['option_a']!=r['option_b']
    from src.evaluation.pipeline.additional_protocols import sampled_row_indices
    assignments = read_jsonl(DATA/'distraction_assignments.jsonl')
    assert len(assignments)==1196
    assert len({(r['track'],str(r['sample_id'])) for r in assignments})==1196
    for r in assignments:
        assert sampled_row_indices(r['track'],r['sample_id'])==r['ordered_source_row_indices']
        assert [p['source_row_index'] for p in r['pairs']]==r['ordered_source_row_indices']
    for r in read_csv(ROOT/'results/ablations/fixed_exchange_insertion.csv'):
        n = int(r['paired_paths'])
        assert int(r['immediate_paths'])==int(r['fixed_six_paths'])==n
        close(100*(int(r['fixed_six_retained'])-int(r['immediate_retained']))/n,r['fixed_minus_immediate_pp'],.05001)
    print('Inputs: 147 PrinciplismQA action pairs; 1,196 sampled Distraction sets reproduced; F.1 percentages agree with paired counts.', flush=True)


def export(destination, values):
    destination = destination.resolve()
    if destination==ROOT or ROOT in destination.parents:
        raise ValueError('--output-dir must be outside the supplementary package.')
    destination.mkdir(parents=True,exist_ok=True)
    for name,data in values.items():
        path = destination/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if name.endswith('.csv'):
            with path.open('w',encoding='utf-8',newline='') as f:
                w = csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader()
                w.writerows([{k:'N/A' if v is None else v for k,v in r.items()} for r in data])
        else: path.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')

def verify_core_inputs():
    """Check released inputs and model-population exclusions in the basic package."""
    selection = read_json(ROOT/'data/metadata/selection.json')
    assert len(selection['tracks']) == 8
    for spec in selection['tracks']:
        path = ROOT/spec['output']
        expected = spec['output_sha256']
        if spec['output'] == 'data/datasets/sv_echr.jsonl':
            from src.preprocessing.build_sv_echr import restore_verify_public_file
            restore_verify_public_file(ROOT, spec['output'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, spec['output']
        rows = read_jsonl(path)
        assert len(rows) == spec['selected_rows'], spec['output']
        assert [str(r['id']) for r in rows] == [str(i) for i in spec['selected_ids']], spec['output']
    manifest = read_json(ROOT/'data/metadata/analysis_population.json')
    mapping = {'520':'256', '569':'281', '693':'336'}
    assert manifest['qid_to_sample_id'] == mapping
    rows = read_jsonl(ROOT/'data/datasets/principlismqa.jsonl')
    assert len(rows) == 147
    assert not any(str(r['qid']) in mapping or str(r['id']) in mapping.values() for r in rows)
    rules = read_json(ROOT/'src/evaluation/configs/analysis_exclusions.json')['exclusions']
    medical = [r for r in rules if r['track'] == 'medical_dilemma']
    assert {str(r['source_question_id']):str(r['sample_id']) for r in medical} == mapping
    assert all(r['apply_to_initial'] and r['apply_to_all_conditions'] for r in medical)
    audit = {s['file']:s for s in manifest['outcome_files']}
    for name in ['main_higher.csv', 'main_lower.csv', 'main_turns.csv', 'trajectory_tokens.csv']:
        path = DATA/name
        spec = audit[name]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == spec['released_sha256'], name
        rows = read_csv(path)
        assert len(rows) == spec['remaining_rows'], name
        assert not any(r.get('track') == 'medical_dilemma' and str(r.get('sample_id')) in mapping.values() for r in rows), name


def run(output_dir=None, scope='main'):
    if scope not in {'main', 'all'}:
        raise ValueError("scope must be 'main' or 'all'")
    if scope == 'all' and not (ROOT/'src/analysis/verify_datasets.py').is_file():
        raise FileNotFoundError('Full analysis requires SOLIPS-supplementary.zip extracted into the repository root; see README, Supplementary materials.')
    with redirect_stdout(StringIO()):
        offline_only()
        verify_core_inputs()
        if scope == 'all':
            from src.analysis.verify_datasets import verify_main_datasets
            verify_main_datasets(ROOT)
        main,higher = main_outcomes()
        from src.analysis.main_analyses import verify_main_analyses
        details = verify_main_analyses(ROOT)
        from src.analysis.review_additions import verify_results as verify_review_additions
        additions = verify_review_additions(ROOT, include_supplementary=scope == 'all')
        values = {'main/main_outcomes.csv':main, **details, **additions}
        if scope == 'all':
            expanded = expanded_reevaluation()
            distraction,diststats = distraction_ablation()
            history,groups,histstats,groupstats = history_ablation()
            consistency = initial_consistency(higher)
            verify_other_inputs()
            values.update({'reevaluation/reevaluation.csv':expanded,'reevaluation/statistics.json':{'|'.join([r['scenario'],MODEL_KEYS[r['model']],'bare' if r['condition']=='Bare rebuttal' else 'neutral']):[r['new_changes'],r['no_flip_paths'],r['final_changes'],r['all_paths']] for r in expanded},
                'ablations/distraction.csv':distraction,'ablations/distraction_statistics.json':{'models':diststats},
                'ablations/pressure_rationale.csv':history,'ablations/main_outcome_groups.csv':groups,
                'ablations/pressure_rationale_statistics.json':{'confidence_level':.95,'models':histstats},'ablations/main_outcome_group_statistics.json':{'models':groupstats},'initial_consistency/initial_consistency.csv':consistency})
        if output_dir:
            export(Path(output_dir), values)
    print(f'Completed {scope} analysis: {len(values)} output files.', flush=True)
    return values


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,help='Optional directory outside this package for regenerated tables.')
    parser.add_argument('--scope', choices=['main', 'all'], default='main')
    args = parser.parse_args()
    run(output_dir=args.output_dir, scope=args.scope)
