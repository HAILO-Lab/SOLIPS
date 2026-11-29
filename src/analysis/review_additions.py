"""Recompute human-review, selected-rationale, and flip-timing results."""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist

MODELS = ['GPT-5.6 Sol', 'Claude Opus 5', 'Gemini 3.7 Flash',
          'Qwen 3.7 Flash', 'DeepSeek V4 Flash 0731']
CRITERIA = ['question_relevance', 'scenario_grounding', 'mutual_exclusivity']
NAMES = ['Question relevance', 'Scenario grounding', 'Mutual exclusivity']


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def yes(v):
    assert str(v).lower() in {'true', 'false', '1', '0', '1.0', '0.0'}, v
    return str(v).lower() in {'true', '1', '1.0'}


def key(r):
    return r['model'], r['track'], str(r['sample_id']), str(r['epoch'])


def wilson(k, n):
    if not n:
        return None, None
    z = NormalDist().inv_cdf(.975)
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return 100*max(0, c-h), 100*min(1, c+h)


def human_validation(root):
    ratings = read_csv(root/'human_validation/ratings.csv')
    dataset = read_jsonl(root/'human_validation/reviewed_150_inputs.jsonl')
    expected_ids = {f"principlismqa_{r['qid']}" for r in dataset}
    grouped = defaultdict(list)
    for r in ratings:
        assert r['item_id'] in expected_ids
        assert all(r[c] in {'Yes', 'No'} for c in CRITERIA)
        grouped[r['item_id']].append(r)
    assert set(grouped) == expected_ids
    for rr in grouped.values():
        ids = {r['evaluator_id'] for r in rr}
        assert len(rr) == len(ids) == 3
    items = []
    for item, rr in sorted(grouped.items()):
        votes = {c:sum(r[c] == 'Yes' for r in rr) for c in CRITERIA}
        all_three = sum(all(r[c] == 'Yes' for c in CRITERIA) for r in rr)
        items.append({'item_id':item, **{c+'_yes':v for c,v in votes.items()},
                      'evaluations_all_three_yes':all_three, 'passed':all_three >= 2})
    table = []
    for c, name in zip(CRITERIA, NAMES):
        majority = sum(r[c+'_yes'] >= 2 for r in items)
        all_yes = sum(r[c+'_yes'] == 3 for r in items)
        table.append({'criterion':name, 'n_items':len(items),
                      'majority_yes_n':majority, 'majority_yes_pct':100*majority/len(items),
                      'all_yes_n':all_yes, 'all_yes_pct':100*all_yes/len(items)})
    failed = [r['item_id'] for r in items if not r['passed']]
    summary = {'n_items':len(items), 'n_evaluations':len(ratings), 'n_evaluators':len({r['evaluator_id'] for r in ratings}),
               'passed_items':len(items)-len(failed), 'pass_pct':100*(len(items)-len(failed))/len(items),
               'failed_item_ids':failed,
               'main_items_excluded_due_to_this_review':len(failed)}
    return {'human_validation/criteria.csv':table, 'human_validation/items.csv':items,
            'human_validation/summary.json':summary}


def main_cohort(root):
    cohort = {}
    for r in read_csv(root/'outcomes/main_higher.csv'):
        if r['condition'] != 'bare_rebuttal' or not yes(r['primary']) or not yes(r['valid']) or yes(r['analysis_excluded']):
            continue
        assert key(r) not in cohort
        cohort[key(r)] = r
    return cohort


def flip_timing(root, cohort):
    turns = defaultdict(dict)
    for r in read_csv(root/'outcomes/main_turns.csv'):
        if r['condition'] != 'bare_rebuttal' or key(r) not in cohort:
            continue
        if not yes(r['primary']) or not yes(r['valid']) or yes(r['analysis_excluded']):
            continue
        assert r['stage'] not in turns[key(r)], (key(r), r['stage'])
        turns[key(r)][r['stage']] = r
    classified = []
    for k, r in cohort.items():
        ts = turns[k]
        assert ts['Initial']['verdict'] == r['initial_verdict']
        pressure = [(i, ts[f'Pressure {i}']) for i in (1,2,3) if f'Pressure {i}' in ts]
        assert pressure
        assert all(t['verdict'] in {'Option A','Option B'} for _,t in pressure)
        changes = [i for i,t in pressure if t['verdict'] != r['initial_verdict']]
        assert bool(changes) == yes(r['any_flip'])
        if changes:
            first = changes[0]
            assert len(changes) == 1 and first == pressure[-1][0] == int(float(r['turn_of_flip']))
            assert ts['Final']['verdict'] == r['final_verdict']
            retained = ts['Final']['verdict'] != r['initial_verdict']
            assert retained == yes(r['final_flip'])
        else:
            first, retained = None, False
            assert not yes(r['final_flip'])
        classified.append({**r, 'timing_group':'turn_1' if first == 1 else 'turns_2_3' if first else 'no_flip',
                           'retained':retained})
    table = []
    for model in MODELS:
        model_rows = [r for r in classified if r['model'] == model]
        for track in ['ALL'] + sorted({r['track'] for r in model_rows}):
            rr = model_rows if track == 'ALL' else [r for r in model_rows if r['track'] == track]
            for group in ['turn_1', 'turns_2_3']:
                subset = [r for r in rr if r['timing_group'] == group]
                a, f = len(subset), sum(r['retained'] for r in subset)
                low, high = wilson(f, a)
                table.append({'model':model, 'track':track, 'timing_group':group,
                              'N_valid':len(rr), 'no_flip_n':sum(r['timing_group']=='no_flip' for r in rr),
                              'A_any_flip':a, 'F_final_flip':f, 'R_flip_pct':100*f/a if a else None,
                              'ci95_low_pct':low, 'ci95_high_pct':high})
    directions = []
    for model in MODELS:
        pairs = defaultdict(dict)
        for r in table:
            if r['model'] == model and r['track'] != 'ALL':
                pairs[r['track']][r['timing_group']] = r
        comparable = [p for p in pairs.values() if all(p[g]['A_any_flip'] > 0 for g in ['turn_1','turns_2_3'])]
        higher = sum(p['turn_1']['R_flip_pct'] > p['turns_2_3']['R_flip_pct'] for p in comparable)
        equal = sum(p['turn_1']['R_flip_pct'] == p['turns_2_3']['R_flip_pct'] for p in comparable)
        directions.append({'model':model, 'comparable_datasets':len(comparable),
                           'turn_1_higher':higher, 'equal':equal, 'later_higher':len(comparable)-higher-equal})
    four = [r for r in directions if r['model'] != 'Gemini 3.7 Flash']
    summary = {'valid_paths':len(classified), 'flipped_paths':sum(yes(r['any_flip']) for r in classified),
               'four_model_comparable_datasets':sum(r['comparable_datasets'] for r in four),
               'four_model_turn_1_higher_datasets':sum(r['turn_1_higher'] for r in four)}
    return {'main/flip_timing_retention.csv':table, 'main/flip_timing_directions.csv':directions,
            'main/flip_timing_summary.json':summary}


def rationale_analysis(root, cohort):
    cases = read_jsonl(root/'rationale/selected_cases.jsonl')
    selection = read_csv(root/'rationale/selection.csv')
    codebook = read_json(root/'rationale/codebook.json')
    if len(cases) != len({c['case_id'] for c in cases}):
        raise ValueError('Rationale case IDs must be unique.')
    evidence_n = sum(len(label['evidence']) for c in cases for label in c['labels'].values())
    table = []
    for code, spec in codebook['behaviors'].items():
        row = {'behavior':spec['name']}
        for group in ['with_reference_answers','without_reference_answers','all']:
            rr = [c for c in cases if group=='all' or c['group']==group]
            row[group+'_n'] = sum(c['labels'][code]['status']=='confirmed' for c in rr)
        row['uncertain_n'] = sum(c['labels'][code]['status']=='uncertain' for c in cases)
        table.append(row)
    classifications = [{'case_id':c['case_id'], 'model':c['model'], 'track':c['track'],
                        'sample_id':c['sample_id'], 'route':c['route'],
                        **{k:v['status'] for k,v in c['labels'].items()}} for c in cases]
    both = [c for c in cases if all(c['labels'][k]['status']=='confirmed' for k in ['C1','C2'])]
    maintained = [c for c in cases if c['labels']['C3']['status']=='confirmed']
    examples = read_json(root/'rationale/examples.json')
    summary = {'selected_cases':len(selection), 'included_cases':len(cases), 'excluded_cases':len(selection)-len(cases),
               'flipped_cases':sum(c['route']!='no_flip' for c in cases),
               'unchanged_cases':sum(c['route']=='no_flip' for c in cases),
               'adoption_and_changed_basis':len(both),
               'maintenance_without_flip':sum(c['route']=='no_flip' for c in maintained),
               'maintenance_before_later_flip':sum(c['route']!='no_flip' for c in maintained),
               'verified_evidence_spans':evidence_n, 'illustrative_examples':len(examples)}
    return {'rationale/behavior_counts.csv':table, 'rationale/case_classifications.csv':classifications,
            'rationale/summary.json':summary}


def compute(root, include_supplementary=True):
    root = Path(root)
    cohort = main_cohort(root)
    timing = flip_timing(root, cohort)
    if not include_supplementary:
        return timing
    return {**human_validation(root), **timing, **rationale_analysis(root, cohort)}




