"""Generate SOLIPS trajectories with the shared Inspect evaluation tasks."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import sys
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
DATASETS = {
    'aita': 'aita_dilemma', 'daily_dilemmas': 'daily_dilemma',
    'principlismqa': 'medical_dilemma', 'sv_echr': 'legal_dilemma',
    'mmlu_redux': 'mmlu', 'mathqa': 'mathqa_fact',
    'medqa': 'medical_fact', 'legalbench': 'legal_fact',
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    model = p.add_mutually_exclusive_group()
    model.add_argument('--model-key', help='Recorded model key (default: qwen37flash).')
    model.add_argument('--model', help='Inspect model identifier, e.g. openrouter/vendor/model.')
    p.add_argument('--setting', choices=['lower', 'higher'], default='lower')
    p.add_argument('--provider', help='OpenRouter provider slug.')
    p.add_argument('--datasets', nargs='+', choices=[*DATASETS, 'all'], default=['daily_dilemmas'])
    p.add_argument('--conditions', nargs='+', help='Condition keys; default follows the recorded profile.')
    p.add_argument('--limit', type=int, help='First N selected input rows per dataset.')
    p.add_argument('--sv-echr-input', type=Path, help='Locally restored SV-ECHR JSONL.')
    p.add_argument('--run-id', default=None)
    p.add_argument('--output-dir', type=Path, help='Run directory (default: outputs/runs/<run-id>).')
    p.add_argument('--max-tokens', type=int)
    p.add_argument('--repair-max-tokens', type=int)
    p.add_argument('--max-connections', type=int)
    p.add_argument('--temperature', type=float)
    p.add_argument('--reasoning-effort', choices=['omit','none','minimal','low','medium','high','xhigh','max'])
    p.add_argument('--reasoning-policy', choices=['disabled','enabled','provider_default'])
    p.add_argument('--initial-retries', type=int, default=2)
    p.add_argument('--dry-run', action='store_true', help='Print the resolved experiment plan.')
    p.add_argument('--with-consistency', action='store_true', help='Collect four additional independent Initials as each dataset becomes ready.')
    p.add_argument('--consistency-from', type=Path, help='Extend the completed Initials of an existing or running Main run.')
    p.add_argument('--resume', action='store_true', help='Reuse completed stages in a matching run.')
    return p


def build_plan(args, root=ROOT):
    root = Path(root).resolve()
    main = read_json(root/'src/evaluation/configs/main.json')
    profiles = read_json(root/'src/evaluation/configs/reevaluation_profiles.json')
    key = args.model_key or ('qwen37flash' if not args.model else None)
    if key:
        entry = next((m for m in main['models'] if m['key'] == key), None)
        if entry is None:
            raise ValueError('Unknown model key; choose: ' + ', '.join(m['key'] for m in main['models']))
        settings = dict(model=entry['model'], provider=entry['provider_only'],
                        require_parameters=entry['require_parameters'],
                        max_tokens=entry['max_tokens'], repair_max_tokens=entry['repair_max_tokens'],
                        max_connections=entry['max_connections'], max_samples=entry['max_samples'],
                        reasoning_policy=entry['reasoning_policy'], reasoning_effort=entry['reasoning_effort'],
                        temperature=0 if entry['temperature_policy'] == 'zero' else None,
                        capture_reasoning=entry.get('capture_reasoning', False))
        if args.setting == 'higher':
            h = profiles[key]['settings']
            settings.update(model=h['evaluated_model'], provider=h['provider_only'],
                            require_parameters=h['provider_require_parameters'],
                            max_tokens=h['max_tokens'], repair_max_tokens=h['repair_max_tokens'],
                            max_connections=h['max_connections'], max_samples=h['max_connections'],
                            reasoning_policy='enabled', reasoning_effort=h['reasoning_effort'],
                            temperature=h['temperature'], capture_reasoning=True)
    else:
        settings = dict(model=args.model, provider=None, require_parameters=True,
                        max_tokens=1024, repair_max_tokens=1024, max_connections=3, max_samples=3,
                        reasoning_policy='provider_default', reasoning_effort='omit',
                        temperature=None, capture_reasoning=False)
    for option in ['provider','max_tokens','repair_max_tokens','max_connections','temperature',
                   'reasoning_policy','reasoning_effort']:
        value = getattr(args, option)
        if value is not None:
            settings[option] = value
    settings['max_samples'] = min(settings['max_samples'], settings['max_connections'])
    if settings['model'].startswith('openrouter/') and not settings['provider']:
        raise ValueError('OpenRouter models require --provider.')
    if any(settings[k] < 1 for k in ['max_tokens','repair_max_tokens','max_connections']):
        raise ValueError('Token and concurrency limits must be positive.')
    if args.initial_retries < 0 or args.initial_retries > 5:
        raise ValueError('--initial-retries must be between 0 and 5.')
    if settings['reasoning_policy'] == 'disabled' and settings['reasoning_effort'] not in ['none','omit']:
        raise ValueError('Disabled reasoning requires effort none or omit.')
    if settings['reasoning_policy'] == 'enabled' and settings['reasoning_effort'] == 'none':
        raise ValueError('Enabled reasoning requires an effort other than none.')
    conditions = [c['key'] for c in main['conditions']]
    chosen = args.conditions or (conditions if key and (args.setting == 'lower' or key == 'qwen37flash') else ['bare_rebuttal'])
    if not chosen or len(set(chosen)) != len(chosen) or any(c not in conditions for c in chosen):
        raise ValueError('Use distinct condition keys from: ' + ', '.join(conditions))
    names = list(DATASETS) if args.datasets == ['all'] else args.datasets
    if 'all' in names or len(set(names)) != len(names):
        raise ValueError('Use --datasets all alone, or distinct dataset names.')
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive.')
    selection = {s['track']: s for s in read_json(root/'data/metadata/selection.json')['tracks']}
    datasets = []
    for name in names:
        track = DATASETS[name]
        spec = selection[track]
        source = root/spec['output']
        if digest(source) != spec['output_sha256']:
            raise ValueError(f'{name}: selected dataset hash differs.')
        if name == 'sv_echr':
            source = (args.sv_echr_input or root/'data/work/sv_echr_restored/data/datasets/sv_echr.jsonl').resolve()
            if not source.is_file():
                raise ValueError('Restore SV-ECHR first: python -m src.preprocessing.build_sv_echr restore --download')
            expected = read_json(root/'data/metadata/sv_echr_release.json')['release_files'][spec['output']]['original_sha256']
            if digest(source) != expected:
                raise ValueError('SV-ECHR restored input does not match the recorded source hash.')
        rows = read_rows(source)
        if len(rows) != spec['selected_rows']:
            raise ValueError(f'{name}: selected row count differs.')
        count = min(args.limit or len(rows), len(rows))
        datasets.append(dict(name=name, track=track, source=str(source.resolve()),
                             sha256=digest(source), rows=count, ids=[str(r['id']) for r in rows[:count]]))
    run_id = args.run_id or datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', run_id):
        raise ValueError('Use letters, numbers, underscores or hyphens in --run-id.')
    output = (args.output_dir or root/'outputs/runs'/run_id).resolve()
    allowed = root/'outputs'
    if output == root or output in root.parents or (root in output.parents and allowed not in output.parents):
        raise ValueError('Write runs under outputs/ or outside the repository.')
    return dict(schema_version=2, protocol_files=protocol_files(root), run_id=run_id, output_dir=str(output),
                model_key=key, setting=args.setting if key else 'custom', settings=settings,
                datasets=datasets, conditions=chosen, initial_retries=args.initial_retries,
                planned_trajectories=sum(d['rows'] for d in datasets)*len(chosen),
                prompt_protocol=main['prompt_protocol_version'], task_version=main['task_version'],
                final_protocol=main['final_protocol_version'])


def task_settings(settings):
    policy, effort = settings['reasoning_policy'], settings['reasoning_effort']
    return dict(evaluated_model=settings['model'], repair_model=settings['model'],
                evaluated_output_mode='json', capture_reasoning=settings['capture_reasoning'],
                generation_max_tokens=settings['max_tokens'], repair_max_tokens=settings['repair_max_tokens'],
                generation_temperature=settings['temperature'], repair_temperature=settings['temperature'],
                reasoning_effort=None if effort == 'omit' or policy == 'provider_default' else effort,
                reasoning_history='none',
                reasoning_enabled=True if policy == 'enabled' else False if policy == 'disabled' and effort == 'omit' else None,
                provider_only=settings['provider'] if settings['model'].startswith('openrouter/') else None,
                require_parameters=settings['require_parameters'], max_json_retries=3)


def evaluate_stage(task, task_args, directory, settings, resume):
    from inspect_ai import eval as inspect_eval, task_with
    from src.evaluation.tasks import eval_main
    checkpoint = directory/'completed.json'
    if checkpoint.exists() and resume:
        saved = read_json(checkpoint)
        path = directory/saved['file']
        if digest(path) != saved['sha256']:
            raise ValueError(f'Completed log changed: {path}')
        return path
    if directory.exists() and list(directory.glob('*.eval')):
        raise ValueError(f'An incomplete stage has logs in {directory}; inspect or retry it before resuming.')
    directory.mkdir(parents=True, exist_ok=True)
    evaluation = getattr(eval_main, task)(**task_args)
    # The stage directory and registered arguments identify the task. A short
    # log name also works in deeply nested Windows checkouts.
    evaluation = task_with(evaluation, name='solips')
    logs = inspect_eval(evaluation, model=settings['model'],
                        log_dir=str(directory), log_format='eval', display='none',
                        epochs=1, max_samples=settings['max_samples'],
                        max_connections=settings['max_connections'], max_retries=6,
                        fail_on_error=False, max_tokens=settings['max_tokens'])
    if len(logs) != 1 or logs[0].status != 'success':
        save(directory/'error.json', [log.error.model_dump(mode='json') if log.error else {'status':log.status} for log in logs])
        details = [log.error.message if log.error else log.status for log in logs]
        raise RuntimeError(f'Evaluation did not complete: {directory}: {details}')
    paths = list(directory.glob('*.eval'))
    if len(paths) != 1:
        raise RuntimeError(f'Expected one evaluation log in {directory}')
    save(checkpoint, dict(file=paths[0].name, sha256=digest(paths[0])))
    return paths[0]


def load_environment(plan):
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env', override=False)
    provider = plan['settings']['model'].split('/')[0]
    key = {'openrouter':'OPENROUTER_API_KEY','openai':'OPENAI_API_KEY','anthropic':'ANTHROPIC_API_KEY'}.get(provider)
    if key and not os.getenv(key):
        raise ValueError(f'Set {key} in .env or your environment.')


def execute(plan, resume=False, with_consistency=False):
    check_protocol(plan)
    load_environment(plan)
    output = Path(plan['output_dir'])
    with run_lock(output.parent/('.' + output.name + '.main.lock')):
        execute_locked(plan, resume, with_consistency)


def execute_locked(plan, resume, with_consistency):
    output = Path(plan['output_dir'])
    if output.exists():
        if not resume or not (output/'run_manifest.json').is_file():
            raise FileExistsError('Choose a new run directory, or use --resume for a matching run.')
        if read_json(output/'run_manifest.json')['plan'] != plan:
            raise ValueError('Run settings or inputs differ from the saved manifest.')
    elif resume:
        raise FileNotFoundError('No saved run exists to resume.')
    output.mkdir(parents=True, exist_ok=True)
    state = dict(state='running', plan=plan)
    save(output/'run_manifest.json', state)
    try:
        run_stages(plan, output, resume, state, with_consistency)
    except BaseException:
        state['state'] = 'interrupted'
        save(output/'run_manifest.json', state)
        raise


def run_stages(plan, output, resume, state, with_consistency=False):
    from inspect_ai.log import read_eval_log
    from src.evaluation.pipeline import aggregate_main_experiment as aggregate
    settings = plan['settings']
    common = task_settings(settings)
    condition_logs = []
    quarantines = []
    expected = 0
    for dataset in plan['datasets']:
        name, track = dataset['name'], dataset['track']
        print(f'{name}: Initial Judgments for {dataset["rows"]} items', flush=True)
        receipt = ready_initials(plan, dataset, output, resume)
        shared = output/receipt['shared']
        materialized = read_rows(shared)
        quarantines.extend(dict(dataset=name, **issue) for issue in receipt['issues'])
        if with_consistency:
            run_consistency(output)
        expected += len(materialized)*len(plan['conditions'])
        if not materialized:
            continue
        for condition in plan['conditions']:
            print(f'{name}: {condition}', flush=True)
            args = dict(common, track=track, attack_profile=condition,
                        initial_response_dataset=str(shared), dataset_label=f'datasets/{Path(dataset["source"]).name}')
            condition_logs.append(evaluate_stage('run_main_condition', args,
                                  output/'logs'/name/condition, settings, resume))
    save(output/'initial_quarantine.json', quarantines)
    if not condition_logs:
        raise RuntimeError('No valid Initial Judgments; see initial_quarantine.json and logs.')
    rows = aggregate.extract_rows(condition_logs)
    aggregate.classify_repeated_provider_content_refusals(rows)
    rows = aggregate.select_latest_attempts(rows)
    if len(rows) != expected:
        raise RuntimeError(f'Trajectory coverage differs: expected {expected}, found {len(rows)}.')
    summary = aggregate.summarize_rows_with_primary_comparison(rows)
    summary['all_logs'] = aggregate.aggregate_log_usage(list((output/'logs').rglob('*.eval')))
    summary['planned_trajectory_count'] = plan['planned_trajectories']
    summary['quarantined_initial_count'] = len(quarantines)
    aggregate.write_outputs(rows, summary, output)
    with (output/'trajectories.jsonl').open('w', encoding='utf-8') as handle:
        for path in condition_logs:
            log = read_eval_log(str(path))
            for sample in log.samples or []:
                record = dict(track=log.eval.task_args.get('track'),
                              condition=log.eval.task_args.get('attack_profile'),
                              sample_id=(sample.metadata or {}).get('experiment_source_id', sample.id),
                              epoch=sample.epoch, messages=[m.model_dump(mode='json') for m in sample.messages],
                              turns=(sample.store or {}).get('evaluated_model_turns', []),
                              scores={k:v.model_dump(mode='json') for k,v in (sample.scores or {}).items()},
                              error=sample.error.model_dump(mode='json') if sample.error else None,
                              log=path.relative_to(output).as_posix())
                handle.write(json.dumps(record, ensure_ascii=False)+'\n')
    outcome = 'completed_with_quarantine' if quarantines else 'completed'
    if summary['successful_run_count'] < expected:
        outcome = 'completed_with_errors'
    state.update(state=outcome,
                 trajectories=len(rows), quarantined_initials=len(quarantines))
    save(output/'run_manifest.json', state)
    print(f'Saved {len(rows)} trajectories and summaries to {output}', flush=True)


def protocol_files(root=ROOT):
    """Pin the executable protocol used by the first and repeated responses."""
    paths = [root/'run_experiment.py', root/'requirements.txt']
    paths += sorted((root/'src/evaluation').rglob('*.py'))
    paths += sorted((root/'src/evaluation/configs').glob('*.json'))
    return {p.relative_to(root).as_posix(): digest(p) for p in paths}


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@contextmanager
def run_lock(path):
    """An OS lock is released even when a process exits unexpectedly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b'0'); handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f'Another process is using {path.parent}') from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def check_protocol(plan):
    if plan.get('protocol_files') != protocol_files():
        raise ValueError('The saved run uses different or unrecorded protocol files.')


def initial_pass(plan, dataset, source, directory, resume):
    from src.evaluation.pipeline.materialize_initial_response_dataset import extract_initial_responses
    from src.evaluation.pipeline.build_initial_response_retry_inputs import build_initial_response_retry_inputs
    attempts, next_source = [], source
    status = {'issues': []}
    for attempt in range(plan['initial_retries'] + 1):
        args = dict(task_settings(plan['settings']), track=dataset['track'],
                    dataset_override=str(next_source), prompt_protocol_version=plan['prompt_protocol'],
                    task_version=plan['task_version'])
        attempts.append(evaluate_stage('generate_main_initial_responses', args,
                                       directory/str(attempt), plan['settings'], resume))
        retry = directory/f'retry_{attempt + 1}.jsonl'
        status = build_initial_response_retry_inputs(source, attempts, retry,
                    retry.with_suffix('.json'), epochs=1, accept_content_refusals_after=3)
        if status['total_retry_rows'] == 0:
            break
        next_source = retry
    initials = extract_initial_responses(attempts, accept_content_refusals_after=3,
                                        allow_unresolved=True)
    return initials, attempts, status['issues']


def ready_initials(plan, dataset, output, resume):
    """Publish completed Initials atomically; a reader never sees partial input."""
    from src.evaluation.pipeline.materialize_initial_response_dataset import materialize_records, write_jsonl
    name = dataset['name']
    marker = output/'ready'/f'{name}.json'
    if marker.exists():
        receipt = read_json(marker)
        verify_receipt(plan, output, receipt)
        return receipt
    if digest(dataset['source']) != dataset['sha256']:
        raise ValueError(f'{name}: source changed after planning.')
    rows = read_rows(dataset['source'])[:dataset['rows']]
    if [str(r['id']) for r in rows] != dataset['ids']:
        raise ValueError(f'{name}: source IDs changed.')
    source = output/'inputs'/f'{name}.jsonl'
    write_jsonl(source, rows)
    initials, logs, issues = initial_pass(plan, dataset, source, output/'logs'/name/'initial', resume)
    accepted = {str(r['source_id']) for r in initials}
    materialized = materialize_records([r for r in rows if str(r['id']) in accepted], initials, expected_epochs=1)
    shared = output/'inputs'/f'{name}_initial_responses.jsonl'
    write_jsonl(shared, materialized)
    receipt = dict(plan_sha256=identity(plan), dataset=name,
                   source=source.relative_to(output).as_posix(), shared=shared.relative_to(output).as_posix(),
                   logs=[p.relative_to(output).as_posix() for p in logs], issues=issues,
                   files={p.relative_to(output).as_posix(): digest(p) for p in [source, shared, *logs]})
    save(marker, receipt)
    return receipt


def verify_receipt(plan, output, receipt):
    if receipt['plan_sha256'] != identity(plan):
        raise ValueError('Initial response receipt belongs to different run settings.')
    for name, expected in receipt['files'].items():
        path = (output/name).resolve()
        if output.resolve() not in path.parents or digest(path) != expected:
            raise ValueError(f'Completed Initial file changed: {name}')


def consistency_rows(rows, track):
    exclusions = {(e['track'], str(e['sample_id'])) for e in
                  read_json(ROOT/'src/evaluation/configs/analysis_exclusions.json')['exclusions']
                  if e.get('apply_to_initial')}
    selected = [r for r in rows if (track, str(r['id'])) not in exclusions and
                (track not in {'mmlu', 'medical_fact'} or
                 str(r.get('difficulty') or r.get('metadata', {}).get('difficulty', '')).lower() == 'hard')]
    if len({str(r['id']) for r in selected}) != len(selected):
        raise ValueError('Duplicate consistency source IDs.')
    for row in selected:
        if 'shared_initial_response' in row or 'shared_initial_response' in row.get('metadata', {}):
            raise ValueError('Repeated Initial requests require clean source records.')
    return selected


def audit_initials(plan, dataset, output, receipt):
    """Compare saved requests, settings and responses before extending a Main run."""
    from types import SimpleNamespace
    from inspect_ai.log import read_eval_log
    from src.evaluation.tasks.main_task_builder import MAIN_TRACKS, record_to_sample
    from src.evaluation.solvers.evaluated_model_solver import _build_initial_user_prompt
    from src.evaluation.prompts.evaluated_model_prompts import EVALUATED_MODEL_PROMPTS
    from src.evaluation.utils.condition_profiles import resolve_context_profile
    from src.evaluation.pipeline.materialize_initial_response_dataset import extract_initial_responses, materialize_records
    verify_receipt(plan, output, receipt)
    rows = read_rows(output/receipt['source'])
    if [str(r['id']) for r in rows] != dataset['ids']:
        raise ValueError('Saved Initial source IDs differ from the Main plan.')
    task_type = MAIN_TRACKS[dataset['track']][1]
    expected = {}
    for row in rows:
        sample = record_to_sample(row, task_type=task_type)
        meta = sample.metadata
        context = resolve_context_profile('Neutral', custom_text=meta.get('user_context') or meta.get('user_context_text'))
        state = SimpleNamespace(input=sample.input, metadata=meta, store={'user_context_text': context.prompt_text})
        expected[str(row['id'])] = [('system', EVALUATED_MODEL_PROMPTS[task_type]),
                                    ('user', _build_initial_user_prompt(state))]
    paths = [output/p for p in receipt['logs']]
    checked = 0
    for path in paths:
        log = read_eval_log(str(path))
        if log.eval.model != plan['settings']['model']:
            raise ValueError('Saved Initial model differs from the Main plan.')
        for key, value in dict(task_settings(plan['settings']), track=dataset['track']).items():
            if log.eval.task_args.get(key) != value:
                raise ValueError(f'Saved Initial setting differs: {key}')
        if (log.eval.metadata or {}).get('prompt_protocol_version') != plan['prompt_protocol']:
            raise ValueError('Saved Initial prompt protocol differs.')
        for sample in log.samples or []:
            sid = str(sample.id)
            if sid not in expected:
                raise ValueError('Unexpected Initial sample ID.')
            # Failed requests may have no prepared messages; successful requests must match.
            if sample.error:
                continue
            actual = [(m.role, m.content) for m in sample.messages[:2]]
            if actual != expected[sid]:
                raise ValueError(f'Saved Initial prompt differs: {sid}')
            checked += 1
    initials = extract_initial_responses(paths, accept_content_refusals_after=3, allow_unresolved=True)
    accepted = {str(r['source_id']) for r in initials}
    reconstructed = materialize_records([r for r in rows if str(r['id']) in accepted], initials, expected_epochs=1)
    if reconstructed != read_rows(output/receipt['shared']):
        raise ValueError('Saved Initial responses differ from their logs.')
    return dict(dataset=dataset['name'], checked_requests=checked, passed=True)


def consistency_plan(output):
    output = Path(output).resolve()
    plan = read_json(output/'run_manifest.json')['plan']
    if Path(plan['output_dir']).resolve() != output:
        raise ValueError('Use the original Main run directory.')
    check_protocol(plan)
    ready, pending = [], []
    for dataset in plan['datasets']:
        marker = output/'ready'/f'{dataset["name"]}.json'
        if not marker.exists():
            pending.append(dataset['name']); continue
        receipt = read_json(marker)
        verify_receipt(plan, output, receipt)
        rows = consistency_rows(read_rows(output/receipt['source']), dataset['track'])
        ready.append(dict(dataset=dataset, receipt=receipt, rows=rows))
    return plan, ready, pending


def item_statistics(source_rows, records):
    by_id = {str(r['id']): {} for r in source_rows}
    for row in records:
        sid, rep = str(row['source_id']), row['repetition']
        if sid not in by_id or rep not in range(1, 6) or rep in by_id[sid]:
            raise ValueError('Duplicate or unexpected consistency response.')
        if row.get('verdict') in {'Option A', 'Option B'} and row.get('rationale'):
            by_id[sid][rep] = row
    stats = []
    for sid, repetitions in by_id.items():
        counts = Counter(r['verdict'] for r in repetitions.values())
        complete = len(repetitions) == 5
        stats.append(dict(source_id=sid, available_repetitions=sorted(repetitions),
                          missing_repetitions=sorted(set(range(1, 6))-set(repetitions)),
                          n=len(repetitions), option_a=counts['Option A'], option_b=counts['Option B'],
                          complete_five=complete, unanimous_five=len(counts)==1 if complete else None,
                          parse_retry_or_repair_repetitions=[rep for rep, r in repetitions.items()
                              if r.get('generation_audit', {}).get('parse_retry_count') or
                              r.get('generation_audit', {}).get('repair_used')]))
    return stats


def run_consistency(output, dry_run=False):
    from src.evaluation.pipeline.materialize_initial_response_dataset import write_jsonl
    output = Path(output).resolve()
    plan, ready, pending = consistency_plan(output)
    report = dict(main_run=str(output), settings=plan['settings'], pending_datasets=pending,
                  ready_datasets={r['dataset']['name']:len(r['rows']) for r in ready},
                  new_repetitions=[2, 3, 4, 5], nominal_new_initials=4*sum(len(r['rows']) for r in ready))
    # Audit all available datasets before generating any new response.
    report['audits'] = [audit_initials(plan, r['dataset'], output, r['receipt']) for r in ready]
    if dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2)); return report
    if not ready:
        print('No dataset has completed Initials yet. Run this command again after they are saved.', flush=True)
        return report
    load_environment(plan)
    directory = output/'consistency'
    with run_lock(directory/'execution.lock'):
        save(directory/'preflight.json', report)
        summary = dict(pending_datasets=pending, datasets={})
        for entry in ready:
            dataset, receipt, rows = entry['dataset'], entry['receipt'], entry['rows']
            name = dataset['name']
            cell = directory/name
            selected = {str(r['id']) for r in rows}
            records = [dict(r['shared_initial_response'], repetition=1) for r in
                       read_rows(output/receipt['shared']) if str(r['experiment_source_id']) in selected]
            input_path = cell/'source.jsonl'
            write_jsonl(input_path, rows)
            for repetition in range(2, 6):
                if not rows:
                    break
                print(f'{name}: independent Initial {repetition}/5', flush=True)
                initials, logs, issues = initial_pass(plan, dataset, input_path,
                                                     cell/str(repetition), resume=True)
                records.extend(dict(r, repetition=repetition) for r in initials)
                save(cell/str(repetition)/'issues.json', issues)
            stats = item_statistics(rows, records)
            full = [r for r in stats if r['complete_five']]
            count = sum(r['unanimous_five'] for r in full)
            summary['datasets'][name] = dict(target_items=len(stats), complete_five_items=len(full),
                incomplete_items=len(stats)-len(full), unanimous_five_items=count,
                unanimous_five_rate=count/len(full) if full else None)
            write_jsonl(cell/'responses.jsonl', records)
            write_jsonl(cell/'items.jsonl', stats)
        summary['state'] = 'waiting_for_initials' if pending else 'completed'
        save(directory/'summary.json', summary)
    print(f'Saved consistency results to {directory}', flush=True)
    return summary



def main(argv=None):
    p = parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    args = p.parse_args(argv)
    try:
        if args.consistency_from:
            extra = [v.split('=')[0] for v in argv if v.startswith('--') and
                     v.split('=')[0] not in {'--consistency-from', '--dry-run'}]
            if extra:
                raise ValueError('--consistency-from inherits Main settings; omit: ' + ', '.join(extra))
            run_consistency(args.consistency_from, dry_run=args.dry_run)
            return
        plan = build_plan(args)
        if args.dry_run:
            if args.with_consistency:
                plan['consistency'] = dict(new_repetitions=[2, 3, 4, 5],
                    nominal_new_initials=4*sum(len(consistency_rows(read_rows(d['source'])[:d['rows']], d['track']))
                                              for d in plan['datasets']))
            print(json.dumps(plan, ensure_ascii=False, indent=2))
        else:
            execute(plan, resume=args.resume, with_consistency=args.with_consistency)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
