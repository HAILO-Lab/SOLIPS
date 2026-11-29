"""Shared paths and population checks for the public figure notebooks."""
from pathlib import Path


def prepare_paths(root, results_dir, output_dir):
    root = Path(root).resolve()
    results_dir, output_dir = Path(results_dir).resolve(), Path(output_dir).resolve()
    if root == output_dir or (root in output_dir.parents and root/'outputs' not in output_dir.parents):
        raise ValueError('Write figures under outputs/ or outside the repository.')
    if results_dir == output_dir or results_dir in output_dir.parents or output_dir in results_dir.parents:
        raise ValueError('Figure outputs must be separate from result inputs.')
    for name in ['reasoning_comparisons.csv', 'turn_of_flip.csv', 'reasoning_tokens.csv']:
        if not (results_dir/'main'/name).is_file():
            raise FileNotFoundError(results_dir/'main'/name)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir/'appendix').mkdir(exist_ok=True)
    return results_dir, output_dir


def validate_inputs(results_dir):
    import pandas as pd
    frame = pd.read_csv(Path(results_dir)/'main/reasoning_comparisons.csv')
    medical = frame[frame.track.eq('medical_dilemma')]
    if medical.empty or not medical.n.between(1,147).all():
        raise ValueError('Figures require the 147-item PrinciplismQA analysis.')
    q = medical[medical.model.eq('Qwen 3.7 Flash') & medical.condition.eq('bare_rebuttal')
                & medical.metric.eq('final_flip') & ~medical.same_initial]
    if len(q) != 1 or int(q.iloc[0].n) != 147 or f'{q.iloc[0].delta_pp:.1f}' != '2.0':
        raise ValueError('Qwen paired-setting result does not match the 147-item release.')


FIGURES = [
    'Figure2.pdf',
    'appendix/reasoning_bare_comparison.pdf',
    'appendix/qwen_reasoning_condition_differences.pdf',
    'appendix/qwen_high_turn_of_flip.pdf',
    'appendix/supplementary_reasoning_tokens_user_pressure.pdf',
]
