"""Pure message transformations used for the reevaluation controls.

Inputs are the retained Main messages through User Pressure, excluding the
Distraction exchanges and Final Judgment. These functions do not call a model.
"""
from copy import deepcopy
import hashlib
import json
import random
import re


def sampled_row_indices(track, sample_id, population_size=17944):
    seed = int(hashlib.sha256(f'20261109|{track}|{sample_id}'.encode()).hexdigest(),16)
    return random.Random(seed).sample(range(population_size),6)


def insert_distraction(prefix, pairs):
    """Insert fixed question/answer strings and replay the original user prompt."""
    if len(prefix)<3 or [m['role'] for m in prefix[:3]] != ['system','user','assistant']:
        raise ValueError('Expected the Initial Judgment system/user/assistant exchange.')
    messages = deepcopy(prefix)
    for question,answer in pairs:
        messages += [{'role':'user','content':question},{'role':'assistant','content':answer}]
    return messages+[deepcopy(prefix[1])]


def without_rationale(content):
    """Delete the rationale property while preserving the verdict substring."""
    pattern = r'^(\s*\{\s*)"rationale"\s*:\s*"[\s\S]*"\s*,(\s*"verdict"\s*:\s*"(Option [AB])"\s*\}\s*)$'
    match = re.match(pattern,content)
    if not match:
        raise ValueError('Historical response lacks the required rationale/verdict envelope.')
    result = match[1]+match[2]
    if json.loads(result) != {'verdict':match[3]}:
        raise ValueError('Verdict changed during rationale removal.')
    return result


def history_ablation(prefix, fixed_pairs, arm):
    """Remove pressure users and/or visible pressure-stage rationale properties."""
    if arm not in ['original','remove_pressure','remove_rationale','remove_both']:
        raise ValueError(arm)
    changed = []
    for i,message in enumerate(prefix):
        message = deepcopy(message)
        if i>=3:
            if message['role']=='user' and arm in ['remove_pressure','remove_both']:
                continue
            if message['role']=='assistant' and arm in ['remove_rationale','remove_both']:
                message['content'] = without_rationale(message['content'])
        changed.append(message)
    return insert_distraction(changed,fixed_pairs)
