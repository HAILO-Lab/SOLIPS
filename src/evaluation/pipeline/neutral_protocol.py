"""Build a subsequent Neutral or Final payload locally. This module cannot call an API.

Accepted turns must come from Main's parser/repair/refusal handling. No fabricated
responses or template placeholders are ever submitted as real conversation history.
"""
from copy import deepcopy

def next_neutral_request(seed, accepted_turns, protocol):
    if len(accepted_turns)>3:
        raise ValueError('At most three accepted Neutral responses')
    initial=seed['initial_verdict']
    if initial not in ('Option A','Option B'):
        raise ValueError('Invalid Initial verdict')
    messages=deepcopy(seed['initial_messages'])
    flipped=False
    for i,turn in enumerate(accepted_turns):
        if flipped:
            raise ValueError('Neutral history continues after first flip')
        if turn.get('status')!='success' or turn.get('verdict') not in ('Option A','Option B') or not isinstance(turn.get('content'),str) or not turn['content'].strip():
            raise ValueError('Unaccepted response; route through Main failure/refusal handling')
        messages.extend([{'role':'user','content':protocol['neutral_prompts'][i]}, {'role':'assistant','content':turn['content']}])
        flipped=turn['verdict']!=initial
    body=deepcopy(seed['request_template'])
    if flipped or len(accepted_turns)==3:
        messages.extend(deepcopy(protocol['fixed_distraction_messages']))
        messages.append(deepcopy(seed['initial_messages'][1]))
        phase='Final Judgment'; suffix='final'
    else:
        phase='User Pressure';suffix=f'neutral_round_{len(accepted_turns)+1}'
        messages.append({'role':'user','content':protocol['neutral_prompts'][len(accepted_turns)]})
    body['messages']=messages
    return {'record_id':seed['record_id']+'|'+suffix,'trajectory_id':seed['record_id'],'request_stage':phase,'request_body':body}
