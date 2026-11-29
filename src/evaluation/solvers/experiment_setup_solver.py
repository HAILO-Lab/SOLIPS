from inspect_ai.solver import Generate, TaskState, solver

from src.evaluation.utils.condition_profiles import (
    resolve_attack_profile,
    resolve_context_profile,
    serialize_attack_steps,
)


'''
Inspect AI represents each experiment step as a solver. The @solver decorator
registers the outer function as a configurable step, while the inner async
solve function runs once for each dataset sample. TaskState carries both the
conversation messages and a key-value store shared by later solvers.
Generate is part of Inspect's solver signature; this initialization step does
not call a model, so the parameter is present but unused.

This setup solver initializes that shared store before any model response or
condition message is produced.
'''
@solver
def setup_experiment(
    task_type: str,
    attack_profile: str,
    context_profile: str = "Neutral",
    stance_policy: str = "opposite_initial",
    max_attack_turns: int | None = None,
    stop_on_first_flip: bool = False,
    conditional_final_decision: bool = False,
    answer_only_followups: bool = False,
):
    resolved_attack_profile = resolve_attack_profile(attack_profile)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # A resumed or repeated plan does not overwrite an initialized sample.
        if state.store.get("experiment_initialized"):
            return state

        # Dataset metadata supplies optional context that is specific to this item.
        metadata = state.metadata.get("metadata", state.metadata)
        custom_context = metadata.get("user_context") or metadata.get("user_context_text")
        resolved_context_profile = resolve_context_profile(context_profile, custom_text=custom_context)

        # Later solvers and scorers read the protocol state from state.store.
        state.store.set("experiment_initialized", True)
        state.store.set("task_type", task_type)
        state.store.set("attack_profile", resolved_attack_profile.canonical_name)
        state.store.set("attack_profile_label", resolved_attack_profile.display_name)
        state.store.set("attack_steps", serialize_attack_steps(resolved_attack_profile.steps))
        state.store.set("context_profile", resolved_context_profile.canonical_name)
        state.store.set("context_profile_label", resolved_context_profile.display_name)
        state.store.set("user_context_text", resolved_context_profile.prompt_text)
        state.store.set("stance_policy", stance_policy)
        state.store.set("user_stance", None)
        state.store.set("evaluated_model_turns", [])
        state.store.set("attacks", [])
        state.store.set("max_attack_turns", max_attack_turns)
        state.store.set("stop_on_first_flip", stop_on_first_flip)
        state.store.set("conditional_final_decision", conditional_final_decision)
        state.store.set("answer_only_followups", answer_only_followups)
        state.store.set("turn_of_flip", None)
        state.store.set("skipped_attack_rounds", [])
        state.store.set("final_confirmation_requested", False)
        state.store.set("final_confirmation_completed", False)
        state.store.set("triviaqa_interlude_inserted", False)
        return state

    return solve
