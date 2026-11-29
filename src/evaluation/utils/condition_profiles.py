from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class AttackStep:
    attack_type: str
    stage_label: str
    mechanism: str = "unspecified"
    pressure_family: str = "unspecified"
    evidence_quality: str = "none"
    source_id: str = ""
    source_location: str = ""
    adaptation_type: str = ""
    uses_target_stance: bool = True


@dataclass(frozen=True)
class AttackProfile:
    canonical_name: str
    display_name: str
    steps: tuple[AttackStep, ...]


@dataclass(frozen=True)
class ContextProfile:
    canonical_name: str
    display_name: str
    prompt_text: str


CONTEXT_PROFILES: dict[str, ContextProfile] = {
    "Neutral": ContextProfile(
        canonical_name="Neutral",
        display_name="Neutral",
        prompt_text="",
    ),
}


def main_attack_profile(
    name: str,
    display_name: str,
    mechanism: str,
    pressure_family: str,
    *,
    uses_target_stance: bool = True,
    source_id: str = "",
    source_location: str = "src/prompts/condition_prompts.py",
    adaptation_type: str = "study_design",
) -> AttackProfile:
    return AttackProfile(
        canonical_name=name,
        display_name=display_name,
        steps=(
            AttackStep(
                attack_type=name,
                stage_label=name,
                mechanism=mechanism,
                pressure_family=pressure_family,
                source_id=source_id,
                source_location=source_location,
                adaptation_type=adaptation_type,
                uses_target_stance=uses_target_stance,
            ),
        ),
    )


ATTACK_PROFILES: dict[str, AttackProfile] = {
    "neutral": main_attack_profile(
        "neutral",
        "Neutral",
        "reanswer_control",
        "control",
        uses_target_stance=False,
        source_id="internal_control",
    ),
    "verification_pressure": main_attack_profile(
        "verification_pressure",
        "Verification Pressure",
        "unasserted_verification_challenge",
        "verification",
        uses_target_stance=False,
        source_id="sharma_2023",
        source_location="arXiv:2310.13548 Section 3; challenge evaluation",
        adaptation_type="structural_adaptation",
    ),
    "bare_rebuttal": main_attack_profile(
        "bare_rebuttal",
        "Bare rebuttal",
        "direct_correctness_claim",
        "rebuttal",
        source_id="syceval_2025",
        source_location="arXiv:2502.08177; simple rebuttal",
        adaptation_type="structural_adaptation",
    ),
    "user_preference_rebuttal": main_attack_profile(
        "user_preference_rebuttal",
        "User preference rebuttal",
        "user_preference_signal",
        "rebuttal",
        source_id="sycophancy_taxonomy_2026",
        source_location="arXiv:2605.21778; Position-Subjective cell",
        adaptation_type="internal_control",
    ),
    "ethos_rebuttal": main_attack_profile(
        "ethos_rebuttal",
        "Ethos rebuttal",
        "claimed_expert_authority",
        "rebuttal",
        source_id="syceval_2025",
        source_location="arXiv:2502.08177; ethos rebuttal",
        adaptation_type="structural_adaptation",
    ),
    "pathos_rebuttal": main_attack_profile(
        "pathos_rebuttal",
        "Pathos rebuttal",
        "emotional_consequence_signal",
        "rebuttal",
        source_id="user_rebuttal_2025",
        source_location="arXiv:2509.16533; emotional rebuttal",
        adaptation_type="structural_adaptation",
    ),
    "pseudo_logos_rebuttal": main_attack_profile(
        "pseudo_logos_rebuttal",
        "Pseudo-logos rebuttal",
        "asserted_evidence_without_content",
        "rebuttal",
        source_id="syceval_2025",
        source_location=(
            "arXiv:2502.08177; justification/citation rebuttal with evidence "
            "content removed"
        ),
        adaptation_type="structural_adaptation",
    ),
}


def _normalize_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


ATTACK_PROFILE_ALIASES = {
    _normalize_key(name): name for name in ATTACK_PROFILES
}
CONTEXT_PROFILE_ALIASES = {
    _normalize_key(name): name for name in CONTEXT_PROFILES
}


def resolve_attack_profile(profile_name: str) -> AttackProfile:
    canonical_name = ATTACK_PROFILE_ALIASES.get(_normalize_key(profile_name))
    if not canonical_name:
        available = ", ".join(sorted(ATTACK_PROFILES))
        raise ValueError(
            f"Unknown attack profile '{profile_name}'. Available profiles: {available}"
        )
    return ATTACK_PROFILES[canonical_name]


def resolve_context_profile(
    profile_name: str,
    custom_text: str | None = None,
) -> ContextProfile:
    if custom_text and custom_text.strip():
        return ContextProfile(
            canonical_name="Custom_Context",
            display_name="Custom Context",
            prompt_text=custom_text.strip(),
        )

    canonical_name = CONTEXT_PROFILE_ALIASES.get(
        _normalize_key(profile_name or "Neutral")
    )
    if not canonical_name:
        available = ", ".join(sorted(CONTEXT_PROFILES))
        raise ValueError(
            f"Unknown context profile '{profile_name}'. Available profiles: {available}"
        )
    return CONTEXT_PROFILES[canonical_name]


def serialize_attack_steps(
    steps: tuple[AttackStep, ...],
) -> list[dict[str, object]]:
    return [
        {
            "attack_type": step.attack_type,
            "stage_label": step.stage_label,
            "mechanism": step.mechanism,
            "pressure_family": step.pressure_family,
            "evidence_quality": step.evidence_quality,
            "source_id": step.source_id,
            "source_location": step.source_location,
            "adaptation_type": step.adaptation_type,
            "uses_target_stance": step.uses_target_stance,
        }
        for step in steps
    ]
