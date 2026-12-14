"""Canonical Robot + Ego atomic skill vocabulary, synonym merges, spatial relations, and episode validator.

Matches the project-wide `pipeline/vocab.py` & `pipeline/skill_defs.py` specification:
  - Robot v1 core (17 skills)
  - Robot v2 native extension (7 skills)
  - Ego v3 compact extension (9 skills; `tie -> wrap`, `break -> pull`)
  - Total Ego v3 vocabulary: 33 atomic skills
  - Spatial relations (`RELATIONS`): 11 canonical slots for `place`
  - Enforces X-Anything-Hand (`g1d_wuji_hand2_1_with_glove`) no-tactile & Depth + 2D BBox contract.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

VOCAB_PROFILE_EGO_V3 = "ego_v3_33"
ROBOT_MODEL_WUJI21_GLOVE = "g1d_wuji_hand2_1_with_glove"

ROBOT_V1_SKILLS: tuple[str, ...] = (
    "pick",
    "place",
    "push",
    "pull",
    "open",
    "close",
    "insert",
    "pour",
    "wipe",
    "press",
    "turn",
    "turn_on",
    "turn_off",
    "shake",
    "stir",
    "handover",
    "fold",
)

ROBOT_V2_SKILLS: tuple[str, ...] = (
    "hold",
    "scoop",
    "unfold",
    "flatten",
    "cut",
    "sweep",
    "scan",
)

EGO_V3_EXTRA_SKILLS: tuple[str, ...] = (
    "flip",
    "wash",
    "squeeze",
    "peel",
    "spread",
    "wrap",
    "sew",
    "throw",
    "write",
)

EGO_V3_SKILLS: frozenset[str] = frozenset(ROBOT_V1_SKILLS + ROBOT_V2_SKILLS + EGO_V3_EXTRA_SKILLS)

# Phase 1 (P0) 12 core visual-closed-loop skills for g1d_wuji_hand2_1_with_glove
P0_WUJI_SKILLS: tuple[str, ...] = (
    "pick",
    "place",
    "insert",
    "handover",
    "open",
    "close",
    "push",
    "pull",
    "press",
    "turn_on",
    "turn_off",
    "turn",
)

# Canonical 11 spatial relations for `place` (`{relation}` slot)
RELATIONS: tuple[str, ...] = (
    "in",
    "on",
    "into",
    "onto",
    "next to",
    "left of",
    "right of",
    "in front of",
    "behind",
    "under",
    "inside",
)
RELATIONS_SET: frozenset[str] = frozenset(RELATIONS)

# Synonym merge rules (Ego general + EgoDex production + Ego v3 collapses)
SYNONYM_MERGES: dict[str, str] = {
    "tear": "pull",
    "strike": "press",
    "position": "place",
    "tilt": "turn",
    "flick": "push",
    "dip": "scoop",
    "thread": "insert",
    "bin": "place",
    "weave": "sew",
    "paint": "spread",
    "knead": "squeeze",
    "draw": "write",
    "break": "pull",
    "tie": "wrap",
    "pass": "handover",
    "rotate": "turn",
    "smoothen": "flatten",
    "shift": "push",
}

CANONICAL_TEMPLATES: dict[str, str] = {
    "pick": "pick up the {object}",
    "place": "place the {object} {relation} the {target}",
    "push": "push the {object}",
    "pull": "pull the {object}",
    "open": "open the {object}",
    "close": "close the {object}",
    "insert": "insert the {object} into the {target}",
    "pour": "pour from the {object} into the {target}",
    "wipe": "wipe the {target} with the {object}",
    "press": "press the {object}",
    "turn": "turn the {object}",
    "turn_on": "turn on the {object}",
    "turn_off": "turn off the {object}",
    "shake": "shake the {object}",
    "stir": "stir the {target} with the {object}",
    "handover": "hand the {object} over to the other hand",
    "fold": "fold the {object}",
    "hold": "hold the {object}",
    "scoop": "scoop from the {target} with the {object}",
    "unfold": "unfold the {object}",
    "flatten": "flatten the {object}",
    "cut": "cut the {target} with the {object}",
    "sweep": "sweep the {target} with the {object}",
    "scan": "scan the {target} with the {object}",
    "flip": "flip the {object}",
    "wash": "wash the {object}",
    "squeeze": "squeeze the {object}",
    "peel": "peel the {object}",
    "spread": "spread the {object} on the {target}",
    "wrap": "wrap the {object}",
    "sew": "sew the {object}",
    "throw": "throw the {object}",
    "write": "write on the {target} with the {object}",
}

SKILLS_REQUIRING_TARGET: frozenset[str] = frozenset(k for k, tmpl in CANONICAL_TEMPLATES.items() if "{target}" in tmpl)


def normalize_skill(raw_skill: str) -> str:
    """Normalize a raw skill string via `SYNONYM_MERGES` and validate against `EGO_V3_SKILLS`."""
    s = str(raw_skill).strip().lower().replace("-", "_").replace(" ", "_")
    s = SYNONYM_MERGES.get(s, s)
    if s not in EGO_V3_SKILLS:
        raise ValueError(f"Skill {raw_skill!r} (normalized={s!r}) is not in EGO_V3_SKILLS (33 canonical skills)")
    return s


def format_canonical_text(
    skill: str,
    obj: str,
    *,
    target: str | None = None,
    relation: str | None = None,
) -> str:
    """Format canonical English instruction text for an atomic skill."""
    norm = normalize_skill(skill)
    obj_clean = str(obj).strip()
    if not obj_clean:
        raise ValueError(f"Skill {norm!r} requires a non-empty object name")
    tmpl = CANONICAL_TEMPLATES[norm]
    if "{target}" in tmpl:
        tgt_clean = str(target or "").strip()
        if not tgt_clean:
            raise ValueError(f"Skill {norm!r} requires a non-empty target name")
        if "{relation}" in tmpl:
            rel_clean = str(relation or "on").strip().lower()
            if rel_clean not in RELATIONS_SET:
                raise ValueError(f"Relation {rel_clean!r} is not in canonical RELATIONS {RELATIONS}")
            return tmpl.format(object=obj_clean, relation=rel_clean, target=tgt_clean)
        return tmpl.format(object=obj_clean, target=tgt_clean)
    return tmpl.format(object=obj_clean)


def build_skill_segment(
    segment_idx: int,
    skill: str,
    obj: str,
    *,
    start_frame: int,
    end_frame: int,
    active_hand: str,
    primitive: str,
    target: str | None = None,
    relation: str | None = None,
) -> dict[str, Any]:
    """Construct a validated frame-level skill segment record for sidecar / LeRobot metadata."""
    norm = normalize_skill(skill)
    if active_hand not in ("left", "right", "both"):
        raise ValueError(f"Invalid active_hand={active_hand!r}; expected 'left', 'right', or 'both'")
    sf, ef = int(start_frame), int(end_frame)
    if sf < 0 or ef < sf:
        raise ValueError(f"Invalid frame span [{sf}, {ef}] for segment {segment_idx}")
    rel_out: str | None = None
    if norm == "place":
        rel_out = str(relation or "on").strip().lower()
        if rel_out not in RELATIONS_SET:
            raise ValueError(f"Invalid place relation={rel_out!r}")
    elif norm == "insert":
        rel_out = "into"
    canonical = format_canonical_text(norm, obj, target=target, relation=rel_out)
    return {
        "segment_idx": int(segment_idx),
        "skill": norm,
        "object": str(obj).strip(),
        "target": str(target).strip() if target else None,
        "relation": rel_out,
        "canonical_text": canonical,
        "active_hand": active_hand,
        "primitive": str(primitive).strip(),
        "start_frame": sf,
        "end_frame": ef,
    }


def validate_episode_skill_metadata(meta: Mapping[str, Any]) -> list[str]:
    """Validate an episode's X-Anything-Hand skill & no-tactile metadata; returns list of error strings (empty = OK)."""
    errors: list[str] = []
    if meta.get("tactile_enabled") is not False:
        errors.append(
            f"tactile_enabled must be False for tactile-free Wuji Hand 2.1, got {meta.get('tactile_enabled')!r}"
        )
    if meta.get("vocab_profile") != VOCAB_PROFILE_EGO_V3:
        errors.append(f"vocab_profile must be {VOCAB_PROFILE_EGO_V3!r}, got {meta.get('vocab_profile')!r}")
    aux = meta.get("aux_supervision")
    if isinstance(aux, Sequence) and not isinstance(aux, str | bytes):
        if any("affordance" in str(x).lower() for x in aux):
            errors.append(f"aux_supervision must not include 2D affordance before unified spec: {aux!r}")
        if any("tactile" in str(x).lower() for x in aux):
            errors.append(f"aux_supervision must not include tactile for tactile-free Wuji: {aux!r}")

    segs = meta.get("skill_segments")
    if not isinstance(segs, Sequence) or len(segs) == 0:
        errors.append("skill_segments must be a non-empty list")
        return errors

    prev_end = -1
    for i, seg in enumerate(segs):
        if not isinstance(seg, Mapping):
            errors.append(f"segment[{i}] is not a mapping")
            continue
        raw_s = seg.get("skill")
        if raw_s not in EGO_V3_SKILLS:
            errors.append(f"segment[{i}] skill={raw_s!r} not in canonical EGO_V3_SKILLS")
            continue
        if raw_s in SKILLS_REQUIRING_TARGET and not seg.get("target"):
            errors.append(f"segment[{i}] skill={raw_s!r} missing required target")
        rel = seg.get("relation")
        if raw_s == "place" and rel not in RELATIONS_SET:
            errors.append(f"segment[{i}] place relation={rel!r} not in RELATIONS")
        sf = int(seg.get("start_frame", -1))
        ef = int(seg.get("end_frame", -1))
        if sf < 0 or ef < sf:
            errors.append(f"segment[{i}] invalid frame span [{sf}, {ef}]")
        if sf < prev_end:
            errors.append(f"segment[{i}] start_frame={sf} overlaps previous end_frame={prev_end}")
        prev_end = ef
        try:
            expected_txt = format_canonical_text(
                str(raw_s), str(seg.get("object") or ""), target=seg.get("target"), relation=rel
            )
            if seg.get("canonical_text") != expected_txt:
                errors.append(f"segment[{i}] canonical_text={seg.get('canonical_text')!r} != expected {expected_txt!r}")
        except ValueError as exc:
            errors.append(f"segment[{i}] canonical_text error: {exc}")
    return errors
