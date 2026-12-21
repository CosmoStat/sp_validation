"""A decision the universes set differently reaches every recipe that declares it.

A recipe follows its universe only through ``{decisions.<id>}``: ASTRA gives a
recipe no other view of the universe. So when the universes of ``astra.yaml``
select different options of a decision, each output that declares the
decision must pass it in its command; otherwise the universes build the same
product and the record says otherwise (universe v2_0_0 built the v2.0.1
calibrated sample while ``catalogue.psf_ccd_cut`` was read by nothing).
"""

from pathlib import Path

import pytest
import yaml

from sp_validation import astra_options

REPO = Path(__file__).resolve().parents[3]

#: Decisions whose differing options a rebuild does not follow, and why.
RECORDED_ONLY = {
    "fiducial_cosmology": "v2.0.0 set the feedback per consumer; a rebuild reads "
    "config/analysis_cosmology.json throughout (the option's own description)",
    "overlap_cut": "v2.1.0-rc.2 uses ShapePipe's PRIMARY column automatically "
    "when present in the snapshot; v2.0.0/v2.0.1 fall back to snapshot_tiles",
    "selection_cuts": "v2.1.0-rc.2's 0.4 < T/T_PSF < 9 selection lands via the "
    "v2.1.0 mask config overlay; v2.0.x recipes pin mask_v2.0.yaml",
    "response_estimator": "R_joint default selection is implemented on PR #550 "
    "(feat/rjoint-calibration) and not yet wired into edge's sample.pipeline CLI",
}
#: Outputs whose recipe cannot follow its universe yet, and why.
NOT_YET = {
    "catalog.psf_systematics.leakage_fit_inputs": "its recipe asks the workflow "
    "for cosmo_val/leakage_fit_inputs.npz, which no rule makes yet",
}


def specs():
    """``{spec path: key prefix}`` of every analysis below the top spec: the
    prefix its decisions carry in a universe (``catalog.catalogue.``)."""
    top = (REPO / "astra.yaml").resolve()
    prefix, todo = {top: ""}, [top]
    while todo:
        spec = todo.pop()
        for alias, analysis in (
            yaml.safe_load(spec.read_text()).get("analyses") or {}
        ).items():
            if "path" not in analysis:
                continue
            child = (spec.parent / analysis["path"] / "astra.yaml").resolve()
            if child.parent.is_relative_to(spec.parent) and child not in prefix:
                prefix[child] = f"{prefix[spec]}{alias}."
                todo.append(child)
    return prefix


PREFIX = specs()


def key(spec, ref):
    """The universe key of decision reference ``ref`` made in ``spec``."""
    head, _, rest = ref.partition(".")
    aliases = yaml.safe_load(spec.read_text()).get("analyses") or {}
    if rest and "path" in aliases.get(head, {}):
        return key((spec.parent / aliases[head]["path"] / "astra.yaml").resolve(), rest)
    return PREFIX[spec] + ref


def unfollowed():
    """``(output, decision, options)`` of every declared decision the
    universes set differently and the output's recipe does not pass."""
    universes = yaml.safe_load((REPO / "astra.yaml").read_text())["universes"]
    chosen = {u: astra_options.decisions(universes, u) for u in universes}
    for spec, prefix in PREFIX.items():
        outputs = yaml.safe_load(spec.read_text()).get("outputs") or {}
        for name, output in outputs.items():
            command = (output.get("recipe") or {}).get("command", "")
            for ref in output.get("decisions") or []:
                options = {str(chosen[u].get(key(spec, ref))) for u in universes}
                if len(options) > 1 and f"{{decisions.{ref}}}" not in command:
                    yield prefix + name, key(spec, ref), sorted(options)


def test_the_specs_are_found():
    assert len(PREFIX) >= 8


def test_every_recipe_follows_the_decisions_its_universes_set_differently():
    left = [
        (output, decision, options)
        for output, decision, options in unfollowed()
        if decision.rpartition(".")[2] not in RECORDED_ONLY and output not in NOT_YET
    ]
    assert not left, "\n".join(f"{o}: {d} {opts}" for o, d, opts in left)


@pytest.mark.parametrize("output", NOT_YET)
def test_a_waiting_output_still_waits(output):
    """An entry of ``NOT_YET`` goes once its recipe follows the universe."""
    assert output in {o for o, _, _ in unfollowed()}
