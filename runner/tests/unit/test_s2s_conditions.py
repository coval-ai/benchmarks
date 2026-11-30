# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the S2S caller-condition metric contracts."""

from __future__ import annotations

from coval_bench.registries import Benchmark, Metric
from coval_bench.s2s import conditions


def test_standard_caller_requires_latency() -> None:
    standard = conditions.condition_for(conditions.DATASET_ID_MULTITURN)
    assert standard.required is Metric.V2V
    assert standard.optional == frozenset({Metric.INSTRUCTION_FOLLOWING, Metric.INTERRUPTION_RATE})


def test_noise_condition_excludes_latency() -> None:
    noisy = conditions.condition_for(conditions.DATASET_ID_MULTITURN_NOISY)
    assert noisy.required is Metric.INSTRUCTION_FOLLOWING
    assert noisy.optional == frozenset({Metric.INTERRUPTION_RATE})
    # Excluded by omission: never asked for, so its absence is never a warning.
    assert Metric.V2V not in noisy.fetched


def test_bank_board_anchors_on_latency_and_carries_the_judge() -> None:
    """Latency is on every Ultra Bank run; the expected-behaviors judge rides along
    under the instruction metric so the adherence chart needs no second series."""
    bank = conditions.condition_for(conditions.DATASET_ID_BANK)
    assert bank.required is Metric.V2V
    assert bank.optional == frozenset(
        {Metric.INSTRUCTION_FOLLOWING, Metric.INTERRUPTION_RATE, Metric.CALL_LENGTH}
    )
    assert (
        conditions.dataset_id_for(conditions.FAMILY_BANK, conditions.Condition.CLEAN)
        == conditions.DATASET_ID_BANK
    )
    # The generic noise personas never run the bank set; its noise comes as tiers.
    assert conditions.dataset_id_for(conditions.FAMILY_BANK, conditions.Condition.NOISY) is None
    assert conditions.dataset_id_for(conditions.FAMILY_BANK, conditions.Condition.ACCENTED) is None


def test_bank_tiers_anchor_on_the_judge_and_never_ask_for_latency() -> None:
    """Each difficulty tier is its own dataset, so noise never pools into the
    clean board, and none of them fetches V2V."""
    tiers = {
        conditions.Condition.LOW: conditions.DATASET_ID_BANK_LOW,
        conditions.Condition.MEDIUM: conditions.DATASET_ID_BANK_MEDIUM,
        conditions.Condition.HARD: conditions.DATASET_ID_BANK_HARD,
        conditions.Condition.EXTRA_HARD: conditions.DATASET_ID_BANK_EXTRA_HARD,
    }
    assert len(set(tiers.values()) | {conditions.DATASET_ID_BANK}) == 5
    for condition, dataset_id in tiers.items():
        assert conditions.dataset_id_for(conditions.FAMILY_BANK, condition) == dataset_id
        contract = conditions.condition_for(dataset_id)
        assert contract.required is Metric.INSTRUCTION_FOLLOWING
        assert contract.optional == frozenset({Metric.INTERRUPTION_RATE, Metric.CALL_LENGTH})
        assert Metric.V2V not in contract.fetched


def test_unmapped_dataset_keeps_the_pre_scoping_contract() -> None:
    legacy = conditions.condition_for(conditions.DATASET_ID)
    assert legacy == conditions.DEFAULT_CONDITION
    assert legacy.required is Metric.V2V


def test_llm_contracts_use_instruction_and_local_ttft() -> None:
    llm_families = {
        conditions.FAMILY_LLM_DENTAL: conditions.DATASET_ID_LLM_DENTAL,
        conditions.FAMILY_LLM_BANK: conditions.DATASET_ID_LLM_BANK,
    }
    for family, dataset_id in llm_families.items():
        llm = conditions.condition_for(dataset_id)
        assert llm.benchmark is Benchmark.LLM
        assert llm.required is Metric.INSTRUCTION_FOLLOWING
        assert llm.optional == frozenset()
        assert llm.local == frozenset({Metric.TTFT})
        assert conditions.dataset_id_for(family, conditions.Condition.CLEAN) == dataset_id
        assert conditions.dataset_id_for(family, conditions.Condition.NOISY) is None
    voice = {
        dataset_id: condition
        for dataset_id, condition in conditions.CONDITIONS.items()
        if dataset_id not in llm_families.values()
    }
    assert all(condition.benchmark is Benchmark.S2S for condition in voice.values())
    assert all(not condition.local for condition in voice.values())


def test_every_condition_metric_supports_its_benchmark() -> None:
    from coval_bench.registries import METRIC_SPECS

    for dataset_id, condition in conditions.CONDITIONS.items():
        for metric in condition.fetched | condition.local:
            assert condition.benchmark in METRIC_SPECS[metric].benchmarks, (dataset_id, metric)


def test_scenario_dataset_ids_derive_from_the_slug() -> None:
    """Bank keeps the ids the board already stores; new domains follow the same shape."""
    assert conditions.scenario_family("bank") == conditions.FAMILY_BANK
    assert conditions.scenario_dataset_id("bank", conditions.Condition.CLEAN) == "s2s-bank-v1"
    assert (
        conditions.scenario_dataset_id("bank", conditions.Condition.EXTRA_HARD)
        == conditions.DATASET_ID_BANK_EXTRA_HARD
    )
    assert conditions.scenario_dataset_id("happy-smile", conditions.Condition.HARD) == (
        "s2s-happy-smile-hard-v1"
    )
    assert conditions.scenario_dataset_id("happy-customer", conditions.Condition.NOISY) is None
    for slug in conditions.SCENARIO_SLUGS:
        family = conditions.scenario_family(slug)
        adherence = conditions.ADHERENCE_SLUGS.get(slug)
        if adherence is Metric.WORKFLOW_ADHERENCE:
            adherence = Metric.CALL_LENGTH
        clean = conditions.dataset_id_for(family, conditions.Condition.CLEAN)
        assert clean is not None
        assert conditions.condition_for(clean).required is (adherence or Metric.V2V)
        for tier in conditions.TIERS:
            tier_id = conditions.dataset_id_for(family, tier)
            assert tier_id is not None
            assert conditions.condition_for(tier_id).required is (
                adherence or Metric.INSTRUCTION_FOLLOWING
            )


def test_adherence_scenarios_fetch_their_judge() -> None:
    for slug, metric in conditions.ADHERENCE_SLUGS.items():
        assert not slug.startswith("bank")
        family = conditions.scenario_family(slug)
        extra = (
            {Metric.V2V, Metric.INTERRUPTION_RATE, Metric.CALL_LENGTH}
            if metric is Metric.WORKFLOW_ADHERENCE
            else set()
        )
        for condition in (conditions.Condition.CLEAN, *conditions.TIERS):
            dataset_id = conditions.dataset_id_for(family, condition)
            assert dataset_id is not None
            anchor = Metric.CALL_LENGTH if metric is Metric.WORKFLOW_ADHERENCE else metric
            assert conditions.condition_for(dataset_id).required is anchor
            assert conditions.condition_for(dataset_id).fetched == {metric, *extra}


def test_each_platform_room_is_its_own_call_length_anchored_dataset() -> None:
    family = conditions.scenario_family("id-roulette")
    ids = {room: conditions.dataset_id_for(family, room) for room in conditions.ROOMS}

    assert ids == {
        conditions.Condition.QUIET_ROOM: "s2s-id-roulette-quiet-room-v1",
        conditions.Condition.OFFICE_DESK: "s2s-id-roulette-office-desk-v1",
        conditions.Condition.LANDLINE_WITH_AIR_CONDITIONER: (
            "s2s-id-roulette-landline-with-air-conditioner-v1"
        ),
    }
    for dataset_id in ids.values():
        assert dataset_id is not None
        contract = conditions.condition_for(dataset_id)
        assert contract.required is Metric.CALL_LENGTH
        assert contract.optional == frozenset(
            {
                Metric.V2V,
                Metric.INTERRUPTION_RATE,
                Metric.CHARACTER_ERROR_RATE,
                Metric.TOOL_CALL_COUNT,
            }
        )
    # No clean caller and no tiers: those personas would not be ingested.
    assert conditions.dataset_id_for(family, conditions.Condition.CLEAN) is None
    assert conditions.dataset_id_for(family, conditions.Condition.HARD) is None


def test_rooms_never_land_in_a_bank_dataset() -> None:
    for room in conditions.ROOMS:
        assert conditions.dataset_id_for(conditions.FAMILY_BANK, room) is None
