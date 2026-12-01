# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Pydantic v2 response schemas for the Coval Benchmarks API.

Note: ``transcript`` is intentionally not exposed — keeps payloads small and
avoids leaking dataset content. A ``?include_transcript=true`` flag can be
added later if needed.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from coval_bench.api.common import BenchmarkLiteral, StatisticLiteral, WindowLiteral
from coval_bench.arena.domains import ArenaDomain
from coval_bench.db.benchmark_store import RegisteredBenchmark
from coval_bench.db.company_store import Company
from coval_bench.db.sweep_store import Timings
from coval_bench.registries import (
    Architecture,
    Benchmark,
    HexColor,
    Licensing,
    Orchestration,
    Source,
    TagCategory,
    Visibility,
    Voice,
)
from coval_bench.scenarios import binding_for_dataset


class RunOut(BaseModel):
    """API response schema for a benchmark run row."""

    id: int
    started_at: datetime
    finished_at: datetime | None
    status: Literal["RUNNING", "SUCCEEDED", "PARTIAL", "FAILED"]
    dataset_id: str
    dataset_sha256: str
    error: str | None

    model_config = ConfigDict(from_attributes=True)


class LeaderboardEntry(BaseModel):
    """A single entry in the leaderboard response."""

    provider: str
    model: str
    avg: float
    p50: float
    p95: float
    n: int
    # True when ``n`` is under the modality's floor: the values are real but rest
    # on too few samples to rank on, so clients render "n/a". Sent alongside the
    # numbers rather than in place of them, so a caller that wants the raw
    # measurement still has it.
    insufficient_samples: bool = False


class ModelTagOut(BaseModel):
    """A faceted filter tag: its category, raw value, and display label."""

    category: TagCategory
    value: str
    label: str


class TagCategoryOut(BaseModel):
    """A facet category's display metadata. Sent in display order."""

    category: TagCategory
    label: str
    # Values are provider/creator ids the client formats, not the per-tag label.
    provider_valued: bool = False


class ModelInfo(BaseModel):
    """A single model entry under a provider, with admin-disabled flag."""

    model: str
    disabled: bool = False
    early_access: bool = False
    tags: list[ModelTagOut] = []
    # The series color the registry records for the model, as lowercase
    # ``#rrggbb``. None means the site picks one from its built-in palette.
    color: str | None = None
    # What the site labels the model. None means the site picks the label itself.
    display_name: str | None = None


class ProviderInfo(BaseModel):
    """Information about a single provider's models."""

    provider: str
    models: list[ModelInfo]
    modes: list[str] | None = None  # only TTS uses this


class ProvidersResponse(BaseModel):
    """Response schema for GET /v1/providers."""

    stt: list[ProviderInfo]
    tts: list[ProviderInfo]
    s2s: list[ProviderInfo]
    llm: list[ProviderInfo]
    # Facet vocabulary in display order, shared across every benchmark.
    tag_categories: list[TagCategoryOut]


class PricingRateSpanOut(BaseModel):
    """One stretch of a model's price history.

    ``price_usd`` is the provider's native figure in ``unit`` as the exact decimal
    string it was recorded as; the normalized fields are None where no conversion
    exists without assuming a speaking rate, and all three are None over a span
    with no known public rate. ``effective_to`` is exclusive, None while open.
    """

    unit: str | None = None
    price_usd: Decimal | None = None
    price_per_1m_chars: float | None = None
    price_per_1k_minutes: float | None = None
    effective_from: date
    effective_to: date | None = None
    source_url: str | None = None


class PricingRateOut(PricingRateSpanOut):
    """One model's rate in force on the requested day, with the earlier spans oldest first."""

    benchmark: Benchmark
    provider: str
    model: str
    notes: str | None = None
    recorded_at: datetime
    history: list[PricingRateSpanOut] = []


class PricingRegistryResponse(BaseModel):
    """Response schema for GET /v1/pricing: the rates in force on ``as_of``."""

    as_of: date
    rates: list[PricingRateOut]


class ResultComponentOut(BaseModel):
    value: float
    unit: str


class ResultV2Out(BaseModel):
    metric_type: str
    metric_version: str
    value: float
    unit: str
    provider: str
    model: str
    voice: str | None
    benchmark: BenchmarkLiteral
    dataset_id: str
    captured_at: datetime
    components: dict[str, ResultComponentOut] = Field(default_factory=dict)


class ResultsV2Response(BaseModel):
    results: list[ResultV2Out]
    next_cursor: str | None


class ModelStatEntry(BaseModel):
    """Per-(provider, model, metric_type) aggregate stats.

    Lets us compute the stats server-side and just send the summaries.
    """

    provider: str
    model: str
    metric_type: str
    # WER: corpus-level, summed errors over summed reference words.
    avg_value: float
    stddev_value: float
    p25: float
    p50: float
    p75: float
    p90: float
    p95: float
    min_value: float
    max_value: float
    sample_count: int
    # True when sample_count is under the modality's floor: the values are real
    # but rest on too few samples to present, so clients render "n/a". Sent
    # alongside the numbers rather than in place of them, so a caller that wants
    # the raw measurement still has it.
    insufficient_samples: bool = False
    # WER only: percentage points of avg_value from the same summed counts.
    wer_insertions_pct: float | None = None
    wer_deletions_pct: float | None = None
    wer_substitutions_pct: float | None = None


class SeriesPoint(BaseModel):
    """Per-(provider, model, metric_type) distribution for one scheduled_at bucket.

    Latency timelines render p50. WER renders error_sum / reference_word_sum;
    both sums add across buckets.
    """

    provider: str
    model: str
    metric_type: str
    scheduled_at: datetime
    min_value: float
    p25: float
    p50: float
    p75: float
    max_value: float
    value_sum: float
    sample_count: int
    error_sum: float | None = None
    reference_word_sum: float | None = None


class DashboardSnapshot(BaseModel):
    generation: int
    as_of: datetime
    published_at: datetime
    definition_revision: int
    stale: bool


class AggregatesResponse(BaseModel):
    """Response schema for GET /v1/results/aggregates.

    Wraps and returns all our ModelStatEntry and SeriesPoint data for a time
    window. ``dataset`` echoes the dataset the blocks were computed over
    ('__all__' = pooled across datasets); ``datasets`` lists the dataset ids
    with data in the window. ``primary_dataset`` is the dataset the board's
    headline reads; None for boards without one.
    """

    benchmark: BenchmarkLiteral
    window: WindowLiteral
    dataset: str
    datasets: list[str]
    primary_dataset: str | None = None
    model_stats: list[ModelStatEntry]
    series: list[SeriesPoint]
    snapshot: DashboardSnapshot | None = None


class TimelinePoint(BaseModel):
    """One compact chart point for a provider/model/metric bucket."""

    provider: str
    model: str
    metric_type: str
    scheduled_at: datetime
    value: float | None
    aggregation_method: Literal["mean", "ratio", "unavailable", "percentile"] | None = None
    sample_count: int | None = None
    insufficient_samples: bool = False


class DashboardMaterialization(BaseModel):
    refreshed_at: datetime | None = None
    stale: bool = False


class TimelineResponse(BaseModel):
    """Response schema for GET /v1/results/timeline."""

    benchmark: BenchmarkLiteral
    statistic: StatisticLiteral = "default"
    metric_type: str | None = None
    precision: Literal["exact"] | None = None
    percentile_method: Literal["continuous"] | None = None
    weighting: Literal["observation"] | None = None
    window: WindowLiteral | None
    dataset: str
    points: list[TimelinePoint]
    aggregation: Literal["run", "average"] = "run"
    bucket_seconds: int | None = None
    range_start: datetime | None = None
    range_end: datetime | None = None
    latest_source_at: datetime | None = None
    snapshot: DashboardSnapshot | None = None
    materialization: DashboardMaterialization | None = None


class DatasetPersona(BaseModel):
    """The caller persona a dataset was run with, as declared in the runner's registry."""

    slug: str
    label: str
    description: str
    order: int
    anchor: Literal["latency", "judge"]

    @classmethod
    def for_dataset(cls, dataset_id: str) -> DatasetPersona | None:
        bound = binding_for_dataset(dataset_id)
        if bound is None:
            return None
        slug, persona, binding = bound
        return cls(
            slug=slug,
            label=persona.label,
            description=persona.description,
            order=persona.order,
            anchor=binding.anchor,
        )


class DatasetAggregates(BaseModel):
    """Per-model stats for one dataset — one block of the by-dataset response."""

    dataset: str
    model_stats: list[ModelStatEntry]
    persona: DatasetPersona | None = None


class AggregatesByDatasetResponse(BaseModel):
    """Response schema for GET /v1/results/aggregates/by-dataset.

    One block per dataset with data in the window, sorted by dataset id.
    Series are deliberately absent: per-dataset timelines would multiply the
    payload by the dataset count and nothing consumes them batched — the
    single-dataset endpoint serves that long tail. ``primary_dataset`` is the
    dataset the board's headline reads; None for boards without one.
    """

    benchmark: BenchmarkLiteral
    window: WindowLiteral
    primary_dataset: str | None = None
    blocks: list[DatasetAggregates]
    snapshot: DashboardSnapshot | None = None


class RunsResponse(BaseModel):
    """Response schema for GET /v1/runs."""

    runs: list[RunOut]
    next_before: int | None = None


class LeaderboardResponse(BaseModel):
    """Response schema for GET /v1/leaderboard."""

    metric: Literal["WER", "TTFA", "TTFT", "TTFS", "V2V"]
    window: Literal["24h", "7d", "30d"]
    entries: list[LeaderboardEntry]
    snapshot: DashboardSnapshot | None = None


class S2SSampleTurnOut(BaseModel):
    """One spoken turn of a sampled conversation."""

    index: int
    role: str
    content: str
    start_offset: float | None = None
    end_offset: float | None = None


class S2SSampleRecordingOut(BaseModel):
    """One model's recording. ``audio_path`` is an API route, not a storage URL."""

    provider: str
    model: str
    audio_path: str
    coval_run_id: str
    sim_id: str
    agent_id: str | None = None
    turns: list[S2SSampleTurnOut] = Field(default_factory=list)


class S2SSampleOut(BaseModel):
    """One sample, filtered to the recordings this caller may see."""

    schema_version: int | None = None
    sample_id: str
    dataset_id: str | None = None
    test_case_id: str
    test_set_id: str | None = None
    persona_name: str | None = None
    transcript: str | None = None
    recordings: list[S2SSampleRecordingOut]


class S2SSampleAudioOut(BaseModel):
    """A freshly signed URL for one recording, with the moment it stops working.

    Handed over as a body rather than a redirect: a browser cannot carry its
    early-access header through a cross-origin redirect to storage, so the caller
    fetches this with its proof and then points an audio element at ``url``.
    ``expires_at`` lets the caller re-ask before playing rather than after failing.
    """

    url: str
    expires_at: datetime


class BattleOut(BaseModel):
    """A battle to vote on. Blind by design: no provider/model identities."""

    id: uuid.UUID
    prompt_text: str
    domain: str | None
    audio_a_url: str
    audio_b_url: str


class BattleCreate(BaseModel):
    """Request to generate a new battle from a user prompt."""

    prompt: str = Field(..., max_length=500)
    domain: ArenaDomain | None = None


class ExamplePromptOut(BaseModel):
    """A random seed-bank prompt for the arena UI's example picker."""

    prompt: str
    domain: ArenaDomain


class LeaderboardEntryOut(BaseModel):
    """One model's row within an arena leaderboard board."""

    provider: str
    model: str
    rating_elo: float
    rating_bt: float
    ci_low: float | None
    ci_high: float | None
    ci_half_width: float | None
    votes_total: int
    wins: float
    losses: float
    ties: float
    status: str


class ArenaLeaderboardResponse(BaseModel):
    """The latest board for a metric/domain, or empty if none computed yet."""

    metric: str
    domain: str
    computed_at: datetime | None
    methodology_version: str | None
    entries: list[LeaderboardEntryOut]


class VoteIn(BaseModel):
    """Request body for POST /arena/vote (voter_type is set server-side, never sent)."""

    battle_id: uuid.UUID
    outcome: Literal["A_WIN", "B_WIN", "TIE"]
    voter_id: str


class VoteOut(BaseModel):
    """A recorded arena vote (the row as persisted)."""

    id: uuid.UUID
    battle_id: uuid.UUID
    outcome: str
    voter_type: str
    voter_id: str
    created_at: datetime
    updated_at: datetime


class RevealModelOut(BaseModel):
    """One side of a battle, de-anonymized after a vote."""

    provider: str
    model: str
    label: str


class RevealOut(BaseModel):
    """Post-vote reveal of both sides' identities."""

    a: RevealModelOut
    b: RevealModelOut


class TagOut(BaseModel):
    """A FEATURES vocabulary entry."""

    value: str = Field(min_length=1)
    category: Literal["features"]
    label: str = Field(min_length=1)


class TagsResponse(BaseModel):
    """Response schema for GET /v1/tags."""

    tags: list[TagOut]


class AdminChangeOut(BaseModel):
    """One history row, embedded under its model. ``old`` is NULL on create."""

    id: int
    old: dict[str, Any] | None = None
    new: dict[str, Any]
    changed_by_user_id: str | None = None
    changed_by_org_id: str | None = None
    changed_by_email: str | None = None
    changed_at: datetime


class AdminModelOut(BaseModel):
    """A registered model with full state, provenance, and recent history."""

    id: int
    modality: Benchmark
    provider: str
    model: str
    voice: str | None = None
    voices: list[Voice] = []
    creator: str | None = None
    source: Source
    licensing: Licensing
    on_prem: bool
    region: Literal["us", "eu", "asia"] | None = None
    arena_enabled: bool
    collected: bool
    visibility: Visibility
    published: bool
    tags: list[str] = []
    color: str | None = None
    display_name: str | None = None
    architecture: Architecture | None = None
    orchestration: Orchestration | None = None
    version: int
    price_usd: float | None = None
    updated_by_user_id: str | None = None
    updated_by_email: str | None = None
    updated_at: datetime
    history: list[AdminChangeOut] = []


class AdminModelsResponse(BaseModel):
    """Response schema for GET /v1/admin/models."""

    models: list[AdminModelOut]


class ModelCreate(BaseModel):
    """POST body for /v3/models. The defaults land the model unpublished."""

    modality: Benchmark
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    voice: str | None = Field(default=None, min_length=1)
    voices: list[Voice] = []
    creator: str | None = Field(default=None, min_length=1)
    source: Source = Source.OFFICIAL_API
    licensing: Licensing = Licensing.PROPRIETARY
    on_prem: bool = False
    region: Literal["us", "eu", "asia"] | None = None
    arena_enabled: bool = True
    collected: bool = True
    visibility: Visibility = "partner"
    tags: list[str] = []
    color: HexColor = None
    display_name: str | None = Field(default=None, min_length=1)
    architecture: Architecture | None = None
    orchestration: Orchestration | None = None


class AdminModelCreate(ModelCreate):
    """POST body for /v1/admin/models. The defaults land the model Hidden.

    ``visibility`` is the level. ``published`` is the older way to say public or
    partner, and is only read when ``visibility`` is left out.
    """

    visibility: Visibility | None = None  # type: ignore[assignment]
    published: bool = False


class ModelPatch(BaseModel):
    """PATCH body for /v3/models/{id}; absent fields stay unchanged.

    ``color`` null returns the model to the site's built-in palette; ``display_name``
    null returns it to the site's built-in label. ``version`` only moves up by one.
    ``price_usd`` is per hour of audio for STT and per 1M characters for TTS; null clears it.
    """

    provider: str | None = Field(default=None, min_length=1)
    model: str | None = Field(default=None, min_length=1)
    voice: str | None = Field(default=None, min_length=1)
    voices: list[Voice] | None = None
    creator: str | None = Field(default=None, min_length=1)
    source: Source | None = None
    licensing: Licensing | None = None
    on_prem: bool | None = None
    region: Literal["us", "eu", "asia"] | None = None
    arena_enabled: bool | None = None
    collected: bool | None = None
    visibility: Visibility | None = None
    tags: list[str] | None = None
    color: HexColor = None
    display_name: str | None = Field(default=None, min_length=1)
    architecture: Architecture | None = None
    orchestration: Orchestration | None = None
    version: int | None = None
    price_usd: float | None = Field(default=None, ge=0)


class AdminModelPatch(ModelPatch):
    """PATCH body for /v1/admin/models/{id}, which also takes the older ``published``."""

    published: bool | None = None


class ModelOut(BaseModel):
    """A model on ``/v3``. The fields after ``collected`` are null unless coval staff ask."""

    id: int
    modality: Benchmark
    provider: str
    model: str
    display_name: str | None = None
    creator: str | None = None
    tags: list[str] = []
    color: str | None = None
    source: Source
    licensing: Licensing
    on_prem: bool
    region: Literal["us", "eu", "asia"] | None = None
    architecture: Architecture | None = None
    orchestration: Orchestration | None = None
    version: int
    price_usd: float | None = None
    visibility: Visibility
    collected: bool | None = None
    arena_enabled: bool | None = None
    voice: str | None = None
    voices: list[Voice] | None = None
    updated_by_org: str | None = None
    updated_at: datetime | None = None


class ModelsResponse(BaseModel):
    """Response schema for GET /v3/models."""

    models: list[ModelOut]


class ModelUpdateResponse(BaseModel):
    """PATCH /v3/models/{id} response: the updated model plus warnings a rename leaves behind."""

    model: ModelOut
    warnings: list[str] = []


class AdminModelUpdateResponse(BaseModel):
    """PATCH response: the updated model plus warnings a rename leaves behind."""

    model: AdminModelOut
    warnings: list[str] = []


class AdminRateRecordingOut(PricingRateSpanOut):
    """One row of the pricing log as the admin sees it; ``superseded`` marks a corrected entry."""

    id: int
    notes: str | None = None
    recorded_by_user_id: str
    recorded_by_email: str | None = None
    recorded_at: datetime
    superseded: bool


class AdminModelPricingOut(BaseModel):
    """One model's pricing log: in force today, scheduled, and every recording newest first."""

    benchmark: Benchmark
    provider: str
    model: str
    current: AdminRateRecordingOut | None = None
    scheduled: list[AdminRateRecordingOut] = []
    recordings: list[AdminRateRecordingOut] = []


class AdminPricingResponse(BaseModel):
    """Response schema for GET /v1/admin/pricing."""

    as_of: date
    models: list[AdminModelPricingOut]


class AdminProbeFailureOut(BaseModel):
    """A model's latest failed probe."""

    at: datetime
    kind: Literal["auth", "credit", "rate_limit", "timeout", "other"]
    origin: Literal["provider", "runner"]
    status_code: int | None
    error: str


class AdminModelHealthOut(BaseModel):
    """One model's latency probes over the last 24 hours."""

    model_id: int
    modality: str
    provider: str
    model: str
    healthy: bool
    probe_count: int
    failed_count: int
    last_probe_at: datetime
    last_success_at: datetime | None
    last_failure: AdminProbeFailureOut | None


class AdminHealthResponse(BaseModel):
    """Response schema for GET /v1/admin/provider-health."""

    models: list[AdminModelHealthOut]


class AdminRateCreate(BaseModel):
    """POST body for /v1/admin/pricing: ``unit`` + ``price_usd`` (decimal string) for a
    published rate, neither for a delisting; ``effective_from`` defaults to today (UTC)."""

    benchmark: Benchmark
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    unit: str | None = None
    price_usd: str | None = None
    effective_from: date | None = None
    source_url: str | None = None
    notes: str | None = None


class _LatencyStats(BaseModel):
    model_id: int
    provider: str
    model: str
    unit: Literal["milliseconds"] = "milliseconds"
    min: float | None = None
    p25: float | None = None
    p50: float | None = None
    p75: float | None = None
    p90: float | None = None
    p95: float | None = None
    max: float | None = None
    mean: float | None = None
    sample_count: int


class SweepLatencyOut(_LatencyStats):
    """One model's latency on one metric across its quality sweep."""

    metric: Literal["TTFT", "TTFS", "TTFA"]


class SweepLatencyResponse(BaseModel):
    """Response schema for GET /v3/{modality}/latency/sweep."""

    latency: list[SweepLatencyOut]


class LatencyOut(_LatencyStats):
    """One model's latency on one metric over a time range. TTS adds the two parts of TTFA."""

    metric: Literal["TTFT", "TTFS", "TTFA", "TTFARoundtrip", "TTFALeadingSilence"]
    failed_count: int


class LatencyResponse(BaseModel):
    """Response schema for GET /v3/{modality}/latency."""

    latency: list[LatencyOut]


class LatencyPointOut(BaseModel):
    """One model's latency at one point in time. A null value means every probe failed."""

    model_id: int
    provider: str
    model: str
    scheduled_at: datetime
    value: float | None


class LatencyPointsResponse(BaseModel):
    """Response schema for GET /v3/{modality}/latency/points."""

    metric: Literal["TTFT", "TTFS", "TTFA"]
    statistic: Literal["default", "p25", "p50", "p75", "p90", "p95", "p100"] = "default"
    unit: Literal["milliseconds"] = "milliseconds"
    bucket_seconds: int
    points: list[LatencyPointOut]


class ProbeOut(BaseModel):
    """One probe of a model. Timings are milliseconds and null when not measured.

    A failed probe has its ``error``, the ``status_code`` if the provider sent one, and
    a ``failure_origin`` of ``provider`` or ``runner``.
    """

    scheduled_at: datetime
    sent_at: datetime
    voice: str | None
    status: Literal["succeeded", "failed"]
    ttft_ms: float | None
    ttfs_ms: float | None
    ttfa_ms: float | None
    error: str | None
    failure_origin: Literal["provider", "runner"] | None
    status_code: int | None


class ProbesResponse(BaseModel):
    """Response schema for GET /v3/{modality}/latency/probes."""

    probes: list[ProbeOut]


class QualityOut(BaseModel):
    """One model's score on a benchmark, pooled over every scored item. ``condition`` is set
    only on a per-condition row."""

    model_id: int
    provider: str
    model: str
    model_version: int
    benchmark: str
    benchmark_version: str
    condition: str | None
    metric: str
    metric_version: str
    value: float | None
    unit: Literal["percent"] = "percent"
    errors: int
    reference_units: int
    sample_count: int
    expected_sample_count: int
    measured_at: datetime


class QualityResponse(BaseModel):
    """Response schema for GET /v3/{modality}/quality."""

    quality: list[QualityOut]


class SweepOut(BaseModel):
    """One sweep: a model version run over one version of a dataset.

    ``benchmark`` and ``condition`` are null for a dataset no benchmark owns.
    ``calling_count`` and ``scoring_count`` are only ever above zero for S2S.
    """

    id: int
    model_id: int
    modality: str
    provider: str
    model: str
    model_version: int
    benchmark: str | None
    condition: str | None
    dataset_id: str
    dataset_version: str
    created_at: datetime
    completed_at: datetime | None
    result_count: int
    queued_count: int
    calling_count: int = 0
    scoring_count: int = 0
    gave_up_count: int


class SweepsResponse(BaseModel):
    """Response schema for GET /v3/{modality}/sweeps."""

    sweeps: list[SweepOut]


class SweepScoreOut(BaseModel):
    """One item's score on a metric, as error and reference counts."""

    metric: str
    metric_version: str
    errors: int
    reference_units: int


class SweepItemOut(BaseModel):
    """One item of a sweep: a sample, and for TTS the voice it was spoken in.

    A ``done`` item has what the model produced. A ``queued`` or ``gave_up`` item has
    ``tries_left`` and, if it has failed, ``last_error``.
    """

    sample_id: str
    voice: str | None
    status: Literal["done", "queued", "gave_up"]
    transcript: str | None
    timings: Timings | None
    audio_uri: str | None
    ran_at: datetime | None
    tries_left: int | None
    last_error: str | None
    scores: list[SweepScoreOut]


class SweepItemsResponse(BaseModel):
    """Response schema for GET /v3/{modality}/sweeps/{sweep_id}/items."""

    items: list[SweepItemOut]


class S2SScoreOut(BaseModel):
    """One call's score on a metric, as a value over reference units."""

    metric: str
    metric_version: str
    value: float
    reference_units: int


class S2SCallOut(BaseModel):
    """One call of an S2S sweep: a test case, a persona and which repeat it is.

    A ``done`` call has its ``scores``. ``queued`` is waiting for a worker, ``calling``
    has been claimed, ``scoring`` has a ``simulation_id`` and is waiting on Coval, and
    ``gave_up`` ran out of tries.
    """

    test_case: str
    persona: str
    repeat: int
    status: Literal["done", "queued", "calling", "scoring", "gave_up"]
    simulation_id: str | None
    claimed_at: datetime | None
    ran_at: datetime | None
    tries_left: int | None
    last_error: str | None
    scores: list[S2SScoreOut]


class S2SCallsResponse(BaseModel):
    """Response schema for GET /v3/s2s/sweeps/{sweep_id}/calls."""

    calls: list[S2SCallOut]


class CompanyOut(BaseModel):
    """A company on ``/v3``. The fields after ``name`` are null unless coval staff ask."""

    slug: str
    name: str
    org_id: str | None = None
    updated_by_org: str | None = None
    updated_at: datetime | None = None


class CompaniesResponse(BaseModel):
    """Response schema for GET /v3/companies."""

    companies: list[CompanyOut]


class MetricOut(BaseModel):
    """A metric on ``/v3``. Everything after ``visibility`` is null unless coval staff ask."""

    code: str
    display_name: str
    visibility: Visibility
    collected: bool | None = None
    depends_on: str | None = None
    retired: bool | None = None
    shared_with: list[str] | None = None


class MetricsResponse(BaseModel):
    """Response schema for GET /v3/metrics."""

    metrics: list[MetricOut]


class MetricPatch(BaseModel):
    """Request body for PATCH /v3/metrics/{code}. A field left out is not changed."""

    model_config = ConfigDict(extra="forbid")

    visibility: Visibility | None = None
    collected: bool | None = None
    shared_with: list[str] | None = None


class ErrorOut(BaseModel):
    """What went wrong with a ``/v3`` request."""

    code: str
    message: str
    param: str | None = None


class ErrorResponse(BaseModel):
    """The body of every ``/v3`` error."""

    error: ErrorOut


_SLUG = r"^[a-z0-9]+(-[a-z0-9]+)*$"


class AdminBenchmarkCreate(BaseModel):
    """POST body for /v1/admin/benchmarks."""

    slug: str = Field(pattern=_SLUG)
    modality: Benchmark
    name: str = Field(min_length=1)
    visibility: Visibility = "coval"


class AdminBenchmarkPatch(BaseModel):
    """PATCH body for /v1/admin/benchmarks/{slug}."""

    visibility: Visibility


class AdminBenchmarkDatasetPut(BaseModel):
    """PUT body for a benchmark's dataset; a null condition is its one unconditioned dataset."""

    condition: str | None = Field(default=None, pattern=_SLUG)


class AdminBenchmarksResponse(BaseModel):
    """Response schema for GET /v1/admin/benchmarks."""

    benchmarks: list[RegisteredBenchmark]


class AdminCompanyCreate(BaseModel):
    """POST body for /v1/admin/companies."""

    slug: str = Field(min_length=1)
    name: str = Field(min_length=1)


class AdminCompanyOrgPut(BaseModel):
    """PUT body for /v1/admin/companies/{slug}/org."""

    org_id: str = Field(pattern=r"^org_[A-Za-z0-9]+$")


class AdminCompaniesResponse(BaseModel):
    """Response schema for GET /v1/admin/companies."""

    companies: list[Company]
