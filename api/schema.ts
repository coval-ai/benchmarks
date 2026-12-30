export interface paths {
    "/healthz": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Healthz
         * @description Liveness probe — always returns 200.
         */
        get: operations["healthz_healthz_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/readyz": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Readyz
         * @description Readiness probe — returns 200 if DB is reachable, 503 otherwise.
         *
         *     Never raises an exception — DB unreachable is the expected failure mode
         *     during Cloud Run startup.
         */
        get: operations["readyz_readyz_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/health": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Health
         * @description Public health check — 200 when the API can serve data, 503 otherwise.
         */
        get: operations["health_v1_health_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/runs": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * List Runs
         * @description Return a newest-first page of benchmark runs.
         *
         *     Args:
         *         limit: Maximum number of runs to return (1–200, default 50).
         *         before: Cursor — ``id`` of the last run on the previous page.
         *
         *     Returns:
         *         ``{"runs": [...], "next_before": int | None}`` where ``next_before``
         *         is the smallest ``id`` in this page when there are exactly ``limit``
         *         rows, else ``None``.
         */
        get: operations["list_runs_v1_runs_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/results": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Retired Results
         * @description Return a clear migration response without touching storage or auth state.
         *
         *     Query strings are intentionally not declared: FastAPI ignores arbitrary
         *     legacy filters, so even malformed old values still receive 410.
         */
        get: operations["retired_results_v1_results_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v2/results": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * List Results
         * @description Return one successful primary evaluation per result.
         */
        get: operations["list_results_v2_results_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/results/aggregates": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Results Aggregates
         * @description Return per-model stats and per-bucket series for one benchmark.
         *
         *     Args:
         *         benchmark: One of STT, TTS, S2S, LLM.
         *         window: Time window. Defaults to 24h.
         *         dataset: Dataset id the blocks are computed over. Omitted, the pooled
         *             rows (every dataset together) are served — the pre-dataset-dimension
         *             behavior.
         */
        get: operations["get_results_aggregates_v1_results_aggregates_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/results/timeline": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Results Timeline
         * @description Return run points or intervals using each metric's aggregation rule.
         */
        get: operations["get_results_timeline_v1_results_timeline_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/results/aggregates/by-dataset": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Results Aggregates By Dataset
         * @description Return per-model stats for every dataset of one benchmark and window.
         *
         *     One block per dataset with data in the window, sorted by dataset id. The
         *     pooled all-dataset rows are not repeated here — the plain aggregates
         *     endpoint serves those.
         */
        get: operations["get_results_aggregates_by_dataset_v1_results_aggregates_by_dataset_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/leaderboard": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Leaderboard
         * @description Return leaderboard entries sorted ascending by average metric value.
         *
         *     Entries under the modality's sample floor are flagged and sink below every
         *     ranked entry, so a model that scored once with a fast time cannot lead.
         *
         *     Args:
         *         metric: One of WER, TTFA, TTFT, TTFS, V2V.
         *         benchmark: One of STT, TTS, S2S, LLM.
         *         window: Time window — each is served by its published snapshot.
         *
         *     Returns:
         *         ``{"metric": ..., "window": ..., "entries": [LeaderboardEntry, ...]}``
         *
         *     Raises:
         *         400: If the metric/benchmark combination is incompatible.
         */
        get: operations["get_leaderboard_v1_leaderboard_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/providers": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Providers
         * @description Return the catalogue of benchmarked providers and models.
         *
         *     Sourced from the model registry (all entries, not just actively run ones).
         *     Each model includes a ``disabled`` flag that the frontend can use to
         *     hide or grey out models that are known but not actively benchmarked.
         *     An early-access model appears only for a caller whose allowlist names it.
         */
        get: operations["get_providers_v1_providers_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/tags": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * List Tags
         * @description The FEATURES tag vocabulary, ordered by value.
         */
        get: operations["list_tags_v1_tags_get"];
        put?: never;
        /**
         * Create Tag
         * @description Add a vocabulary entry. There is no delete: models reference tags.
         */
        post: operations["create_tag_v1_tags_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/s2s/samples": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * List S2S Samples
         * @description Sample ids newest-first, empty when the caller may see no S2S model at all.
         */
        get: operations["list_s2s_samples_v1_s2s_samples_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/s2s/samples/{sample_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get S2S Sample
         * @description One sample's manifest, carrying only the recordings this caller may see.
         *
         *     A sample whose every recording is embargoed for this caller is a 404 rather
         *     than an empty shell: the surrounding metadata would otherwise confirm that a
         *     tick exists and name the scenario and persona behind it.
         */
        get: operations["get_s2s_sample_v1_s2s_samples__sample_id__get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/s2s/samples/{sample_id}/{provider}/{model}/audio": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get S2S Sample Audio
         * @description A freshly signed URL for one recording, minted only if this caller may hear it.
         */
        get: operations["get_s2s_sample_audio_v1_s2s_samples__sample_id___provider___model__audio_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/admin/benchmarks": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * List Admin Benchmarks
         * @description Every benchmark with the datasets it owns.
         */
        get: operations["list_admin_benchmarks_v1_admin_benchmarks_get"];
        put?: never;
        /**
         * Create Admin Benchmark
         * @description Register a benchmark. It owns no datasets until they are added.
         */
        post: operations["create_admin_benchmark_v1_admin_benchmarks_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/admin/benchmarks/{slug}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        /**
         * Update Admin Benchmark
         * @description Change who sees the benchmark's results.
         */
        patch: operations["update_admin_benchmark_v1_admin_benchmarks__slug__patch"];
        trace?: never;
    };
    "/v1/admin/benchmarks/{slug}/datasets/{dataset_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        /**
         * Put Admin Benchmark Dataset
         * @description Add a dataset to the benchmark, or change the condition of one it owns.
         */
        put: operations["put_admin_benchmark_dataset_v1_admin_benchmarks__slug__datasets__dataset_id__put"];
        post?: never;
        /**
         * Delete Admin Benchmark Dataset
         * @description Detach a dataset from the benchmark.
         */
        delete: operations["delete_admin_benchmark_dataset_v1_admin_benchmarks__slug__datasets__dataset_id__delete"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/admin/companies": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * List Admin Companies
         * @description Every company with its Clerk org, if it has one.
         */
        get: operations["list_admin_companies_v1_admin_companies_get"];
        put?: never;
        /**
         * Create Admin Company
         * @description Add a company. Its slug is the provider string its models carry.
         */
        post: operations["create_admin_company_v1_admin_companies_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/admin/companies/{slug}/org": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        /**
         * Set Admin Company Org
         * @description Set the company's Clerk org, so that org sees the company's unpublished models.
         */
        put: operations["set_admin_company_org_v1_admin_companies__slug__org_put"];
        post?: never;
        /**
         * Clear Admin Company Org
         * @description Remove the company's Clerk org.
         */
        delete: operations["clear_admin_company_org_v1_admin_companies__slug__org_delete"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/admin/provider-health": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Admin Health
         * @description Every model probed in the last 24 hours, the ones failing most first.
         */
        get: operations["admin_health_v1_admin_provider_health_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/admin/models": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * List Admin Models
         * @description Every registered model with its state, tags, and recent history.
         */
        get: operations["list_admin_models_v1_admin_models_get"];
        put?: never;
        /**
         * Create Admin Model
         * @description Create a model. It starts collecting immediately; nothing is public yet.
         */
        post: operations["create_admin_model_v1_admin_models_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/admin/models/{model_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        /**
         * Update Admin Model
         * @description Partially update a model; the history's ``old`` is what the editor saw.
         */
        patch: operations["update_admin_model_v1_admin_models__model_id__patch"];
        trace?: never;
    };
    "/v1/admin/runs": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /**
         * Start Admin Run
         * @description Start one S2S model on one test set, on the personas and metrics named.
         */
        post: operations["start_admin_run_v1_admin_runs_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/companies": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Companies
         * @description The companies behind the models the caller may see, in slug order.
         *
         *     A company is listed when it serves or makes a model the caller sees, so one whose
         *     models are all unpublished or retired stays unlisted. A company's org always sees its own, and
         *     coval staff see every company with its Clerk org and who last changed it.
         */
        get: operations["get_companies_v3_companies_get"];
        put?: never;
        /**
         * Create
         * @description Add a company. Coval staff only. Its slug is the provider string its models carry.
         */
        post: operations["create_v3_companies_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/companies/{slug}/org": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        /**
         * Set Org
         * @description Set the company's Clerk org, so that org sees the company's unpublished models.
         */
        put: operations["set_org_v3_companies__slug__org_put"];
        post?: never;
        /**
         * Clear Org
         * @description Remove the company's Clerk org. Coval staff only.
         */
        delete: operations["clear_org_v3_companies__slug__org_delete"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/{modality}/latency": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Latency
         * @description One row per model and metric: percentiles over the window's successful probes.
         *
         *     ``failed_count`` counts provider-side failures only and is per model, so it repeats
         *     on each of the model's rows. A model with only failures has rows with no percentiles,
         *     unless its latency switch is off: then it has none.
         *
         *     TTS has two more metrics, the parts of TTFA: ``TTFALeadingSilence`` is the silence at
         *     the start of the audio and ``TTFARoundtrip`` is the rest. They cover only the probes
         *     that measured the silence, so their ``sample_count`` can be below TTFA's, and a model
         *     with none has no rows for them.
         */
        get: operations["get_latency_v3__modality__latency_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/{modality}/latency/sweep": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Sweep Latency
         * @description One row per model and metric: percentiles over the items of its quality sweep.
         *
         *     This is the latency the model had while its quality scores were measured. It covers
         *     the model's completed sweeps at its current version, so it has no time range and
         *     changes only when the model is swept again. The rows are cached for every caller;
         *     what each caller may see is decided after.
         */
        get: operations["get_sweep_latency_v3__modality__latency_sweep_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/{modality}/latency/points": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Latency Points
         * @description Every model of the modality's *metric* over the window, as points for a chart.
         *
         *     The last 24 hours has one point per probe tick. Seven days is bucketed by the hour and
         *     thirty by the day, and ``bucket_seconds`` says which. A point is the mean of its
         *     bucket's probes, or with ``statistic`` a percentile or (``p100``) the maximum; a tick
         *     is one probe, so every statistic gives the same 24-hour points. A point with a null value is a
         *     tick or bucket where every probe failed on the provider's side. A metric the modality
         *     doesn't have has no points.
         */
        get: operations["get_latency_points_v3__modality__latency_points_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/{modality}/latency/probes": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Probes
         * @description Every probe of one model over the window, oldest first. Coval staff only.
         *
         *     Unlike ``/latency``, a probe that failed on our side is listed too, with a
         *     ``failure_origin`` of ``runner``.
         */
        get: operations["get_probes_v3__modality__latency_probes_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/metrics": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Metrics
         * @description Every metric the caller may see, in code order.
         *
         *     The public sees public metrics, a partner org also sees the partner-level ones shared
         *     with it, and coval staff see every metric with whether it is collected.
         */
        get: operations["get_metrics_v3_metrics_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/metrics/{code}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        /**
         * Update
         * @description Change who sees a metric, whether it is collected, or both. Coval staff only.
         *
         *     ``visibility`` takes effect on the next request. ``shared_with`` names the companies a
         *     partner-level metric goes to: null is every partner, an empty list is none, and it
         *     is cleared when the metric leaves the partner level. A ``collected`` change is refused
         *     on a retired metric and on one turned on while the metric it depends on is off. A
         *     change to an S2S metric starts the S2S sync. The daily datasets' anchor metric cannot
         *     be turned off: the fetch writes nothing for a run without it.
         */
        patch: operations["update_v3_metrics__code__patch"];
        trace?: never;
    };
    "/v3/models": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Models
         * @description Every model the caller may see, in id order.
         *
         *     The public sees public models. A company's org also sees that company's
         *     partner-level models, and coval staff see every model with how it is run and who
         *     last changed it. ``updated_at``, quoted, is the ``If-Match`` tag a PATCH needs.
         */
        get: operations["get_models_v3_models_get"];
        put?: never;
        /**
         * Create
         * @description Add a model. Coval staff only. The change is recorded against the caller's org.
         */
        post: operations["create_v3_models_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/models/{model_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        /**
         * Update
         * @description Change some of a model's fields. Coval staff only.
         *
         *     ``If-Match`` must carry the model's last-seen ``ETag``, so an edit made from a stale
         *     copy is refused. The change is recorded against the caller's org.
         */
        patch: operations["update_v3_models__model_id__patch"];
        trace?: never;
    };
    "/v3/{modality}/quality": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Quality
         * @description One row per model, benchmark and metric of the modality, pooled across conditions.
         *
         *     ``breakdown=condition`` returns one row per condition instead, each naming its
         *     ``condition``; a response never holds both levels. ``value`` is pooled: ``errors``
         *     over ``reference_units`` across every item, as a percent. ``sample_count`` against
         *     ``expected_sample_count`` is how much of the benchmark was scored, and
         *     ``benchmark_version`` is the version of its datasets.
         *
         *     A model's rows come from its newest version with a completed sweep of every
         *     condition, so it keeps its previous scores until the last condition finishes and is
         *     not listed for a benchmark it has never finished. A sweep scored under more than one
         *     metric version has a row for each. The rows are cached for every caller; what each
         *     caller may see is decided after.
         */
        get: operations["get_quality_v3__modality__quality_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/s2s/simulations": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /**
         * Enqueue Simulation
         * @description Queue one simulation for fetching. Sending one that's still queued does nothing.
         *
         *     Its provider and model must name an S2S model in the registry.
         */
        post: operations["enqueue_simulation_v3_s2s_simulations_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/s2s/simulations/{simulation_id}/failure": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /**
         * Fail Simulation
         * @description Record that a queued simulation's call failed. One that isn't queued is ignored.
         */
        post: operations["fail_simulation_v3_s2s_simulations__simulation_id__failure_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/s2s/results": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * List Results
         * @description The newest fetched scores, one row per simulation and metric. ``limit`` counts rows.
         */
        get: operations["list_results_v3_s2s_results_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/s2s/scores": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Scores
         * @description One row per model, benchmark and metric: stats over the window's calls, every
         *     caller condition together.
         *
         *     ``breakdown=condition`` returns one row per condition instead, each naming its
         *     ``condition``; a response never holds both levels. A benchmark is a test set without
         *     its version, which is ``benchmark_version``. A call counts toward a metric only if it
         *     has a score for it, so ``sample_count`` differs between a model's metrics.
         *     ``InterruptionYielded`` and ``BackchannelContinued`` count only the calls where the
         *     interruption cue landed. A call counts once its scores have all been fetched. The
         *     rows are cached for every caller; what each caller may see is decided after.
         */
        get: operations["get_scores_v3_s2s_scores_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/s2s/scores/points": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Score Points
         * @description Every model's *metric* on *benchmark* over the window, as points for a chart.
         *
         *     There is one point per model, benchmark version and UTC day, over that day's calls
         *     with every caller condition together. A point is the mean, or with ``statistic`` a
         *     percentile or the maximum. The calls that count are the ones
         *     ``/s2s/scores`` counts, and a day with none has no point. The window's first day is
         *     whole, so it starts at that day's UTC midnight.
         */
        get: operations["get_score_points_v3_s2s_scores_points_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/{modality}/sweeps": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Sweeps
         * @description One row per sweep of the modality, oldest first, finished or not.
         *
         *     ``result_count`` items have run, ``queued_count`` are still to run and
         *     ``gave_up_count`` ran out of tries. A sweep with ``completed_at`` set has nothing
         *     left to run. A model has a sweep per dataset for each of its versions, so an old
         *     version's sweeps are listed too.
         */
        get: operations["get_sweeps_v3__modality__sweeps_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v3/{modality}/sweeps/{sweep_id}/items": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Get Sweep Items
         * @description Every item of a sweep in sample and voice order, the ones that haven't run included.
         *
         *     A ``done`` item has the transcript, the timings, each metric's ``scores`` and, for
         *     TTS, the ``audio_uri`` of the audio the model made. For STT the transcript is the
         *     model's. For TTS it is what the model's audio was heard to say. A ``queued`` item
         *     hasn't run yet or is waiting to retry, and a ``gave_up`` item ran out of tries.
         */
        get: operations["get_sweep_items_v3__modality__sweeps__sweep_id__items_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/mock/{platform}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Call Tools */
        post: operations["call_tools_mock__platform__post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/mock/{platform}/{tool}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Call Tool */
        post: operations["call_tool_mock__platform___tool__post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/llm/{provider}/session": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Create Session */
        post: operations["create_session_llm__provider__session_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/llm/{provider}/chat": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Chat */
        post: operations["chat_llm__provider__chat_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
}
export type webhooks = Record<string, never>;
export interface components {
    schemas: {
        /**
         * AdminBenchmarkCreate
         * @description POST body for /v1/admin/benchmarks.
         */
        AdminBenchmarkCreate: {
            /** Slug */
            slug: string;
            modality: components["schemas"]["Benchmark"];
            /** Name */
            name: string;
            /**
             * Visibility
             * @default coval
             * @enum {string}
             */
            visibility: "public" | "partner" | "coval";
        };
        /**
         * AdminBenchmarkDatasetPut
         * @description PUT body for a benchmark's dataset; a null condition is its one unconditioned dataset.
         */
        AdminBenchmarkDatasetPut: {
            /** Condition */
            condition?: string | null;
        };
        /**
         * AdminBenchmarkPatch
         * @description PATCH body for /v1/admin/benchmarks/{slug}.
         */
        AdminBenchmarkPatch: {
            /**
             * Visibility
             * @enum {string}
             */
            visibility: "public" | "partner" | "coval";
        };
        /**
         * AdminBenchmarksResponse
         * @description Response schema for GET /v1/admin/benchmarks.
         */
        AdminBenchmarksResponse: {
            /** Benchmarks */
            benchmarks: components["schemas"]["RegisteredBenchmark"][];
        };
        /**
         * AdminChangeOut
         * @description One history row, embedded under its model. ``old`` is NULL on create.
         */
        AdminChangeOut: {
            /** Id */
            id: number;
            /** Old */
            old?: {
                [key: string]: unknown;
            } | null;
            /** New */
            new: {
                [key: string]: unknown;
            };
            /** Changed By User Id */
            changed_by_user_id?: string | null;
            /** Changed By Org Id */
            changed_by_org_id?: string | null;
            /** Changed By Email */
            changed_by_email?: string | null;
            /**
             * Changed At
             * Format: date-time
             */
            changed_at: string;
        };
        /**
         * AdminCompaniesResponse
         * @description Response schema for GET /v1/admin/companies.
         */
        AdminCompaniesResponse: {
            /** Companies */
            companies: components["schemas"]["Company"][];
        };
        /**
         * AdminCompanyCreate
         * @description POST body for /v1/admin/companies.
         */
        AdminCompanyCreate: {
            /** Slug */
            slug: string;
            /** Name */
            name: string;
        };
        /**
         * AdminCompanyOrgPut
         * @description PUT body for /v1/admin/companies/{slug}/org.
         */
        AdminCompanyOrgPut: {
            /** Org Id */
            org_id: string;
        };
        /**
         * AdminHealthResponse
         * @description Response schema for GET /v1/admin/provider-health.
         */
        AdminHealthResponse: {
            /** Models */
            models: components["schemas"]["AdminModelHealthOut"][];
        };
        /**
         * AdminModelCreate
         * @description POST body for /v1/admin/models. The defaults land the model Hidden.
         *
         *     ``visibility`` is the level. ``published`` is the older way to say public or
         *     partner, and is only read when ``visibility`` is left out.
         */
        AdminModelCreate: {
            modality: components["schemas"]["Benchmark"];
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Voice */
            voice?: string | null;
            /**
             * Voices
             * @default []
             */
            voices: components["schemas"]["Voice"][];
            /** Creator */
            creator?: string | null;
            /** @default official-api */
            source: components["schemas"]["Source"];
            /** @default proprietary */
            licensing: components["schemas"]["Licensing"];
            /**
             * On Prem
             * @default false
             */
            on_prem: boolean;
            /** Region */
            region?: ("us" | "eu" | "asia") | null;
            /**
             * Arena Enabled
             * @default true
             */
            arena_enabled: boolean;
            /** Latency */
            latency?: boolean | null;
            /** Quality */
            quality?: boolean | null;
            /** Collected */
            collected?: boolean | null;
            /** Visibility */
            visibility?: ("public" | "partner" | "coval") | null;
            /**
             * Tags
             * @default []
             */
            tags: string[];
            /** Color */
            color?: string | null;
            /** Display Name */
            display_name?: string | null;
            architecture?: components["schemas"]["Architecture"] | null;
            orchestration?: components["schemas"]["Orchestration"] | null;
            /**
             * Published
             * @default false
             */
            published: boolean;
        };
        /**
         * AdminModelHealthOut
         * @description One model's latency probes over the last 24 hours.
         */
        AdminModelHealthOut: {
            /** Model Id */
            model_id: number;
            /** Modality */
            modality: string;
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Healthy */
            healthy: boolean;
            /** Probe Count */
            probe_count: number;
            /** Failed Count */
            failed_count: number;
            /**
             * Last Probe At
             * Format: date-time
             */
            last_probe_at: string;
            /** Last Success At */
            last_success_at: string | null;
            last_failure: components["schemas"]["AdminProbeFailureOut"] | null;
        };
        /**
         * AdminModelOut
         * @description A registered model with full state, provenance, and recent history.
         */
        AdminModelOut: {
            /** Id */
            id: number;
            modality: components["schemas"]["Benchmark"];
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Voice */
            voice?: string | null;
            /**
             * Voices
             * @default []
             */
            voices: components["schemas"]["Voice"][];
            /** Creator */
            creator?: string | null;
            source: components["schemas"]["Source"];
            licensing: components["schemas"]["Licensing"];
            /** On Prem */
            on_prem: boolean;
            /** Region */
            region?: ("us" | "eu" | "asia") | null;
            /** Arena Enabled */
            arena_enabled: boolean;
            /** Latency */
            latency: boolean;
            /** Quality */
            quality: boolean;
            /** Collected */
            collected: boolean;
            /**
             * Visibility
             * @enum {string}
             */
            visibility: "public" | "partner" | "coval";
            /** Published */
            published: boolean;
            /**
             * Tags
             * @default []
             */
            tags: string[];
            /** Color */
            color?: string | null;
            /** Display Name */
            display_name?: string | null;
            architecture?: components["schemas"]["Architecture"] | null;
            orchestration?: components["schemas"]["Orchestration"] | null;
            /** Version */
            version: number;
            /** Price Usd */
            price_usd?: number | null;
            /** Updated By User Id */
            updated_by_user_id?: string | null;
            /** Updated By Email */
            updated_by_email?: string | null;
            /**
             * Updated At
             * Format: date-time
             */
            updated_at: string;
            /**
             * History
             * @default []
             */
            history: components["schemas"]["AdminChangeOut"][];
        };
        /**
         * AdminModelPatch
         * @description PATCH body for /v1/admin/models/{id}, which also takes the older ``published``.
         */
        AdminModelPatch: {
            /** Provider */
            provider?: string | null;
            /** Model */
            model?: string | null;
            /** Voice */
            voice?: string | null;
            /** Voices */
            voices?: components["schemas"]["Voice"][] | null;
            /** Creator */
            creator?: string | null;
            source?: components["schemas"]["Source"] | null;
            licensing?: components["schemas"]["Licensing"] | null;
            /** On Prem */
            on_prem?: boolean | null;
            /** Region */
            region?: ("us" | "eu" | "asia") | null;
            /** Arena Enabled */
            arena_enabled?: boolean | null;
            /** Latency */
            latency?: boolean | null;
            /** Quality */
            quality?: boolean | null;
            /** Collected */
            collected?: boolean | null;
            /** Visibility */
            visibility?: ("public" | "partner" | "coval") | null;
            /** Tags */
            tags?: string[] | null;
            /** Color */
            color?: string | null;
            /** Display Name */
            display_name?: string | null;
            architecture?: components["schemas"]["Architecture"] | null;
            orchestration?: components["schemas"]["Orchestration"] | null;
            /** Version */
            version?: number | null;
            /** Price Usd */
            price_usd?: number | null;
            /** Published */
            published?: boolean | null;
        };
        /**
         * AdminModelUpdateResponse
         * @description PATCH response: the updated model plus warnings a rename leaves behind.
         */
        AdminModelUpdateResponse: {
            model: components["schemas"]["AdminModelOut"];
            /**
             * Warnings
             * @default []
             */
            warnings: string[];
        };
        /**
         * AdminModelsResponse
         * @description Response schema for GET /v1/admin/models.
         */
        AdminModelsResponse: {
            /** Models */
            models: components["schemas"]["AdminModelOut"][];
        };
        /**
         * AdminProbeFailureOut
         * @description A model's latest failed probe.
         */
        AdminProbeFailureOut: {
            /**
             * At
             * Format: date-time
             */
            at: string;
            /**
             * Kind
             * @enum {string}
             */
            kind: "auth" | "credit" | "rate_limit" | "timeout" | "other";
            /**
             * Origin
             * @enum {string}
             */
            origin: "provider" | "runner";
            /** Status Code */
            status_code: number | null;
            /** Error */
            error: string;
        };
        /**
         * AdminRunCreate
         * @description One run to start. A list left out means everything the test set lists.
         *
         *     The model is named by ``model_id`` or by ``model`` as ``provider/name``, never both.
         *     ``sample`` is how many test cases to run; left out runs them all.
         */
        AdminRunCreate: {
            /** Model Id */
            model_id?: number | null;
            /** Model */
            model?: string | null;
            /** Test Set */
            test_set: string;
            /** Personas */
            personas?: string[] | null;
            /** Metrics */
            metrics?: string[] | null;
            /** Sample */
            sample?: number | null;
            /**
             * Force
             * @default false
             */
            force: boolean;
        };
        /**
         * AdminRunOut
         * @description The run that was started.
         */
        AdminRunOut: {
            /** Execution */
            execution: string;
            /** Model */
            model: string;
            /** Test Set */
            test_set: string;
            /** Personas */
            personas: string[];
            /** Metrics */
            metrics: string[];
            /** Started By */
            started_by: string | null;
        };
        /**
         * AggregatesByDatasetResponse
         * @description Response schema for GET /v1/results/aggregates/by-dataset.
         *
         *     One block per dataset with data in the window, sorted by dataset id.
         *     Series are deliberately absent: per-dataset timelines would multiply the
         *     payload by the dataset count and nothing consumes them batched — the
         *     single-dataset endpoint serves that long tail. ``primary_dataset`` is the
         *     dataset the board's headline reads; None for boards without one.
         */
        AggregatesByDatasetResponse: {
            /**
             * Benchmark
             * @enum {string}
             */
            benchmark: "STT" | "TTS" | "S2S" | "LLM";
            /**
             * Window
             * @enum {string}
             */
            window: "24h" | "7d" | "30d";
            /** Primary Dataset */
            primary_dataset?: string | null;
            /** Blocks */
            blocks: components["schemas"]["DatasetAggregates"][];
            snapshot?: components["schemas"]["DashboardSnapshot"] | null;
        };
        /**
         * AggregatesResponse
         * @description Response schema for GET /v1/results/aggregates.
         *
         *     Wraps and returns all our ModelStatEntry and SeriesPoint data for a time
         *     window. ``dataset`` echoes the dataset the blocks were computed over
         *     ('__all__' = pooled across datasets); ``datasets`` lists the dataset ids
         *     with data in the window. ``primary_dataset`` is the dataset the board's
         *     headline reads; None for boards without one.
         */
        AggregatesResponse: {
            /**
             * Benchmark
             * @enum {string}
             */
            benchmark: "STT" | "TTS" | "S2S" | "LLM";
            /**
             * Window
             * @enum {string}
             */
            window: "24h" | "7d" | "30d";
            /** Dataset */
            dataset: string;
            /** Datasets */
            datasets: string[];
            /** Primary Dataset */
            primary_dataset?: string | null;
            /** Model Stats */
            model_stats: components["schemas"]["ModelStatEntry"][];
            /** Series */
            series: components["schemas"]["SeriesPoint"][];
            snapshot?: components["schemas"]["DashboardSnapshot"] | null;
        };
        /**
         * Architecture
         * @description How an S2S agent makes speech: one model, or speech-to-text, an LLM and text-to-speech.
         * @enum {string}
         */
        Architecture: "speech-to-speech" | "cascaded";
        /**
         * Benchmark
         * @description Which benchmark a model or result belongs to.
         * @enum {string}
         */
        Benchmark: "STT" | "TTS" | "S2S" | "LLM";
        /** BenchmarkDataset */
        BenchmarkDataset: {
            /** Dataset Id */
            dataset_id: string;
            /** Condition */
            condition: string | null;
        };
        /**
         * CallFailure
         * @description What Corral says went wrong with a call.
         */
        CallFailure: {
            /** Failure */
            failure: string;
        };
        /** ChatRequest */
        ChatRequest: {
            /** Model */
            model: string;
            /** Messages */
            messages: {
                [key: string]: unknown;
            }[];
            /** Simulation Id */
            simulation_id?: string | null;
            /** Stream */
            stream?: boolean | null;
        };
        /**
         * CompaniesResponse
         * @description Response schema for GET /v3/companies.
         */
        CompaniesResponse: {
            /** Companies */
            companies: components["schemas"]["CompanyOut"][];
        };
        /** Company */
        Company: {
            /** Slug */
            slug: string;
            /** Name */
            name: string;
            /** Org Id */
            org_id: string | null;
            /** Updated By User Id */
            updated_by_user_id: string | null;
            /** Updated By Org Id */
            updated_by_org_id?: string | null;
            /** Updated By Email */
            updated_by_email: string | null;
            /**
             * Updated At
             * Format: date-time
             */
            updated_at: string;
        };
        /**
         * CompanyOut
         * @description A company on ``/v3``. The fields after ``name`` are null unless coval staff ask.
         */
        CompanyOut: {
            /** Slug */
            slug: string;
            /** Name */
            name: string;
            /** Org Id */
            org_id?: string | null;
            /** Updated By Org */
            updated_by_org?: string | null;
            /** Updated At */
            updated_at?: string | null;
        };
        /** DashboardMaterialization */
        DashboardMaterialization: {
            /** Refreshed At */
            refreshed_at?: string | null;
            /**
             * Stale
             * @default false
             */
            stale: boolean;
        };
        /** DashboardSnapshot */
        DashboardSnapshot: {
            /** Generation */
            generation: number;
            /**
             * As Of
             * Format: date-time
             */
            as_of: string;
            /**
             * Published At
             * Format: date-time
             */
            published_at: string;
            /** Definition Revision */
            definition_revision: number;
            /** Stale */
            stale: boolean;
        };
        /**
         * DatasetAggregates
         * @description Per-model stats for one dataset — one block of the by-dataset response.
         */
        DatasetAggregates: {
            /** Dataset */
            dataset: string;
            /** Model Stats */
            model_stats: components["schemas"]["ModelStatEntry"][];
            persona?: components["schemas"]["DatasetPersona"] | null;
        };
        /**
         * DatasetPersona
         * @description The caller persona a dataset was run with, as declared in the runner's registry.
         */
        DatasetPersona: {
            /** Slug */
            slug: string;
            /** Label */
            label: string;
            /** Description */
            description: string;
            /** Order */
            order: number;
            /**
             * Anchor
             * @enum {string}
             */
            anchor: "latency" | "judge";
        };
        /**
         * ErrorOut
         * @description What went wrong with a ``/v3`` request.
         */
        ErrorOut: {
            /** Code */
            code: string;
            /** Message */
            message: string;
            /** Param */
            param?: string | null;
        };
        /**
         * ErrorResponse
         * @description The body of every ``/v3`` error.
         */
        ErrorResponse: {
            error: components["schemas"]["ErrorOut"];
        };
        /**
         * Gender
         * @description Perceived gender of a voice — an editorial label, not ground truth.
         *
         *     Provider metadata is too uneven to encode provenance: Hume tags every stock
         *     voice, OpenAI publishes none. Four providers here are API-confirmed
         *     (cartesia, hume, xai, lmnt); the rest are our own listening.
         * @enum {string}
         */
        Gender: "female" | "male";
        /** HTTPValidationError */
        HTTPValidationError: {
            /** Detail */
            detail?: components["schemas"]["ValidationError"][];
        };
        /**
         * LatencyOut
         * @description One model's latency on one metric over a time range. TTS adds the two parts of TTFA.
         */
        LatencyOut: {
            /** Model Id */
            model_id: number;
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /**
             * Unit
             * @default milliseconds
             * @constant
             */
            unit: "milliseconds";
            /** Min */
            min?: number | null;
            /** P25 */
            p25?: number | null;
            /** P50 */
            p50?: number | null;
            /** P75 */
            p75?: number | null;
            /** P90 */
            p90?: number | null;
            /** P95 */
            p95?: number | null;
            /** Max */
            max?: number | null;
            /** Mean */
            mean?: number | null;
            /** Sample Count */
            sample_count: number;
            /**
             * Metric
             * @enum {string}
             */
            metric: "TTFT" | "TTFS" | "TTFA" | "TTFARoundtrip" | "TTFALeadingSilence";
            /** Failed Count */
            failed_count: number;
        };
        /**
         * LatencyPointOut
         * @description One model's latency at one point in time. A null value means every probe failed.
         */
        LatencyPointOut: {
            /** Model Id */
            model_id: number;
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /**
             * Scheduled At
             * Format: date-time
             */
            scheduled_at: string;
            /** Value */
            value: number | null;
        };
        /**
         * LatencyPointsResponse
         * @description Response schema for GET /v3/{modality}/latency/points.
         */
        LatencyPointsResponse: {
            /**
             * Metric
             * @enum {string}
             */
            metric: "TTFT" | "TTFS" | "TTFA";
            /**
             * Statistic
             * @default default
             * @enum {string}
             */
            statistic: "default" | "p25" | "p50" | "p75" | "p90" | "p95" | "p100";
            /**
             * Unit
             * @default milliseconds
             * @constant
             */
            unit: "milliseconds";
            /** Bucket Seconds */
            bucket_seconds: number;
            /** Points */
            points: components["schemas"]["LatencyPointOut"][];
        };
        /**
         * LatencyResponse
         * @description Response schema for GET /v3/{modality}/latency.
         */
        LatencyResponse: {
            /** Latency */
            latency: components["schemas"]["LatencyOut"][];
        };
        /**
         * LeaderboardEntry
         * @description A single entry in the leaderboard response.
         */
        LeaderboardEntry: {
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Avg */
            avg: number;
            /** P50 */
            p50: number;
            /** P95 */
            p95: number;
            /** N */
            n: number;
            /**
             * Insufficient Samples
             * @default false
             */
            insufficient_samples: boolean;
        };
        /**
         * LeaderboardResponse
         * @description Response schema for GET /v1/leaderboard.
         */
        LeaderboardResponse: {
            /**
             * Metric
             * @enum {string}
             */
            metric: "WER" | "TTFA" | "TTFT" | "TTFS" | "V2V";
            /**
             * Window
             * @enum {string}
             */
            window: "24h" | "7d" | "30d";
            /** Entries */
            entries: components["schemas"]["LeaderboardEntry"][];
            snapshot?: components["schemas"]["DashboardSnapshot"] | null;
        };
        /**
         * Licensing
         * @description Whether the model's weights are openly available.
         * @enum {string}
         */
        Licensing: "proprietary" | "open-weight";
        /**
         * Metric
         * @description Canonical metric identifiers as stored in ``results.metric_type``.
         * @enum {string}
         */
        Metric: "WER" | "TTFT" | "TTFS" | "TTFA" | "TTFARoundtrip" | "TTFALeadingSilence" | "RTF" | "AudioToFinal" | "V2V" | "CorralTurnLatency" | "InstructionFollowing" | "InterruptionRate" | "CallLength" | "ExpectedBehaviorAdherence" | "WorkflowAdherence" | "CharacterErrorRate" | "STT_TTS_CER" | "ToolCallCount" | "InterruptionCueLanded" | "InterruptionYielded" | "BackchannelContinued" | "RepliedAfterInterruption" | "StayedInRole" | "UsedCorrectedNumber" | "TaskCompleted" | "TaskSpokenBehavior" | "JudgeJev";
        /**
         * MetricOut
         * @description A metric on ``/v3``. Everything after ``visibility`` is null unless coval staff ask.
         */
        MetricOut: {
            /** Code */
            code: string;
            /** Display Name */
            display_name: string;
            /**
             * Visibility
             * @enum {string}
             */
            visibility: "public" | "partner" | "coval";
            /** Collected */
            collected?: boolean | null;
            /** Depends On */
            depends_on?: string | null;
            /** Retired */
            retired?: boolean | null;
            /** Shared With */
            shared_with?: string[] | null;
        };
        /**
         * MetricPatch
         * @description Request body for PATCH /v3/metrics/{code}. A field left out is not changed.
         */
        MetricPatch: {
            /** Visibility */
            visibility?: ("public" | "partner" | "coval") | null;
            /** Collected */
            collected?: boolean | null;
            /** Shared With */
            shared_with?: string[] | null;
        };
        /**
         * MetricsResponse
         * @description Response schema for GET /v3/metrics.
         */
        MetricsResponse: {
            /** Metrics */
            metrics: components["schemas"]["MetricOut"][];
        };
        /**
         * ModelCreate
         * @description POST body for /v3/models. The defaults land the model unpublished.
         *
         *     ``collected`` is whether it runs at all. For STT and TTS, ``latency`` puts it in the
         *     latency probe and ``quality`` in the quality runs. A switch left out is on.
         */
        ModelCreate: {
            modality: components["schemas"]["Benchmark"];
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Voice */
            voice?: string | null;
            /**
             * Voices
             * @default []
             */
            voices: components["schemas"]["Voice"][];
            /** Creator */
            creator?: string | null;
            /** @default official-api */
            source: components["schemas"]["Source"];
            /** @default proprietary */
            licensing: components["schemas"]["Licensing"];
            /**
             * On Prem
             * @default false
             */
            on_prem: boolean;
            /** Region */
            region?: ("us" | "eu" | "asia") | null;
            /**
             * Arena Enabled
             * @default true
             */
            arena_enabled: boolean;
            /** Latency */
            latency?: boolean | null;
            /** Quality */
            quality?: boolean | null;
            /** Collected */
            collected?: boolean | null;
            /**
             * Visibility
             * @default partner
             * @enum {string}
             */
            visibility: "public" | "partner" | "coval";
            /**
             * Tags
             * @default []
             */
            tags: string[];
            /** Color */
            color?: string | null;
            /** Display Name */
            display_name?: string | null;
            architecture?: components["schemas"]["Architecture"] | null;
            orchestration?: components["schemas"]["Orchestration"] | null;
        };
        /**
         * ModelInfo
         * @description A single model entry under a provider, with admin-disabled flag.
         */
        ModelInfo: {
            /** Model */
            model: string;
            /**
             * Disabled
             * @default false
             */
            disabled: boolean;
            /**
             * Early Access
             * @default false
             */
            early_access: boolean;
            /**
             * Tags
             * @default []
             */
            tags: components["schemas"]["ModelTagOut"][];
            /** Color */
            color?: string | null;
            /** Display Name */
            display_name?: string | null;
        };
        /**
         * ModelOut
         * @description A model on ``/v3``. The fields after ``collected`` are null unless coval staff ask.
         */
        ModelOut: {
            /** Id */
            id: number;
            modality: components["schemas"]["Benchmark"];
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Display Name */
            display_name?: string | null;
            /** Creator */
            creator?: string | null;
            /**
             * Tags
             * @default []
             */
            tags: string[];
            /** Color */
            color?: string | null;
            source: components["schemas"]["Source"];
            licensing: components["schemas"]["Licensing"];
            /** On Prem */
            on_prem: boolean;
            /** Region */
            region?: ("us" | "eu" | "asia") | null;
            architecture?: components["schemas"]["Architecture"] | null;
            orchestration?: components["schemas"]["Orchestration"] | null;
            /** Version */
            version: number;
            /** Price Usd */
            price_usd?: number | null;
            /**
             * Visibility
             * @enum {string}
             */
            visibility: "public" | "partner" | "coval";
            /** Latency */
            latency: boolean;
            /** Quality */
            quality: boolean;
            /** Collected */
            collected: boolean;
            /** Arena Enabled */
            arena_enabled?: boolean | null;
            /** Voice */
            voice?: string | null;
            /** Voices */
            voices?: components["schemas"]["Voice"][] | null;
            /** Updated By Org */
            updated_by_org?: string | null;
            /** Updated At */
            updated_at?: string | null;
        };
        /**
         * ModelPatch
         * @description PATCH body for /v3/models/{id}; absent fields stay unchanged.
         *
         *     ``color`` null returns the model to the site's built-in palette; ``display_name``
         *     null returns it to the site's built-in label. ``version`` only moves up by one.
         *     ``price_usd`` is per hour of audio for STT and per 1M characters for TTS; null clears it.
         */
        ModelPatch: {
            /** Provider */
            provider?: string | null;
            /** Model */
            model?: string | null;
            /** Voice */
            voice?: string | null;
            /** Voices */
            voices?: components["schemas"]["Voice"][] | null;
            /** Creator */
            creator?: string | null;
            source?: components["schemas"]["Source"] | null;
            licensing?: components["schemas"]["Licensing"] | null;
            /** On Prem */
            on_prem?: boolean | null;
            /** Region */
            region?: ("us" | "eu" | "asia") | null;
            /** Arena Enabled */
            arena_enabled?: boolean | null;
            /** Latency */
            latency?: boolean | null;
            /** Quality */
            quality?: boolean | null;
            /** Collected */
            collected?: boolean | null;
            /** Visibility */
            visibility?: ("public" | "partner" | "coval") | null;
            /** Tags */
            tags?: string[] | null;
            /** Color */
            color?: string | null;
            /** Display Name */
            display_name?: string | null;
            architecture?: components["schemas"]["Architecture"] | null;
            orchestration?: components["schemas"]["Orchestration"] | null;
            /** Version */
            version?: number | null;
            /** Price Usd */
            price_usd?: number | null;
        };
        /**
         * ModelStatEntry
         * @description Per-(provider, model, metric_type) aggregate stats.
         *
         *     Lets us compute the stats server-side and just send the summaries.
         */
        ModelStatEntry: {
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Metric Type */
            metric_type: string;
            /** Avg Value */
            avg_value: number;
            /** Stddev Value */
            stddev_value: number;
            /** P25 */
            p25: number;
            /** P50 */
            p50: number;
            /** P75 */
            p75: number;
            /** P90 */
            p90: number;
            /** P95 */
            p95: number;
            /** Min Value */
            min_value: number;
            /** Max Value */
            max_value: number;
            /** Sample Count */
            sample_count: number;
            /**
             * Insufficient Samples
             * @default false
             */
            insufficient_samples: boolean;
            /** Wer Insertions Pct */
            wer_insertions_pct?: number | null;
            /** Wer Deletions Pct */
            wer_deletions_pct?: number | null;
            /** Wer Substitutions Pct */
            wer_substitutions_pct?: number | null;
        };
        /**
         * ModelTagOut
         * @description A faceted filter tag: its category, raw value, and display label.
         */
        ModelTagOut: {
            category: components["schemas"]["TagCategory"];
            /** Value */
            value: string;
            /** Label */
            label: string;
        };
        /**
         * ModelUpdateResponse
         * @description PATCH /v3/models/{id} response: the updated model plus warnings a rename leaves behind.
         */
        ModelUpdateResponse: {
            model: components["schemas"]["ModelOut"];
            /**
             * Warnings
             * @default []
             */
            warnings: string[];
        };
        /**
         * ModelsResponse
         * @description Response schema for GET /v3/models.
         */
        ModelsResponse: {
            /** Models */
            models: components["schemas"]["ModelOut"][];
        };
        /**
         * Orchestration
         * @description Who runs an S2S agent's turn-taking and tools: our harness, or a hosted platform.
         * @enum {string}
         */
        Orchestration: "harness" | "platform";
        /**
         * ProbeOut
         * @description One probe of a model. Timings are milliseconds and null when not measured.
         *
         *     A failed probe has its ``error``, the ``status_code`` if the provider sent one, and
         *     a ``failure_origin`` of ``provider`` or ``runner``.
         */
        ProbeOut: {
            /**
             * Scheduled At
             * Format: date-time
             */
            scheduled_at: string;
            /**
             * Sent At
             * Format: date-time
             */
            sent_at: string;
            /** Voice */
            voice: string | null;
            /**
             * Status
             * @enum {string}
             */
            status: "succeeded" | "failed";
            /** Ttft Ms */
            ttft_ms: number | null;
            /** Ttfs Ms */
            ttfs_ms: number | null;
            /** Ttfa Ms */
            ttfa_ms: number | null;
            /** Error */
            error: string | null;
            /** Failure Origin */
            failure_origin: ("provider" | "runner") | null;
            /** Status Code */
            status_code: number | null;
        };
        /**
         * ProbesResponse
         * @description Response schema for GET /v3/{modality}/latency/probes.
         */
        ProbesResponse: {
            /** Probes */
            probes: components["schemas"]["ProbeOut"][];
        };
        /**
         * ProviderInfo
         * @description Information about a single provider's models.
         */
        ProviderInfo: {
            /** Provider */
            provider: string;
            /** Models */
            models: components["schemas"]["ModelInfo"][];
            /** Modes */
            modes?: string[] | null;
        };
        /**
         * ProvidersResponse
         * @description Response schema for GET /v1/providers.
         */
        ProvidersResponse: {
            /** Stt */
            stt: components["schemas"]["ProviderInfo"][];
            /** Tts */
            tts: components["schemas"]["ProviderInfo"][];
            /** S2S */
            s2s: components["schemas"]["ProviderInfo"][];
            /** Llm */
            llm: components["schemas"]["ProviderInfo"][];
            /** Tag Categories */
            tag_categories: components["schemas"]["TagCategoryOut"][];
        };
        /**
         * QualityOut
         * @description One model's score on a benchmark, pooled over every scored item. ``condition`` is set
         *     only on a per-condition row.
         */
        QualityOut: {
            /** Model Id */
            model_id: number;
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Model Version */
            model_version: number;
            /** Benchmark */
            benchmark: string;
            /** Benchmark Version */
            benchmark_version: string;
            /** Condition */
            condition: string | null;
            /** Metric */
            metric: string;
            /** Metric Version */
            metric_version: string;
            /** Value */
            value: number | null;
            /**
             * Unit
             * @default percent
             * @constant
             */
            unit: "percent";
            /** Errors */
            errors: number;
            /** Reference Units */
            reference_units: number;
            /** Sample Count */
            sample_count: number;
            /** Expected Sample Count */
            expected_sample_count: number;
            /**
             * Measured At
             * Format: date-time
             */
            measured_at: string;
        };
        /**
         * QualityResponse
         * @description Response schema for GET /v3/{modality}/quality.
         */
        QualityResponse: {
            /** Quality */
            quality: components["schemas"]["QualityOut"][];
        };
        /** RegisteredBenchmark */
        RegisteredBenchmark: {
            /** Slug */
            slug: string;
            /** Modality */
            modality: string;
            /** Name */
            name: string;
            /**
             * Visibility
             * @enum {string}
             */
            visibility: "public" | "partner" | "coval";
            /** Datasets */
            datasets: components["schemas"]["BenchmarkDataset"][];
            /** Updated By User Id */
            updated_by_user_id: string;
            /** Updated By Email */
            updated_by_email: string | null;
            /**
             * Updated At
             * Format: date-time
             */
            updated_at: string;
        };
        /** ResultComponentOut */
        ResultComponentOut: {
            /** Value */
            value: number;
            /** Unit */
            unit: string;
        };
        /** ResultV2Out */
        ResultV2Out: {
            /** Metric Type */
            metric_type: string;
            /** Metric Version */
            metric_version: string;
            /** Value */
            value: number;
            /** Unit */
            unit: string;
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Voice */
            voice: string | null;
            /**
             * Benchmark
             * @enum {string}
             */
            benchmark: "STT" | "TTS" | "S2S" | "LLM";
            /** Dataset Id */
            dataset_id: string;
            /**
             * Captured At
             * Format: date-time
             */
            captured_at: string;
            /** Components */
            components?: {
                [key: string]: components["schemas"]["ResultComponentOut"];
            };
        };
        /** ResultsV2Response */
        ResultsV2Response: {
            /** Results */
            results: components["schemas"]["ResultV2Out"][];
            /** Next Cursor */
            next_cursor: string | null;
        };
        /**
         * RunOut
         * @description API response schema for a benchmark run row.
         */
        RunOut: {
            /** Id */
            id: number;
            /**
             * Started At
             * Format: date-time
             */
            started_at: string;
            /** Finished At */
            finished_at: string | null;
            /**
             * Status
             * @enum {string}
             */
            status: "RUNNING" | "SUCCEEDED" | "PARTIAL" | "FAILED";
            /** Dataset Id */
            dataset_id: string;
            /** Dataset Sha256 */
            dataset_sha256: string;
            /** Error */
            error: string | null;
        };
        /**
         * RunsResponse
         * @description Response schema for GET /v1/runs.
         */
        RunsResponse: {
            /** Runs */
            runs: components["schemas"]["RunOut"][];
            /** Next Before */
            next_before?: number | null;
        };
        /**
         * S2SResultOut
         * @description One metric Coval scored for a simulation.
         */
        S2SResultOut: {
            /** Simulation Id */
            simulation_id: string;
            /**
             * Metric
             * @description Our name for the metric, with the value on our scale.
             */
            metric: string;
            /** Value */
            value: number;
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Test Set */
            test_set: string;
            /** Test Case */
            test_case: string;
            /** Persona */
            persona: string;
            /**
             * Started At
             * Format: date-time
             */
            started_at: string;
            /**
             * Fetched At
             * Format: date-time
             */
            fetched_at: string;
        };
        /**
         * S2SResultsResponse
         * @description Response schema for GET /v3/s2s/results.
         */
        S2SResultsResponse: {
            /** Results */
            results: components["schemas"]["S2SResultOut"][];
        };
        /**
         * S2SSampleAudioOut
         * @description A freshly signed URL for one recording, with the moment it stops working.
         *
         *     Handed over as a body rather than a redirect: a browser cannot carry its
         *     early-access header through a cross-origin redirect to storage, so the caller
         *     fetches this with its proof and then points an audio element at ``url``.
         *     ``expires_at`` lets the caller re-ask before playing rather than after failing.
         */
        S2SSampleAudioOut: {
            /** Url */
            url: string;
            /**
             * Expires At
             * Format: date-time
             */
            expires_at: string;
        };
        /**
         * S2SSampleOut
         * @description One sample, filtered to the recordings this caller may see.
         */
        S2SSampleOut: {
            /** Schema Version */
            schema_version?: number | null;
            /** Sample Id */
            sample_id: string;
            /** Dataset Id */
            dataset_id?: string | null;
            /** Test Case Id */
            test_case_id: string;
            /** Test Set Id */
            test_set_id?: string | null;
            /** Persona Name */
            persona_name?: string | null;
            /** Transcript */
            transcript?: string | null;
            /** Recordings */
            recordings: components["schemas"]["S2SSampleRecordingOut"][];
        };
        /**
         * S2SSampleRecordingOut
         * @description One model's recording. ``audio_path`` is an API route, not a storage URL.
         */
        S2SSampleRecordingOut: {
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Audio Path */
            audio_path: string;
            /** Coval Run Id */
            coval_run_id: string;
            /** Sim Id */
            sim_id: string;
            /** Agent Id */
            agent_id?: string | null;
            /** Turns */
            turns?: components["schemas"]["S2SSampleTurnOut"][];
        };
        /**
         * S2SSampleTurnOut
         * @description One spoken turn of a sampled conversation.
         */
        S2SSampleTurnOut: {
            /** Index */
            index: number;
            /** Role */
            role: string;
            /** Content */
            content: string;
            /** Start Offset */
            start_offset?: number | null;
            /** End Offset */
            end_offset?: number | null;
        };
        /**
         * S2SScoreOut
         * @description One model's scores on one metric of a benchmark, over the calls in a time range.
         *     ``condition`` is set only on a per-condition row.
         */
        S2SScoreOut: {
            /** Model Id */
            model_id: number;
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Benchmark */
            benchmark: string;
            /** Benchmark Version */
            benchmark_version: string;
            /** Condition */
            condition: string | null;
            /** Metric */
            metric: string;
            /** Unit */
            unit: string;
            /** Mean */
            mean: number;
            /**
             * Stddev
             * @description Null when there is one call.
             */
            stddev: number | null;
            /** Min */
            min: number;
            /** P25 */
            p25: number;
            /** P50 */
            p50: number;
            /** P75 */
            p75: number;
            /** P90 */
            p90: number;
            /** P95 */
            p95: number;
            /** Max */
            max: number;
            /** Sample Count */
            sample_count: number;
        };
        /**
         * S2SScorePointOut
         * @description One model's score on one UTC day, over the day's calls.
         */
        S2SScorePointOut: {
            /** Model Id */
            model_id: number;
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Benchmark Version */
            benchmark_version: string;
            /**
             * Day
             * Format: date
             */
            day: string;
            /** Value */
            value: number;
            /** Sample Count */
            sample_count: number;
        };
        /**
         * S2SScorePointsResponse
         * @description Response schema for GET /v3/s2s/scores/points.
         */
        S2SScorePointsResponse: {
            /** Benchmark */
            benchmark: string;
            /** Metric */
            metric: string;
            /**
             * Statistic
             * @enum {string}
             */
            statistic: "mean" | "p50" | "p90" | "p95" | "max";
            /** Unit */
            unit: string;
            /** Points */
            points: components["schemas"]["S2SScorePointOut"][];
        };
        /**
         * S2SScoresResponse
         * @description Response schema for GET /v3/s2s/scores.
         */
        S2SScoresResponse: {
            /** Scores */
            scores: components["schemas"]["S2SScoreOut"][];
        };
        /**
         * SeriesPoint
         * @description Per-(provider, model, metric_type) distribution for one scheduled_at bucket.
         *
         *     Latency timelines render p50. WER renders error_sum / reference_word_sum;
         *     both sums add across buckets.
         */
        SeriesPoint: {
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Metric Type */
            metric_type: string;
            /**
             * Scheduled At
             * Format: date-time
             */
            scheduled_at: string;
            /** Min Value */
            min_value: number;
            /** P25 */
            p25: number;
            /** P50 */
            p50: number;
            /** P75 */
            p75: number;
            /** Max Value */
            max_value: number;
            /** Value Sum */
            value_sum: number;
            /** Sample Count */
            sample_count: number;
            /** Error Sum */
            error_sum?: number | null;
            /** Reference Word Sum */
            reference_word_sum?: number | null;
        };
        /**
         * Simulation
         * @description One simulation Corral started on Coval.
         */
        Simulation: {
            /** Simulation Id */
            simulation_id: string;
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Test Set */
            test_set: string;
            /** Test Case */
            test_case: string;
            /** Persona */
            persona: string;
            /**
             * Started At
             * Format: date-time
             */
            started_at: string;
        };
        /**
         * Source
         * @description Where the benchmarked endpoint lives: the creator's own API or an inference host.
         * @enum {string}
         */
        Source: "official-api" | "shared-inference" | "dedicated-inference";
        /**
         * SweepItemOut
         * @description One item of a sweep: a sample, and for TTS the voice it was spoken in.
         *
         *     A ``done`` item has what the model produced. A ``queued`` or ``gave_up`` item has
         *     ``tries_left`` and, if it has failed, ``last_error``.
         */
        SweepItemOut: {
            /** Sample Id */
            sample_id: string;
            /** Voice */
            voice: string | null;
            /**
             * Status
             * @enum {string}
             */
            status: "done" | "queued" | "gave_up";
            /** Transcript */
            transcript: string | null;
            timings: components["schemas"]["Timings"] | null;
            /** Audio Uri */
            audio_uri: string | null;
            /** Ran At */
            ran_at: string | null;
            /** Tries Left */
            tries_left: number | null;
            /** Last Error */
            last_error: string | null;
            /** Scores */
            scores: components["schemas"]["SweepScoreOut"][];
        };
        /**
         * SweepItemsResponse
         * @description Response schema for GET /v3/{modality}/sweeps/{sweep_id}/items.
         */
        SweepItemsResponse: {
            /** Items */
            items: components["schemas"]["SweepItemOut"][];
        };
        /**
         * SweepLatencyOut
         * @description One model's latency on one metric across its quality sweep.
         */
        SweepLatencyOut: {
            /** Model Id */
            model_id: number;
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /**
             * Unit
             * @default milliseconds
             * @constant
             */
            unit: "milliseconds";
            /** Min */
            min?: number | null;
            /** P25 */
            p25?: number | null;
            /** P50 */
            p50?: number | null;
            /** P75 */
            p75?: number | null;
            /** P90 */
            p90?: number | null;
            /** P95 */
            p95?: number | null;
            /** Max */
            max?: number | null;
            /** Mean */
            mean?: number | null;
            /** Sample Count */
            sample_count: number;
            /**
             * Metric
             * @enum {string}
             */
            metric: "TTFT" | "TTFS" | "TTFA";
        };
        /**
         * SweepLatencyResponse
         * @description Response schema for GET /v3/{modality}/latency/sweep.
         */
        SweepLatencyResponse: {
            /** Latency */
            latency: components["schemas"]["SweepLatencyOut"][];
        };
        /**
         * SweepOut
         * @description One sweep: a model version run over one version of a dataset.
         *
         *     ``benchmark`` and ``condition`` are null for a dataset no benchmark owns.
         */
        SweepOut: {
            /** Id */
            id: number;
            /** Model Id */
            model_id: number;
            /** Modality */
            modality: string;
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Model Version */
            model_version: number;
            /** Benchmark */
            benchmark: string | null;
            /** Condition */
            condition: string | null;
            /** Dataset Id */
            dataset_id: string;
            /** Dataset Version */
            dataset_version: string;
            /**
             * Created At
             * Format: date-time
             */
            created_at: string;
            /** Completed At */
            completed_at: string | null;
            /** Result Count */
            result_count: number;
            /** Queued Count */
            queued_count: number;
            /** Gave Up Count */
            gave_up_count: number;
        };
        /**
         * SweepScoreOut
         * @description One item's score on a metric, as error and reference counts.
         */
        SweepScoreOut: {
            /** Metric */
            metric: string;
            /** Metric Version */
            metric_version: string;
            /** Errors */
            errors: number;
            /** Reference Units */
            reference_units: number;
        };
        /**
         * SweepsResponse
         * @description Response schema for GET /v3/{modality}/sweeps.
         */
        SweepsResponse: {
            /** Sweeps */
            sweeps: components["schemas"]["SweepOut"][];
        };
        /**
         * TagCategory
         * @description Faceted leaderboard filters. Within a facet tags OR; across facets they AND.
         *
         *     TYPE/HOST/CREATOR are derived from registry columns and SOURCE/LICENSING/
         *     DEPLOYMENT from model attributes, all at the API boundary; FEATURES values
         *     and labels come from ``benchmarks_v2.tags``. ARCHITECTURE and ORCHESTRATION
         *     are S2S-only columns, absent from a model that leaves them unset.
         * @enum {string}
         */
        TagCategory: "type" | "host" | "creator" | "features" | "source" | "licensing" | "deployment" | "region" | "architecture" | "orchestration";
        /**
         * TagCategoryOut
         * @description A facet category's display metadata. Sent in display order.
         */
        TagCategoryOut: {
            category: components["schemas"]["TagCategory"];
            /** Label */
            label: string;
            /**
             * Provider Valued
             * @default false
             */
            provider_valued: boolean;
        };
        /**
         * TagOut
         * @description A FEATURES vocabulary entry.
         */
        TagOut: {
            /** Value */
            value: string;
            /**
             * Category
             * @constant
             */
            category: "features";
            /** Label */
            label: string;
        };
        /**
         * TagsResponse
         * @description Response schema for GET /v1/tags.
         */
        TagsResponse: {
            /** Tags */
            tags: components["schemas"]["TagOut"][];
        };
        /**
         * TimelinePoint
         * @description One compact chart point for a provider/model/metric bucket.
         */
        TimelinePoint: {
            /** Provider */
            provider: string;
            /** Model */
            model: string;
            /** Metric Type */
            metric_type: string;
            /**
             * Scheduled At
             * Format: date-time
             */
            scheduled_at: string;
            /** Value */
            value: number | null;
            /** Aggregation Method */
            aggregation_method?: ("mean" | "ratio" | "unavailable" | "percentile") | null;
            /** Sample Count */
            sample_count?: number | null;
            /**
             * Insufficient Samples
             * @default false
             */
            insufficient_samples: boolean;
        };
        /**
         * TimelineResponse
         * @description Response schema for GET /v1/results/timeline.
         */
        TimelineResponse: {
            /**
             * Benchmark
             * @enum {string}
             */
            benchmark: "STT" | "TTS" | "S2S" | "LLM";
            /**
             * Statistic
             * @default default
             * @enum {string}
             */
            statistic: "default" | "p50" | "p90" | "p95" | "p100";
            /** Metric Type */
            metric_type?: string | null;
            /** Precision */
            precision?: "exact" | null;
            /** Percentile Method */
            percentile_method?: "continuous" | null;
            /** Weighting */
            weighting?: "observation" | null;
            /** Window */
            window: ("24h" | "7d" | "30d") | null;
            /** Dataset */
            dataset: string;
            /** Points */
            points: components["schemas"]["TimelinePoint"][];
            /**
             * Aggregation
             * @default run
             * @enum {string}
             */
            aggregation: "run" | "average";
            /** Bucket Seconds */
            bucket_seconds?: number | null;
            /** Range Start */
            range_start?: string | null;
            /** Range End */
            range_end?: string | null;
            /** Latest Source At */
            latest_source_at?: string | null;
            snapshot?: components["schemas"]["DashboardSnapshot"] | null;
            materialization?: components["schemas"]["DashboardMaterialization"] | null;
        };
        /**
         * Timings
         * @description What a sweep item's provider call measured. The latency query reads these by name.
         */
        Timings: {
            /** Ttft Seconds */
            ttft_seconds?: number | null;
            /** Audio To Final Seconds */
            audio_to_final_seconds?: number | null;
            /** Ttfs Seconds */
            ttfs_seconds?: number | null;
            /** Ttfa Ms */
            ttfa_ms?: number | null;
        };
        /** ValidationError */
        ValidationError: {
            /** Location */
            loc: (string | number)[];
            /** Message */
            msg: string;
            /** Error Type */
            type: string;
            /** Input */
            input?: unknown;
            /** Context */
            ctx?: Record<string, never>;
        };
        /**
         * Voice
         * @description One speaker, as the provider addresses it.
         *
         *     ``id`` goes on the wire and is often an opaque UUID, so ``name`` keeps
         *     registry diffs readable. ``accent`` is recorded where known, not controlled.
         *
         *     Nothing pairs on ``gender`` yet: the arena synthesizes with the scalar
         *     ``RegisteredModel.voice``, which has no gender and for most models isn't
         *     even a pool member. Battles today are cross-gender by construction.
         */
        Voice: {
            /** Id */
            id: string;
            gender: components["schemas"]["Gender"];
            /** Name */
            name?: string | null;
            /** Accent */
            accent?: string | null;
        };
    };
    responses: never;
    parameters: never;
    requestBodies: never;
    headers: never;
    pathItems: never;
}
export type $defs = Record<string, never>;
export interface operations {
    healthz_healthz_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": {
                        [key: string]: string;
                    };
                };
            };
        };
    };
    readyz_readyz_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    health_v1_health_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    list_runs_v1_runs_get: {
        parameters: {
            query?: {
                limit?: number;
                before?: number | null;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["RunsResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    retired_results_v1_results_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description The legacy row-level results reader has been retired. */
            410: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    /**
                     * @example {
                     *       "detail": "The legacy /v1/results endpoint has been retired.",
                     *       "replacement": "/v2/results"
                     *     }
                     */
                    "application/json": unknown;
                };
            };
        };
    };
    list_results_v2_results_get: {
        parameters: {
            query?: {
                run_id?: number | null;
                provider?: string | null;
                model?: string | null;
                benchmark?: ("STT" | "TTS" | "S2S" | "LLM") | null;
                dataset?: string | null;
                metric_type?: string | null;
                /** @description Exact metric version; omitted returns all versions. */
                metric_version?: string | null;
                /** @description Only default-variant evaluations are public. */
                evaluation_variant?: "default";
                /** @description Only successful evaluations are public. */
                evaluation_status?: "succeeded";
                /** @description Parent run state; omitted includes succeeded and partial. */
                run_status?: ("succeeded" | "partial") | null;
                include_components?: boolean;
                limit?: number;
                /** @description Relative capture window; defaults to 7d only without run_id or bounds. */
                window?: ("24h" | "7d" | "30d") | null;
                /** @description Inclusive timezone-aware capture bound; excludes window. */
                since?: string | null;
                /** @description Exclusive timezone-aware capture bound; excludes window. */
                until?: string | null;
                /** @description Opaque token from the prior page. */
                cursor?: string | null;
            };
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ResultsV2Response"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_results_aggregates_v1_results_aggregates_get: {
        parameters: {
            query: {
                benchmark: "STT" | "TTS" | "S2S" | "LLM";
                window?: "24h" | "7d" | "30d";
                /** @description Dataset id to aggregate over; omit for the pooled all-dataset blocks. */
                dataset?: string | null;
                /** @description Whether to include the per-bucket chart series. */
                include_series?: boolean;
            };
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AggregatesResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_results_timeline_v1_results_timeline_get: {
        parameters: {
            query: {
                benchmark: "STT" | "TTS" | "S2S" | "LLM";
                window?: ("24h" | "7d" | "30d") | null;
                statistic?: "default" | "p50" | "p90" | "p95" | "p100";
                metric_type?: string | null;
                /** @description Dataset id to aggregate over; omit for pooled all-dataset buckets. */
                dataset?: string | null;
                since?: string | null;
                until?: string | null;
            };
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["TimelineResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_results_aggregates_by_dataset_v1_results_aggregates_by_dataset_get: {
        parameters: {
            query: {
                benchmark: "STT" | "TTS" | "S2S" | "LLM";
                window?: "24h" | "7d" | "30d";
            };
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AggregatesByDatasetResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_leaderboard_v1_leaderboard_get: {
        parameters: {
            query: {
                metric: "WER" | "TTFA" | "TTFT" | "TTFS" | "V2V";
                benchmark: "STT" | "TTS" | "S2S" | "LLM";
                window?: "24h" | "7d" | "30d";
            };
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["LeaderboardResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_providers_v1_providers_get: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ProvidersResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_tags_v1_tags_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["TagsResponse"];
                };
            };
        };
    };
    create_tag_v1_tags_post: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["TagOut"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["TagOut"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_s2s_samples_v1_s2s_samples_get: {
        parameters: {
            query?: {
                /** @description Samples partition (an S2S dataset id); omitted reads the legacy root layout. */
                dataset?: string | null;
            };
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": string[];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_s2s_sample_v1_s2s_samples__sample_id__get: {
        parameters: {
            query?: {
                /** @description Samples partition (an S2S dataset id); omitted reads the legacy root layout. */
                dataset?: string | null;
            };
            header?: {
                authorization?: string | null;
            };
            path: {
                sample_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["S2SSampleOut"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_s2s_sample_audio_v1_s2s_samples__sample_id___provider___model__audio_get: {
        parameters: {
            query?: {
                /** @description Samples partition (an S2S dataset id); omitted reads the legacy root layout. */
                dataset?: string | null;
            };
            header?: {
                authorization?: string | null;
            };
            path: {
                provider: string;
                model: string;
                sample_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["S2SSampleAudioOut"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_admin_benchmarks_v1_admin_benchmarks_get: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AdminBenchmarksResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_admin_benchmark_v1_admin_benchmarks_post: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["AdminBenchmarkCreate"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["RegisteredBenchmark"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    update_admin_benchmark_v1_admin_benchmarks__slug__patch: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path: {
                slug: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["AdminBenchmarkPatch"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["RegisteredBenchmark"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    put_admin_benchmark_dataset_v1_admin_benchmarks__slug__datasets__dataset_id__put: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path: {
                slug: string;
                dataset_id: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["AdminBenchmarkDatasetPut"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["RegisteredBenchmark"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    delete_admin_benchmark_dataset_v1_admin_benchmarks__slug__datasets__dataset_id__delete: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path: {
                slug: string;
                dataset_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["RegisteredBenchmark"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_admin_companies_v1_admin_companies_get: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AdminCompaniesResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_admin_company_v1_admin_companies_post: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["AdminCompanyCreate"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Company"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    set_admin_company_org_v1_admin_companies__slug__org_put: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path: {
                slug: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["AdminCompanyOrgPut"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Company"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    clear_admin_company_org_v1_admin_companies__slug__org_delete: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path: {
                slug: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Company"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    admin_health_v1_admin_provider_health_get: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AdminHealthResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_admin_models_v1_admin_models_get: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AdminModelsResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_admin_model_v1_admin_models_post: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["AdminModelCreate"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AdminModelOut"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    update_admin_model_v1_admin_models__model_id__patch: {
        parameters: {
            query?: never;
            header?: {
                "if-match"?: string | null;
                authorization?: string | null;
            };
            path: {
                model_id: number;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["AdminModelPatch"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AdminModelUpdateResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    start_admin_run_v1_admin_runs_post: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["AdminRunCreate"];
            };
        };
        responses: {
            /** @description Successful Response */
            202: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AdminRunOut"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_companies_v3_companies_get: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["CompaniesResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_v3_companies_post: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["AdminCompanyCreate"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["CompanyOut"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    set_org_v3_companies__slug__org_put: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path: {
                slug: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["AdminCompanyOrgPut"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["CompanyOut"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    clear_org_v3_companies__slug__org_delete: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path: {
                slug: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["CompanyOut"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_latency_v3__modality__latency_get: {
        parameters: {
            query?: {
                metric?: ("TTFT" | "TTFS" | "TTFA" | "TTFARoundtrip" | "TTFALeadingSilence") | null;
                window?: "24h" | "7d" | "30d";
            };
            header?: {
                authorization?: string | null;
            };
            path: {
                modality: "llm" | "s2s" | "stt" | "tts";
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["LatencyResponse"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_sweep_latency_v3__modality__latency_sweep_get: {
        parameters: {
            query?: {
                metric?: ("TTFT" | "TTFS" | "TTFA") | null;
            };
            header?: {
                authorization?: string | null;
            };
            path: {
                modality: "llm" | "s2s" | "stt" | "tts";
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SweepLatencyResponse"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_latency_points_v3__modality__latency_points_get: {
        parameters: {
            query: {
                metric: "TTFT" | "TTFS" | "TTFA";
                window?: "24h" | "7d" | "30d";
                statistic?: "default" | "p25" | "p50" | "p75" | "p90" | "p95" | "p100";
            };
            header?: {
                authorization?: string | null;
            };
            path: {
                modality: "llm" | "s2s" | "stt" | "tts";
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["LatencyPointsResponse"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_probes_v3__modality__latency_probes_get: {
        parameters: {
            query: {
                model_id: number;
                window?: "24h" | "7d" | "30d";
            };
            header?: {
                authorization?: string | null;
            };
            path: {
                modality: "llm" | "s2s" | "stt" | "tts";
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ProbesResponse"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_metrics_v3_metrics_get: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["MetricsResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    update_v3_metrics__code__patch: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path: {
                code: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["MetricPatch"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["MetricOut"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_models_v3_models_get: {
        parameters: {
            query?: {
                modality?: components["schemas"]["Benchmark"] | null;
            };
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ModelsResponse"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_v3_models_post: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ModelCreate"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ModelOut"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    update_v3_models__model_id__patch: {
        parameters: {
            query?: never;
            header?: {
                "if-match"?: string | null;
                authorization?: string | null;
            };
            path: {
                model_id: number;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ModelPatch"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ModelUpdateResponse"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_quality_v3__modality__quality_get: {
        parameters: {
            query?: {
                benchmark?: string | null;
                metric?: string | null;
                model_id?: number | null;
                breakdown?: "condition" | null;
            };
            header?: {
                authorization?: string | null;
            };
            path: {
                modality: "llm" | "s2s" | "stt" | "tts";
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["QualityResponse"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    enqueue_simulation_v3_s2s_simulations_post: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["Simulation"];
            };
        };
        responses: {
            /** @description Successful Response */
            204: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    fail_simulation_v3_s2s_simulations__simulation_id__failure_post: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path: {
                simulation_id: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["CallFailure"];
            };
        };
        responses: {
            /** @description Successful Response */
            204: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_results_v3_s2s_results_get: {
        parameters: {
            query?: {
                model?: string | null;
                test_set?: string | null;
                limit?: number;
            };
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["S2SResultsResponse"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_scores_v3_s2s_scores_get: {
        parameters: {
            query?: {
                window?: "7d" | "30d";
                benchmark?: string | null;
                metric?: string | null;
                model_id?: number | null;
                breakdown?: "condition" | null;
            };
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["S2SScoresResponse"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_score_points_v3_s2s_scores_points_get: {
        parameters: {
            query: {
                benchmark: string;
                metric: components["schemas"]["Metric"];
                window?: "7d" | "30d";
                statistic?: "mean" | "p50" | "p90" | "p95" | "max";
            };
            header?: {
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["S2SScorePointsResponse"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_sweeps_v3__modality__sweeps_get: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path: {
                modality: "llm" | "s2s" | "stt" | "tts";
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SweepsResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_sweep_items_v3__modality__sweeps__sweep_id__items_get: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path: {
                sweep_id: number;
                modality: "llm" | "s2s" | "stt" | "tts";
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SweepItemsResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    call_tools_mock__platform__post: {
        parameters: {
            query?: {
                suite?: string | null;
            };
            header?: {
                "x-mock-tools-key"?: string | null;
            };
            path: {
                platform: string;
            };
            cookie?: never;
        };
        requestBody?: {
            content: {
                "application/json": {
                    [key: string]: unknown;
                } | null;
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    call_tool_mock__platform___tool__post: {
        parameters: {
            query?: {
                suite?: string | null;
            };
            header?: {
                "x-mock-tools-key"?: string | null;
            };
            path: {
                platform: string;
                tool: string;
            };
            cookie?: never;
        };
        requestBody?: {
            content: {
                "application/json": {
                    [key: string]: unknown;
                } | null;
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_session_llm__provider__session_post: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path: {
                provider: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": {
                        [key: string]: string | null;
                    };
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    chat_llm__provider__chat_post: {
        parameters: {
            query?: never;
            header?: {
                authorization?: string | null;
            };
            path: {
                provider: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ChatRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
}
