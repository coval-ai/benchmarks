# Methodology

How the speech-to-text (STT) and text-to-speech (TTS) numbers on
[benchmarks.coval.ai](https://benchmarks.coval.ai) are produced. Speech-to-speech
and LLM results come from a separate pipeline and are not covered here.

Every model is measured two ways, by two separate jobs:

- The **latency probe** times one short call to every model every 30 minutes.
  It scores nothing.
- The **quality sweep** runs every item of every dataset through a model once
  and scores the output. It is repeated only when the model or the dataset
  changes.

Latency is a time series because it drifts with provider load. Quality is a
single number per model version because the same model on the same clips gives
the same answer.

## Latency probe

Each tick sends every model the same input: one clip from `stt-probe-v1` for
STT, and one fixed sentence for TTS. Models are called one at a time, so nothing
on our side competes with the call being timed. There is one call per model and
no retry. A failed call is stored as a failure and shown as a gap, not hidden.

**STT.** The clip is streamed in real time, in 100 ms chunks, with the silence
after the end of speech cut off. Two timings are stored:

- **TTFS (time to final segment)** is the headline. It is the time from the end
  of speech to the final transcript. The end of speech is a fixed offset
  computed once for the clip by a voice activity detector, so it is the same
  anchor for every provider.
- **TTFT (time to first token)** is the time until the first transcript text
  arrives.

**TTS.** The timing is **TTFA (time to first audio)**, and it is the wait a
listener would notice:

    TTFA = (first audio chunk arrives − synthesis starts)
           + leading silence in the stream before the first audible sample

The first term is wall-clock time. The second is measured from the audio by
`first_audible_offset_ms` in `runner/src/coval_bench/metrics/ttfa.py`, and is
stored next to the total. If the silence can't be measured, TTFA falls back to
the arrival time alone.

**What the clock leaves out.** Timings measure the model, not connection
setup. TCP, TLS and the protocol handshake finish before the clock starts for
every provider. Streaming providers complete their handshake inside the call
before the first byte of input is sent. HTTP providers share a connection pool
that is opened once before the tick (`Provider.warmup()` in
`runner/src/coval_bench/providers/base.py`). The pool uses HTTP/2. An HTTP TTS
call that negotiated anything else, or went out on a cold connection, is stored
as a failure, because its timing would include connection setup.

**Charts.** The last 24 hours shows one point per tick. Seven days is bucketed
by the hour and 30 days by the day; a point is the mean of its bucket, or a
percentile when one is selected.

## Quality sweep

A sweep is one model version against one dataset version, every item. It runs
once. A new sweep starts only when the model's version or the dataset's version
changes, and the site shows the latest completed sweep for the model's current
version.

| Benchmark | Datasets | Items | What it is |
|---|---|---|---|
| `stt-v3` | `stt-v3` | 877 | Conversational voice-agent speech from [pipecat-ai/stt-benchmark-data](https://huggingface.co/datasets/pipecat-ai/stt-benchmark-data): fragments, fillers, prompted turns. |
| `stt-wildasr` | `stt-wildasr-clean`, `-clipping`, `-farfield`, `-noisegap`, `-phonecodec` | 277 each | The same read utterances from [bosonai/WildASR](https://huggingface.co/datasets/bosonai/WildASR), clean and under four degradations. |
| `stt-wildasr-accent` | `stt-wildasr-accent` | 844 | Accented English speech from WildASR. |
| `tts-v2` | `tts-v2` | 330 prompts per voice | Agent-to-customer passages, phonetic control sentences, and the older `tts-v1` prompts. The prompt bank is private. |

A benchmark made of several datasets is published only when every one of them
has a completed sweep.

**STT scoring.** Each clip is transcribed once and scored for word error rate
(WER) against its reference.

**TTS scoring.** Each prompt is synthesized in each of the model's voices. The
audio is transcribed by OpenAI `whisper-1`, and that transcript is scored for
WER against the prompt written the way it sounds (`$12` as `twelve dollars`).
So TTS WER measures intelligibility through one fixed recognizer, and it
includes that recognizer's own mistakes.

**Failures.** An item the provider fails is tried again on a later run, up to
three times. A sweep is complete when nothing is left to try, so a published
score can cover slightly fewer items than the dataset has. The API reports both
counts (`sample_count` and `expected_sample_count`).

**Headline WER.** The number is corpus-level: substitutions, deletions and
insertions summed over every item, divided by the summed reference words. It is
not an average of per-clip percentages, which would let one miss on a 4-word
clip weigh the same as a perfect 41-word clip.

**Latency during a sweep.** The same timings are recorded for every sweep item
and reported as percentiles over the sweep. They sit next to the quality score
and have no time range.

### Datasets

Every audio file in an STT manifest carries a `sha256`. The runner checks it
after download and refuses a file that doesn't match. Clips are loudness
normalized. Manifests live in `runner/src/coval_bench/datasets/manifests/` and
carry a `version`; changing a dataset means a new version, which triggers new
sweeps. Selection rules, sources, licenses and rebuild commands are in the
`README.md` in that directory.

A reference transcript is what the speaker says in the recording, not the
script they were reading. Misspoken words are written as spoken and repeated
words are kept. A clip that ends on a cut-off word is dropped, since no
transcript of it is fair to score against.

### Models

The models being measured are rows in the benchmark database, not a list in
the code. Each row carries the exact provider model identifier and a version.
Bumping the version marks the model as changed and queues fresh sweeps.

## WER normalization

WER is computed after the same normalization is applied to the reference and
the model's output: `whisper_normalizer`'s `EnglishTextNormalizer`, wrapped by
`normalize_text` in `runner/src/coval_bench/metrics/wer.py`. It folds spoken
and written forms of numbers, dates, currency and percentages together, expands
contractions, drops filler words, maps British spellings to American, and
strips diacritics and punctuation.

`normalize_text` adds a few rules of its own:

- Ellipses and other punctuation-only tokens are never scored as words.
- Words inside parentheses are kept.
- Initialisms lose their periods, so `U.S.` and `US` match.
- A possessive `'s` drops its apostrophe. Only `'s` after a pronoun-like word
  (`it's`, `that's`) is treated as a contraction, so `John's going` will not
  match a reference that spells out `John is going`.
- Clock times normalize the way they are spoken (`9:40` and `nine forty`).
- Digits followed by a spelled-out number stay two numbers.
- A small table of equivalent spellings (`ok`/`okay`, `team work`/`teamwork`)
  is applied last.

The pipeline has a version, `wer.NORM_VERSION` (currently `"4"`), bumped on any
change in behaviour. It is stored with every score and returned by the API as
`metric_version`.

A separate, experimental scorer is described in [Semantic WER](semantic-wer.md).
It is a library only and does not feed any published number.

## Metric exclusions

A metric is withheld for a model when the provider's protocol makes the number
measure something other than the model. It applies per model and metric, so a
model excluded from one metric still publishes the others. The list and its
reasons live in `runner/src/coval_bench/registries/metrics.py`.

The usual case is an emission cadence. TTFT assumes a provider sends a partial
when it has one. A provider that emits on a fixed interval reports the wait for
its next tick instead, which can't go below the interval however fast the model
is. TTFS is withheld the same way when a provider has no way to be told the
speech has ended, because the number then includes its own endpoint detection.

## Libraries

Edit distance comes from `jiwer` and normalization from `whisper-normalizer`.
Both are pinned in `runner/uv.lock` (currently `jiwer` 4.0.0 and
`whisper-normalizer` 0.1.12).

## Running it yourself

The README has the local setup. With the database up and a provider key in
`.env`:

    docker compose run --rm runner probe-latency --kind stt
    docker compose run --rm runner sweep --kind stt --only <provider>/<model>

A sweep downloads the same audio, checks the same hashes and applies the same
normalization, so its WER is comparable to the published one. Latency depends
on where you run it; ours runs in `us-east-1`.

## Changes

Numbers from before a change are not comparable with numbers after it.

- **2026-11.** STT and TTS moved to the latency probe and quality sweep
  described here. Before this, scheduled runs scored a random sample of each
  dataset every cycle, and headline numbers pooled every run in a time window.
- **2026-11.** Normalization gained the extra rules listed above (versions
  `"3"` and `"4"`). WER dropped for models that emit punctuated, formatted
  transcripts.
- **2026-09.** Headline WER became corpus-level. It was the mean of per-clip
  percentages before.
- **2026-07.** Normalization moved to `EnglishTextNormalizer`. The hand-rolled
  pipeline before it corrupted many number forms
  ([issue #218](https://github.com/coval-ai/benchmarks/issues/218)).
- **2026-05.** TTFA began to include leading silence. It measured only the
  arrival of the first chunk before.

## Caveats

- The STT datasets are public, so providers may have trained on them. The
  `stt-v3` references are model-generated and then corrected by ear where they
  were wrong, not fully human-transcribed, so its absolute WER carries a small
  reference-error floor shared by every model.
- The latency probe uses one clip and one sentence. It shows how a model's
  latency moves over time and how models compare on the same input, not how
  latency varies with the input.
- This is a research benchmark. Results reflect specific datasets and a
  specific method and may not generalize to production traffic. See the
  Apache-2.0 `LICENSE` for the warranty disclaimer.
