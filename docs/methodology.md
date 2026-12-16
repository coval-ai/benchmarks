# Methodology

This is how we produce the speech-to-text (STT) and text-to-speech (TTS)
numbers on [benchmarks.coval.ai](https://benchmarks.coval.ai). Speech-to-speech
and LLM results come from a different pipeline and aren't covered here.

We measure every model two ways, with two separate jobs.

The latency probe makes one short call to every model every 30 minutes and
records how long it took. It doesn't score the output.

The quality sweep runs a model through every item of every dataset and scores
what comes back. We only do it again when the model or the dataset changes.

We split them because they behave differently. Latency moves around with
provider load, so you want to watch it over time. Quality doesn't, since the
same model on the same clips gives you the same answer.

## Latency probe

Every 30 minutes we send each model the same input. For STT that's one clip
from `stt-probe-v1`, and for TTS it's one fixed sentence. We call models one at
a time so nothing on our side is competing with the call we're timing. Each
model gets one call and no retry. If the call fails we store the failure, and
you'll see it as a gap on the chart.

### STT timings

We stream the clip in real time, in 100 ms chunks, and cut off the silence
after the speaker stops. We store two timings.

TTFS (time to final segment) is the one we lead with. It's how long after the
speaker stops talking you get the final transcript. The "stops talking" point
is worked out once per clip with a voice activity detector, so every provider
is measured from the same spot.

TTFT (time to first token) is how long until the first bit of transcript shows
up.

### TTS timing

For TTS we report TTFA (time to first audio), which is how long a listener
waits before they hear something:

    TTFA = (first audio chunk arrives − synthesis starts)
           + leading silence in the stream before the first audible sample

The first part is wall-clock time. The second part we measure from the audio
itself, with `first_audible_offset_ms` in
`runner/src/coval_bench/metrics/ttfa.py`, and we store it next to the total. If
we can't measure the silence, TTFA is just the arrival time.

### What we don't time

We want to time the model, so connection setup stays out of it. TCP, TLS and
the protocol handshake are all finished before the clock starts, for every
provider.

Streaming providers finish their handshake inside the call, before we send any
input. HTTP providers share a connection pool that we open once before the
tick. That's `Provider.warmup()` in `runner/src/coval_bench/providers/base.py`.
The pool uses HTTP/2. If an HTTP TTS call ends up on anything else, or on a
cold connection, we store it as a failure, because its timing would include
connection setup.

### Charts

The 24 hour view has one point per tick. The 7 day view groups points by the
hour and the 30 day view groups them by the day. Each point is the mean of its
group, or a percentile if you pick one.

## Quality sweep

A sweep takes one version of a model and one version of a dataset and runs
every item. It happens once. We start a new one only when the model's version
or the dataset's version changes. The site shows the latest finished sweep for
the model's current version.

| Benchmark | Datasets | Items | What it is |
|---|---|---|---|
| `stt-v3` | `stt-v3` | 877 | Conversational voice-agent speech from [pipecat-ai/stt-benchmark-data](https://huggingface.co/datasets/pipecat-ai/stt-benchmark-data), with fragments, fillers and prompted turns. |
| `stt-wildasr` | `stt-wildasr-clean`, `-clipping`, `-farfield`, `-noisegap`, `-phonecodec` | 277 each | The same read sentences from [bosonai/WildASR](https://huggingface.co/datasets/bosonai/WildASR), clean and with four kinds of degradation. |
| `stt-wildasr-accent` | `stt-wildasr-accent` | 844 | Accented English speech from WildASR. |
| `tts-v2` | `tts-v2` | 330 prompts per voice | Agent-to-customer passages, phonetic control sentences, and the older `tts-v1` prompts. The prompt bank is private. |

When a benchmark is made of several datasets, we only publish it once all of
them have a finished sweep.

### How STT is scored

We transcribe each clip once and score the word error rate (WER) against the
clip's reference transcript.

### How TTS is scored

We synthesize each prompt in each of the model's voices, then transcribe the
audio with OpenAI `whisper-1` and score that transcript for WER. The reference
is the prompt written the way it sounds, so `$12` is `twelve dollars`.

That means TTS WER is really a measure of how well one fixed recognizer can
understand the audio. Whisper makes its own mistakes, and those are in the
number too.

### Failed items

If a provider fails on an item we try it again on a later run, up to three
times. A sweep is finished when there's nothing left to try, so a published
score can cover a few less items than the dataset has. The API gives you both
counts, `sample_count` and `expected_sample_count`.

### The headline WER

We add up the substitutions, deletions and insertions across every item and
divide by the total number of reference words. We don't average the per-clip
percentages, because then one miss on a 4-word clip would count as much as a
perfect 41-word clip.

### Latency during a sweep

We record the same timings for every sweep item and report them as percentiles
over the whole sweep. They sit next to the quality score and don't have a time
range.

### Datasets

Every audio file in an STT manifest has a `sha256`. We check it after download
and refuse a file that doesn't match. Clips are loudness normalized.

Manifests live in `runner/src/coval_bench/datasets/manifests/` and each one has
a `version`. Changing a dataset means bumping the version, and that kicks off
new sweeps. The `README.md` in that directory has the selection rules, sources,
licenses and rebuild commands.

A reference transcript is what the speaker actually says in the recording,
which isn't always the script they were reading. If they misspeak, we write
what they said, and we keep repeated words. If a clip ends on a cut-off word we
drop it, since there's no fair transcript to score against.

### Models

The list of models we measure lives in the benchmark database. Each one has
the exact model identifier the provider uses, plus a version. When we bump the
version we're saying the model changed, and it gets fresh sweeps.

## WER normalization

Before we compute WER we run the reference and the model's output through the
same normalization, `normalize_text` in
`runner/src/coval_bench/metrics/wer.py`. It's built on Whisper's
`EnglishTextNormalizer`, copied from `whisper_normalizer` 1.0.1 into
`runner/src/coval_bench/metrics/english_normalizer.py` so we can fix its rules
in place and no library release can change our scores. It treats spoken and
written numbers, dates, currency and percentages as the same thing, expands
contractions, drops filler words, maps British spellings to American, and
strips diacritics and punctuation. A possessive `'s` just drops
its apostrophe. `'s` only becomes "is" after a pronoun-like word (`it's`,
`that's`), so `John's going` won't match a reference that says `John is going`.

Our copy changes or adds a few rules:

- Ellipses and other punctuation-only tokens never count as words.
- Words inside parentheses are kept.
- Initialisms lose their periods, so `U.S.` and `US` match.
- Clock times normalize the way you'd say them (`9:40` and `nine forty`).
- Digits followed by a spelled-out number stay two numbers.
- Leading zeros stay (`0042` isn't `42`), except on a clock-time hour, so
  `08:00` and `8:00` match. Whisper's normalizer drops them on written digits
  but keeps them on spoken ones (`zero zero four two`), so the two forms used
  not to match.
- A lone `O` reads as zero only when a number is next to it (`oh five`,
  `O 1 9 2`). Otherwise it stays a letter, so a spelled `S-I-O-B-H-A-N` keeps
  its O. An `O` beside an apostrophe (`O'Connor`) still reads as zero, which
  we keep so version 6 scores don't move.
- A written phone number (`415-555-0192`, `(714) 555-6789`, `555-0192`) is
  joined into one number, which is what the spoken digits turn into.
- Single digits written apart are joined the same way, so `4 0 5`, `4 O 5`,
  `four oh five` and `405` all match.
- A comma between numbers keeps them apart (`fifteen, nineteen forty` is
  `15 1940`, not `151940`), and so does every comma in a list ending in `and`
  or `or` (`one, two, and three`). Single digits read out with commas
  (`four, oh, five`) still join into one number.
- `St` and `Dr` after a street name (`Main St`, `123 Oak Dr`) read as `street`
  and `drive`. Before a name (`St. Louis`, `Dr. Smith`) they stay `saint` and
  `doctor`.
- `mm` after a number means millimeters and is kept. Elsewhere it's a filler
  and dropped.
- A small table of equivalent spellings (`ok` and `okay`, `team work` and
  `teamwork`, `ave` and `avenue`) is applied last.

These rules make our WER differ from plain Whisper WER on those tokens.

The normalization has a version, `wer.NORM_VERSION`, currently `"6"`. We bump
it whenever the behaviour changes. It's stored with every score and the API
returns it as `metric_version`. After a bump, the next scheduled sweep run
scores the transcripts we already have again, so no model stays on the old
version.

There's also an experimental scorer described in
[Semantic WER](semantic-wer.md). It's only a library for now and none of the
published numbers use it.

## Metric exclusions

Sometimes a provider's protocol makes a metric measure something other than
the model. When that happens we leave the metric out for that model. It's
decided per model and per metric, so the model's other metrics still show up.
The list and the reasons are in
`runner/src/coval_bench/registries/metrics.py`.

The usual reason is a fixed emission interval. TTFT assumes a provider sends a
partial as soon as it has one. Some providers send partials on a timer, so what
we'd measure is the wait for the next tick of that timer, and it can never be
lower than the interval no matter how fast the model is.

We leave out TTFS for a similar reason when a provider gives us no way to tell
it the speaker has stopped. The number would then include the provider's own
end-of-speech detection.

## Libraries

Edit distance comes from `jiwer`, pinned in `runner/uv.lock` (currently
4.0.0). Normalization is our own copy of `whisper-normalizer` 1.0.1's English
normalizer, so it only changes when we change it.

## Running it yourself

The README covers local setup. Once the database is up and you have a provider
key in `.env`:

    docker compose run --rm runner probe-latency --kind stt
    docker compose run --rm runner sweep --kind stt --only <provider>/<model>

A sweep downloads the same audio, checks the same hashes and uses the same
normalization, so the WER you get is comparable to ours. Latency depends on
where you run it. We run in `us-east-1`.

## Changes

When we change how something is measured, numbers from before and after can't
be compared.

- 2026-11: STT and TTS moved to the latency probe and quality sweep described
  here. Before that, scheduled runs scored a random sample of each dataset
  every cycle, and the headline numbers pooled every run in a time window.
- 2026-11: Normalization picked up the extra rules listed above (versions
  `"3"` and `"4"`). WER went down for models that return punctuated, formatted
  transcripts.
- 2026-09: The headline WER became the pooled number described above. It used
  to be the mean of per-clip percentages.
- 2026-07: Normalization moved to `EnglishTextNormalizer`. The hand-written
  one before it mangled a lot of number forms
  ([issue #218](https://github.com/coval-ai/benchmarks/issues/218)).
- 2026-05: TTFA started including leading silence. Before that it was only the
  arrival of the first chunk.

## Caveats

The STT datasets are public, so providers may have trained on them.

The `stt-v3` references were generated by a model and then fixed by ear where
we found them wrong. They weren't transcribed by a person from scratch, so
there's a small error floor in the absolute WER that every model shares.

The latency probe uses one clip and one sentence. It's good for seeing how a
model's latency moves over time and how models compare on the same input. It
won't tell you how latency changes with different inputs.

This is a research benchmark. The results come from specific datasets and a
specific method and may not carry over to your production traffic. See the
Apache-2.0 `LICENSE` for the warranty disclaimer.
