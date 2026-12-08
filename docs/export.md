# Sending results to a trace store

Graded runs often started out as traces in a store like Phoenix or Langfuse, or behind an OpenTelemetry collector. `tessera export` turns a results file into what those take, so each score sits next to the trace or span it came from.

```bash
tessera grade rubric.yaml -i evals.jsonl -j ollama:qwen3:4b -o graded.jsonl
tessera export graded.jsonl --to phoenix -o annotations.jsonl
```

Tessera only writes files. It never opens a connection or sends anything, and needs nothing installed for it. Sending the file is up to you, as shown below for each format.

## The formats

| `--to` | What each line is | Where it goes |
| --- | --- | --- |
| `otel` | an OTLP/JSON `ExportLogsServiceRequest` for one sample, with a `gen_ai.evaluation.result` event per record | a collector's `/v1/logs`, or its `otlpjsonfile` receiver |
| `phoenix` | one span or trace annotation | Phoenix's `/v1/span_annotations` or `/v1/trace_annotations` |
| `langfuse` | one numeric score | Langfuse's `/api/public/scores` |

Every sample gets a record named after `--name`, `tessera` by default, holding its score. Every criterion gets one too, named `tessera.<criterion id>`, unless you pass `--no-criteria`.

A criterion's record has the value tessera gave it, 1 when it was met and 0 when it wasn't, or the level mapped onto 0 to 1 for a scaled one. Its label says whether that was good for the response, `pass` or `fail`, so a penalty that was found reads value 1 and label `fail`. A criterion that didn't apply has the label `na` and no value. One the judge failed on, or whose Python check raised, has no value and an error type of `judge_error` or `check_error`. A sample that couldn't be graded has the error type `not_graded`.

A sample's record has no label unless you give `--threshold`, which labels it `pass` at or above that score and `fail` below it. Records carry the judge's reason as their explanation, and `tessera.*` attributes with the coverage, whether a critical criterion gated the score, the criterion's verdict, weight and requirement, the steps a verdict came from, and the sample id. A results file can hold the same id more than once, each line another try at that sample, and then every try's records also carry `tessera.try`, counting from 1.

`--no-reasons` leaves out the reasons and error texts. They are the same text the results file holds, but they can quote what was graded, and a trace store is often shared more widely.

## Linking

Records link to a trace, and to a span in it when there is one, by ids in each result's metadata. Those are the input row's extra keys, so give the rows of your input a `trace_id`, and a `span_id` when a span is what was graded, and they carry through `tessera grade` to the results. `traceId` and `spanId`, and `context.trace_id` and `context.span_id` as Phoenix names its columns, work too, and `--trace-key` and `--span-key` name others.

Ids are read in any of the forms traces come in:

- hex, 32 digits for a trace and 16 for a span, as OTLP JSON and the trace stores write them
- hex with `0x` in front, as the OpenTelemetry Python SDK prints them, in any case
- base64 of 16 or 8 bytes, as a protobuf JSON dump writes them

Anything else, like an id of the wrong length, a decimal number or all zeros, counts as no id. There is no guessing or padding. `tessera export` says on stderr how many samples had no id it could use.

What happens to a record without one depends on the format. An OpenTelemetry event without a trace is still written but attached to nothing. Phoenix needs a span or a trace, and Langfuse a trace, so other records are left out. Langfuse takes only numbers, so records with no value are left out of it too. The command exits with status 1 when it wrote nothing at all.

Runs graded with `--trajectories` keep their trace id inside the run, not in the result line. Give such rows a `trace_id` of their own to export them. A whole run links to its trace, not to the span of the agent that ran it. Runs graded straight from a trace file with `--otel` carry their ids in the result line, see [below](#grading-straight-from-traces).

## Sending the files

Every line is a JSON document, the results file's time is the event time, and the ids are the same each time, so exporting the same file again gives the same bytes and sending it again replaces what was there rather than adding to it. A record is told apart by its trace, span, name and sample id, and by its try from the second try of a repeated id on, so several samples on one trace, like the graded turns of one conversation, and each try of a repeated id keep their own score or annotation. The first try's records are the ones a single try would have, so adding tries to a file leaves them where they were. Two rubrics or judges exported under the same `--name` for the same samples replace each other's records, so give each its own name.

An OpenTelemetry collector reads the file with its `otlpjsonfile` receiver,

```yaml
receivers:
  otlpjsonfile:
    include: [./events.jsonl]
```

or takes each line on its OTLP HTTP port.

```bash
while read -r line; do
  curl -s http://localhost:4318/v1/logs -H 'Content-Type: application/json' -d "$line"
done < events.jsonl
```

Phoenix takes annotations wrapped as `{"data": [...]}`, the ones with a `span_id` on `/v1/span_annotations` and the ones with a `trace_id` on `/v1/trace_annotations`. Older Phoenix servers have no trace annotations, so records of whole runs fail there while span records still go in. Phoenix keeps one annotation per name, span or trace, and `identifier`, so each annotation's `identifier` is its sample id, with `#2`, `#3` and so on after it for the later tries of an id that repeats.

```bash
jq -s '{data: [.[] | select(.span_id)]}' annotations.jsonl |
  curl -s http://localhost:6006/v1/span_annotations -H 'Content-Type: application/json' -d @-
jq -s '{data: [.[] | select(.trace_id)]}' annotations.jsonl |
  curl -s http://localhost:6006/v1/trace_annotations -H 'Content-Type: application/json' -d @-
```

Langfuse's current API takes a JSON array of scores in one request, and older servers one score per request. Each score's `id` comes from its trace, span, name and sample id, and the try from the second try of a repeated id on, and its `timestamp` from the results file, so sending it again updates the score.

```bash
jq -s . scores.jsonl | curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" \
  -H 'Content-Type: application/json' -d @- https://cloud.langfuse.com/api/public/scores
```

## Grading straight from traces

When the traces are all you have, grade them as they are. `--otel` reads an OpenTelemetry file the way [`load_otel`](agents.md#from-traces) does, an OTLP JSON export, a collector's file output or what the Python SDK's console exporter writes, and grades each trace in it as an agent run, the way `--trajectories` grades a run from a row.

```bash
tessera grade preset:agent-run --otel traces.jsonl -j ollama:qwen3:4b -o graded.jsonl
tessera export graded.jsonl --to phoenix -o annotations.jsonl
```

Each sample's id is its trace id, and its metadata holds the `trace_id`, and the `span_id` of the trace's root span when the trace has one span at the top. So the records `tessera export` writes go on the trace, and on the span of the agent run, without any keys to set. A trace with several spans at the top, from a partial export say, links to the trace alone. Spans with no trace id at all are graded as one run, numbered by their place in the file.

`-q` gives every run its task, which is otherwise the run's first user message. `--turns count` reads each conversation by counting user messages, the reading tessera used before 0.5, and `--turns suffix`, the default, follows each agent's history, see [From traces](agents.md#from-traces). A trace with no model calls or tool runs tessera can read is graded as an empty run, and stderr says how many there were.

`--otel` takes the place of `-i`, so the two can't go together, and neither can `-r` or `--trajectories`. `--resume`, `--manifest`, `--shard` and the rest work as they do with `-i`, and the manifest's input fingerprint is the trace file's. Merge the shards with `tessera merge --otel traces.jsonl` in place of `-i`, which puts the results in the file's order of traces. `--stream` is refused, since the whole file has to be read to put each trace together.

### One step to export

`--export` writes the records as well, once grading is done, to the file `--export-output` names. It works with `-i` too.

```bash
tessera grade preset:agent-run --otel traces.jsonl -j ollama:qwen3:4b -o graded.jsonl \
  --export langfuse --export-output scores.jsonl
```

The records are the ones `tessera export graded.jsonl --to langfuse` would write afterwards, with the default `--name`, criteria and reasons, byte for byte, the time on them taken from `-o` in the same way. Without `-o` the time is when grading finished. With `-i` and `--stream` the results are read back from `-o`, which it then needs. When nothing could be written, because no sample had an id the format can use, stderr says so and the command exits with status 1, as `tessera export` does.

From Python, `trace_samples` gives the samples `--otel` grades, and `load_traces` each trace's run with its ids.

```python
from tessera.agents.otel import trace_samples
from tessera.runner import evaluate

report = await evaluate(trace_samples("traces.jsonl"), grader, rubric=rubric)
```

## From Python

`tessera.export` builds the same records from a report, a single result, or a `GradeResult` with the `link` it belongs to. It is not imported by `import tessera`. Given a report or a list of samples, `evaluations` numbers the tries of a repeated id itself. A single sample taken from such a list needs `try_number=`, which `export.try_numbers(samples)` gives for each.

```python
from tessera import export

records = export.evaluations(report, name="support-v2", threshold=0.8)
export.write_jsonl("events.jsonl", [export.to_otel(records)])
export.write_jsonl("annotations.jsonl", export.to_phoenix(records))
export.write_jsonl("scores.jsonl", export.to_langfuse(records))
```

Step labels and blame go on the spans the steps came from, using the ids [`from_otel`](agents.md#from-traces) keeps on every step. One model call can give several steps, so step labels come one record per span, `bad` when any step on it was bad.

```python
from tessera import export
from tessera.agents import StepGrader, blame, load_otel

run = load_otel("traces/refund-4417.jsonl")
report = await StepGrader("ollama:qwen3:4b").grade(run)
found = await blame(run, "ollama:qwen3:4b")
records = export.step_evaluations(report, run)
blamed = export.blame_evaluation(found, run)
if blamed is not None:
    records.append(blamed)
export.write_jsonl("annotations.jsonl", export.to_phoenix(records))
```

The events follow version 0.1.0 of the OpenTelemetry GenAI conventions, `export.GENAI_CONVENTIONS`, which are still in development. Only the attributes that version defines are used, `gen_ai.evaluation.name`, `gen_ai.evaluation.score.value`, `gen_ai.evaluation.score.label`, `gen_ai.evaluation.explanation` and `error.type`, plus tessera's own under `tessera.*`. Their names may change in later versions of the conventions.
