# Phase 3: the naive server

`server/app.py` serves `POST /v1/completions` in OpenAI's format, one request at a
time. It is deliberately simple: it is the baseline that Phase 4 has to beat.

```text
HTTP request -> validate -> wait for the lock -> prefill, then decode
                                                  |  one token at a time,
                                                  v  in a worker thread
                            client <- SSE <- complete characters
```

## Decisions

**One lock around the whole generation.** `asyncio.Lock` serves waiting requests in
order of arrival. The queue is not bounded, even now; only batched mode has a limit.

**Each token is computed in a worker thread.** Running the model directly in an
async function would freeze every other connection, including `/health`.

**Disconnects are checked before every token.** This stops work for clients that
left, and skips those that gave up while waiting. If a request is cancelled in the
middle of a step, the lock is kept until that step ends, so two requests can never
use the model at once.

**Text is held back until characters are complete.** One Hindi letter or emoji can
span several tokens. `TextStream` waits until the bytes form whole characters.

**Unsupported options are errors.** Ignoring an option such as `n` or `stop` would
give the client a result it did not ask for.

**`ignore_eos` is an extra option**, with the same name as in vLLM. It makes every
benchmark request generate the same number of tokens.

**Sampling** (`engine/sampling.py`) supports temperature, top-p and a seed. Each
request has its own random generator, so requests cannot affect each other.

## Baseline

| Concurrency | Tokens/s, mean (min-max) | Time to first token, p50 / p95 | Inter-token latency, p50 / p95 |
|---|---|---|---|
| 1 | 17.06 (15.29-18.31) | 0.08 s / 0.10 s | 54.3 ms / 77.3 ms |
| 2 | 17.15 (16.53-17.86) | 0.97 s / 1.26 s | 54.1 ms / 67.5 ms |
| 4 | 17.17 (16.90-17.36) | 2.80 s / 2.95 s | 54.5 ms / 67.4 ms |

Model: `Qwen/Qwen2.5-0.5B-Instruct`. Settings: float32, greedy, 16 new tokens per
request, 8 short fixed prompts, 8 requests per run, 3 runs per level after a
warm-up. Hardware: Intel Core Ultra 5 125H laptop CPU, 14 PyTorch threads, PyTorch
2.16.0, Windows 11. The load generator ran on the same machine. Raw data:
`benchmarks/results/naive-cpu.json`.

Extra clients do not increase throughput, because only one request runs at a time.
They only wait longer: at concurrency 4, a new request usually waits for three
others, about 0.9 s each. Once a request starts, its speed does not change.

These CPU numbers must not be compared with GPU results. Phase 7 reruns this
baseline on the same GPU as the other servers.

## Limitations

- Prompts must be single strings. `stop`, `n`, `logprobs` and chat are not supported.
- A client that reads its stream very slowly can hold the lock and delay the others.
- Inter-token latency is the gap between text chunks. If a character spans several
  tokens, they arrive as one chunk. In this benchmark each token was its own chunk.
- Peak memory was not measured here; Phase 7 measures it on a GPU.
- The results above are for a CPU. For a T4 in fp16 with the 1.5B model, see
  `phase7-benchmarks.md`.

## Running it

```text
python -m server.app --mode naive          listens on 127.0.0.1:8000
python benchmarks/load_test.py --label naive-cpu --hardware "your CPU or GPU"
pytest -m "not parity"                     fast tests
```

The benchmark overwrites an existing results file with the same label.
