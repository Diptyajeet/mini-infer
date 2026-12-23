# mini-infer

An LLM inference server written from scratch in PyTorch: the Qwen2.5 model, KV cache,
continuous batching, sampling, int8 quantization and speculative decoding. It serves
an OpenAI-style completions API.

On a Colab T4 with 32 clients, continuous batching makes it **15.8 times faster** than
serving one request at a time. [vLLM](https://github.com/vllm-project/vllm) is
still **2.4 times faster** than mini-infer.

![Speed and latency of the three servers](benchmarks/results/t4-servers.png)

## Quick start

The first start downloads Qwen2.5-0.5B-Instruct (about 1 GB). On a CPU the server
needs about 3 GB of free memory; with `--dtype float16` about 1.5 GB.

**With Docker**, from this folder:

```text
docker build -t mini-infer .
docker run --rm -p 127.0.0.1:8000:8000 -v mini-infer-models:/models mini-infer
```

Options go at the end, for example `mini-infer --dtype float16`.

**With Python 3.11 or newer**, on Linux or macOS:

```text
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python -m server.app
```

On Windows, in PowerShell:

```text
python -m venv .venv
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m server.app
```

The server is ready when it prints `Uvicorn running on ...`. It uses an NVIDIA GPU if
PyTorch finds one, and the CPU otherwise.

**Send a request.** The easiest way is the page <http://127.0.0.1:8000/docs>: open
`POST /v1/completions`, choose "Try it out" and send this:

```json
{"prompt": "The capital of France is", "max_tokens": 12, "temperature": 0}
```

On Linux or macOS, streaming the answer token by token:

```text
curl -N http://127.0.0.1:8000/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_tokens": 12, "temperature": 0, "stream": true}'
```

In PowerShell:

```text
$body = '{"prompt": "The capital of France is", "max_tokens": 12, "temperature": 0}'
(Invoke-RestMethod http://127.0.0.1:8000/v1/completions -Method Post -ContentType application/json -Body $body).choices[0].text
```

Useful options (`python -m server.app --help` lists all):

| Option | Effect |
|---|---|
| `--model Qwen/Qwen2.5-1.5B-Instruct` | the larger model |
| `--max-slots 32` | requests that run together (default 8) |
| `--quantize int8` | less memory, but slower |
| `--mode naive` | one request at a time, the baseline |
| `--mode naive --draft-model Qwen/Qwen2.5-0.5B-Instruct` | speculative decoding, for the larger model |

## Architecture

```mermaid
flowchart LR
    C[Clients] -->|HTTP| A["API<br>server/app.py"]
    A -->|request| Q[Waiting queue]
    subgraph E[Engine thread]
        S["Scheduler<br>engine/scheduler.py"] -->|"prefill or decode"| M["Model<br>engine/model.py"]
        M <-->|keys and values| K["KV cache, one row per request<br>engine/kv_cache.py"]
        M -->|logits| P["Sampling<br>engine/sampling.py"]
        P -->|next tokens| S
    end
    Q --> S
    S -->|tokens| T["Text stream<br>server/text_stream.py"]
    T -->|server-sent events| C
```

At every step the scheduler lets waiting requests join (prefill), then runs the model
once to produce one token for every active request (decode). Finished requests leave
at once, and their slot goes to the next one.

Every part has a note with its decisions, tests, results and limitations:

| Part | Note |
|---|---|
| Model | [phase 1](docs/phase1-model.md) |
| KV cache | [phase 2](docs/phase2-kv-cache.md) |
| HTTP server | [phase 3](docs/phase3-naive-server.md) |
| Continuous batching | [phase 4](docs/phase4-continuous-batching.md) |
| Int8 quantization | [phase 5](docs/phase5-quantization.md) |
| Speculative decoding | [phase 6](docs/phase6-speculative-decoding.md) |
| Benchmarks | [phase 7](docs/phase7-benchmarks.md) |
| Docker, CI and this README | [phase 8](docs/phase8-polish.md) |

## Results

Google Colab T4, Qwen2.5-1.5B-Instruct in fp16, greedy, 64 new tokens per request,
mean of 3 runs:

| Clients | Naive, tokens/s | mini-infer, tokens/s | vLLM 0.35.0, tokens/s |
|---|---|---|---|
| 1 | 21.1 | 21.2 | 61.9 |
| 4 | 21.1 | 78.2 | 223.3 |
| 8 | 21.3 | 140.4 | 384.1 |
| 16 | 21.5 | 235.7 | 622.6 |
| 32 | 21.5 | 340.2 | 808.3 |

What did not get faster:

- **Batching** does nothing for a single client. With 32, each client's tokens arrive
  60 ms apart instead of 43.
- **Int8** makes the 1.5B weights 42% smaller, but decoding 2.0 to 2.2 times slower.
- **Speculative decoding** is 14% to 49% slower on the T4. The small model is not fast
  enough there to pay for its guesses.

The [phase 7 note](docs/phase7-benchmarks.md) has latency, memory, all settings and
the checks that the comparison is fair.

## Reproduce the results

Open `benchmarks/colab_servers.ipynb` in Google Colab with a T4 and follow its steps.
It takes about 70 minutes. The upload it asks for is a zip of `benchmarks`, `docs`,
`engine`, `server`, `tests` and `pyproject.toml`, called `mini-infer.zip`:

```text
python -m zipfile -c mini-infer.zip benchmarks docs engine server tests pyproject.toml
```

On your own Linux machine with an NVIDIA GPU and vLLM in an environment of its own:

```text
pip install -e ".[bench]"
python -m benchmarks.run_all --label my-gpu --hardware "my GPU" --vllm /path/to/vllm
```

Without vLLM, add `--servers naive batched`. Raw data, a table and a plot are saved in
or printed from `benchmarks/results/`. To redraw the plot above:
`python -m benchmarks.plots --label t4`.

## Tests

```text
pip install -e ".[test,bench]"
pytest -m "not parity"      fast, no downloads; CI runs these on Python 3.11 and 3.14
pytest -m parity            compares with transformers on the real model
```

## Limitations

- Only Qwen2.5 models with tied embeddings (0.5B and 1.5B are tested). Chat, `stop`,
  `n` and `logprobs` are not supported.
- No authentication or encryption. The commands above accept connections only from the
  same computer.
- One GPU at most. Every slot reserves memory for the longest allowed request.
- Prompts are prefilled one at a time, so a long prompt pauses all running requests.
- Speculative decoding works for single requests only.
- The Docker image was tested on a CPU. The GPU build described in the `Dockerfile` is
  untested.
