# mini-infer

[![tests](https://github.com/Diptyajeet/mini-infer/actions/workflows/tests.yml/badge.svg)](https://github.com/Diptyajeet/mini-infer/actions/workflows/tests.yml)

**A small server that runs a large language model (LLM) for many users at once,
written from scratch in PyTorch.**

You send it a prompt over HTTP, and it streams back the model's answer. The parts that
make this work and make it fast are implemented here, in readable code, instead of
being imported from an inference library.

- **15.8 times the throughput** of serving one request at a time, with 32 clients on
  a T4 GPU.
- **First token in 1.1 seconds instead of 91** (median) under the same load.
- **Runs on NVIDIA and AMD GPUs** with the same code: measured on a T4 and on a Radeon
  RX 9070 XT.
- **Checked against Hugging Face transformers**, and benchmarked against
  [vLLM](https://github.com/vllm-project/vllm), a production inference server. vLLM
  is still 2.4 times faster on the T4 and 5.5 times on the RX 9070 XT; the
  [results](#results) show where.

![Speed and latency of the three servers](benchmarks/results/t4-servers.png)

**Contents:** [What is inside](#what-is-inside) · [Quick start](#quick-start) ·
[How it works](#how-it-works) · [Results](#results) · [Tests](#tests) ·
[Limitations](#limitations) · [License](#license)

## What is inside

An LLM writes its answer one token (a word or part of a word) at a time. Each part of
this project deals with one problem that this causes:

| Part | In simple words | Code |
|---|---|---|
| Model | Qwen2.5 built layer by layer, loading the published weights | [model.py](engine/model.py) |
| KV cache | Remembers earlier tokens, so they are not processed again for every new one | [kv_cache.py](engine/kv_cache.py) |
| Continuous batching | Runs many requests together; they can join and leave at every step | [scheduler.py](engine/scheduler.py) |
| Sampling | Chooses the next token: greedy, temperature or top-p | [sampling.py](engine/sampling.py) |
| Int8 quantization | Stores weights in 8 bits to save memory | [quantize.py](engine/quantize.py) |
| Speculative decoding | A small model guesses the next tokens and the large one checks them | [speculative.py](engine/speculative.py) |
| HTTP server | An OpenAI-style completions API with streaming | [app.py](server/app.py) |

## Quick start

The first start downloads Qwen2.5-0.5B-Instruct (about 1 GB). No GPU is needed: the
server uses a GPU if PyTorch finds one, and the CPU otherwise. On a CPU it needs about
3 GB of free memory, or about 1.5 GB with `--dtype float16`. An AMD GPU needs PyTorch
for ROCm; the [phase 9 note](docs/phase9-gpu-comparison.md#running-it) has the steps
that worked on one PC with WSL2, the only AMD system tested.

### 1. Get the code

```text
git clone https://github.com/Diptyajeet/mini-infer.git
cd mini-infer
```

### 2. Start the server

Choose one of these. The server is ready when it prints `Uvicorn running on ...`.

**Docker:**

```text
docker build -t mini-infer .
docker run --rm -p 127.0.0.1:8000:8000 -v mini-infer-models:/models mini-infer
```

**Python 3.11 or newer, on Linux or macOS:**

```text
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python -m server.app
```

**Python 3.11 or newer, on Windows (PowerShell):**

```text
python -m venv .venv
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m server.app
```

### 3. Send a request

The easiest way is in the browser: open <http://127.0.0.1:8000/docs>, then
`POST /v1/completions`, choose "Try it out" and send this:

```json
{"prompt": "The capital of France is", "max_tokens": 12, "temperature": 0}
```

<details>
<summary>From a terminal instead</summary>

Linux or macOS, streaming the answer token by token:

```text
curl -N http://127.0.0.1:8000/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_tokens": 12, "temperature": 0, "stream": true}'
```

PowerShell:

```text
$body = '{"prompt": "The capital of France is", "max_tokens": 12, "temperature": 0}'
(Invoke-RestMethod http://127.0.0.1:8000/v1/completions -Method Post -ContentType application/json -Body $body).choices[0].text
```

</details>

### Options

Add these to the end of the start command, with Docker too.
`python -m server.app --help` lists all of them.

| Option | Effect |
|---|---|
| `--model Qwen/Qwen2.5-1.5B-Instruct` | the larger model |
| `--max-slots 32` | requests that run together (default 8) |
| `--quantize int8` | less memory, but slower |
| `--mode naive` | one request at a time, the baseline |
| `--mode naive --draft-model Qwen/Qwen2.5-0.5B-Instruct` | speculative decoding, for the larger model |

## How it works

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

1. A request arrives over HTTP and waits in a queue.
2. When a slot is free, the scheduler lets it in. The model reads the whole prompt
   once (**prefill**) and saves the result in the KV cache.
3. The model then runs again and again, each time producing one new token for every
   active request (**decode**).
4. Each token is sent to its client straight away. A finished request leaves at once,
   and the next one takes its slot.

Every part has a design note with its decisions, tests, results and limitations:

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
| Comparison of two GPUs | [phase 9](docs/phase9-gpu-comparison.md) |

## Results

Three servers ran the same model under the same load. "Naive" is this project serving
one request at a time. Google Colab T4, Qwen2.5-1.5B-Instruct in fp16, greedy, 64 new
tokens per request, mean of 3 runs:

| Clients | Naive, tokens/s | mini-infer, tokens/s | vLLM 0.35.0, tokens/s |
|---|---|---|---|
| 1 | 21.1 | 21.2 | 61.9 |
| 4 | 21.1 | 78.2 | 223.3 |
| 8 | 21.3 | 140.4 | 384.1 |
| 16 | 21.5 | 235.7 | 622.6 |
| 32 | 21.5 | 340.2 | 808.3 |

### T4 and RX 9070 XT

The same benchmark on a PC with an AMD Radeon RX 9070 XT (RX), in tokens/s:

![Tokens per second on both machines](benchmarks/results/compare-t4-rx9070xt.png)

| Clients | Naive, T4 | Naive, RX | mini-infer, T4 | mini-infer, RX | vLLM, T4 | vLLM, RX |
|---|---|---|---|---|---|---|
| 1 | 21.1 | 38.2 | 21.2 | 38.5 | 61.9 | 164.7 |
| 4 | 21.1 | 38.0 | 78.2 | 134.9 | 223.3 | 597.0 |
| 8 | 21.3 | 38.0 | 140.4 | 244.1 | 384.1 | 1062.1 |
| 16 | 21.5 | 37.7 | 235.7 | 405.2 | 622.6 | 1880.1 |
| 32 | 21.5 | 36.5 | 340.2 | 590.6 | 808.3 | 3269.0 |

mini-infer is 1.7 to 1.8 times as fast there, vLLM 2.7 to 4.0 times. Our server does not
use the faster GPU fully, probably because it starts many small operations from Python.

This compares two whole machines, not only two GPUs: the processor, operating system,
driver and some software versions differ too. The PC ran Linux inside Windows (WSL2),
where GPU memory could not be measured. Details are in the
[phase 9 note](docs/phase9-gpu-comparison.md).

### What did not get faster

- **Batching** does nothing for a single client. With 32, each client's tokens arrive
  60 ms apart instead of 43 on the T4, and 39 instead of 26 on the RX (median).
- **Int8** makes the 1.5B weights 42% smaller than fp16, but decoding 2.0 to 2.2 times
  slower on the T4 and 1.6 times on the RX.
- **Speculative decoding** in fp16 is 14% to 49% slower on the T4 and 11% to 47% on the
  RX. The small model is not fast enough to pay for its guesses.

The [phase 7 note](docs/phase7-benchmarks.md) has latency, memory, all settings, the
checks that the comparison is fair, and likely reasons why vLLM is faster.

<details>
<summary><b>Reproduce the results</b></summary>

Open `benchmarks/colab_servers.ipynb` in Google Colab with a T4 and follow its steps.
It takes about 70 minutes. The upload it asks for is a zip of `benchmarks`, `docs`,
`engine`, `server`, `tests` and `pyproject.toml`, called `mini-infer.zip`:

```text
python -m zipfile -c mini-infer.zip benchmarks docs engine server tests pyproject.toml
```

On your own Linux machine with an NVIDIA GPU and vLLM in an environment of its own (for
an AMD GPU, see the [phase 9 note](docs/phase9-gpu-comparison.md#running-it)):

```text
pip install -e ".[bench]"
python -m benchmarks.run_all --label my-gpu --hardware "my GPU" --vllm /path/to/vllm
```

Without vLLM, add `--servers naive batched`. Raw data, a table and a plot are saved in
or printed from `benchmarks/results/`. To redraw the plot above:
`python -m benchmarks.plots --label t4`. To compare two machines, add
`--compare rx9070xt`.

</details>

## Tests

The tests check that the model's logits match transformers within a small tolerance,
that greedy output is the same with and without the KV cache, and that requests in a
batch get the same greedy output as they would alone (in float32 on a CPU).

```text
pip install -e ".[test,bench]"
pytest -m "not parity"      fast, no downloads; CI runs these on Python 3.11 and 3.14
pytest -m parity            compares with transformers on the real model
```

## Project structure

```text
engine/       model, KV cache, scheduler, sampling, quantization, speculative decoding
server/       HTTP API and text streaming
benchmarks/   load generator, Colab notebooks, raw results and plots
tests/        fast tests, and comparisons with transformers on the real model
docs/         one design note per phase
```

## Limitations

- Only Qwen2.5 models with tied embeddings (0.5B and 1.5B are tested). Chat, `stop`,
  `n` and `logprobs` are not supported.
- No authentication or encryption. The commands above accept connections only from the
  same computer.
- One GPU at most. Every slot reserves memory for the longest allowed request.
- Prompts are prefilled one at a time, so a long prompt pauses all running requests.
- Speculative decoding works for single requests only.
- The Docker image was tested on a CPU. The NVIDIA build described in the `Dockerfile` is
  untested, and there is none for AMD.

## License

[MIT](LICENSE). The Qwen2.5 weights are downloaded separately and have their own license.
