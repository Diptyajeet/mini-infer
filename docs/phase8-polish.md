# Phase 8: polish

A new user can now run the server by following only the README: with Docker, or with
Python in a virtual environment. CI runs the fast tests on clean machines.

## Decisions

**The Docker image is for the CPU by default.** It works on every computer and is
1.58 GB. PyTorch gets a layer of its own, so a code change does not download it again.
For NVIDIA GPUs, `TORCH_INDEX` selects another PyTorch build.

**The model is not in the image.** It is downloaded on the first start into a volume,
so the image stays small and works with any supported model.

**The server listens on 0.0.0.0 inside the container only.** Otherwise the published
port could not reach it. The README publishes the port on 127.0.0.1, because the
server has no authentication. The process does not run as root.

**CI runs the fast tests, on Python 3.11 and 3.14.** These are the oldest supported
version and the one used for development. The tests with the real model need a large
download and stay manual.

**The benchmark command draws the plot too.** This was part of Phase 7 and was missed
there. `benchmarks/plots.py` redraws it from saved results without measuring again.
Time to first token has a logarithmic axis: it ranges from 0.07 to 91 seconds.

## A bug only a clean install could show

The first container crashed at startup:

```text
AttributeError: 'tokenizers.Tokenizer' object has no attribute 'token_to_id'
```

`tokenizers` 1.0.0 no longer has this method. The development environment never
installed that version, because `transformers`, which only the tests need, requires an
older one. A user who installs just the server got 1.0.0. `pyproject.toml` now requires
`tokenizers<1`.

CI installs the test dependencies too, so it would not have found this. Only starting
the real image did.

## What was checked

- The image was built and started on a laptop. A completion, a streamed completion,
  four requests at once, the health check and a clean stop all worked. This was in
  fp16, because Docker had only 2 GB of free memory.
- The workflow's install and test commands ran in clean Linux containers with Python
  3.11 and 3.14, with the network off during the tests: 182 passed in both.
- The Windows steps of the README were followed in a fresh copy with a new virtual
  environment, in float32. The server's memory peaked at 2.5 GB.

## Limitations

- The workflow has not run on GitHub yet; that needs a repository.
- The image for NVIDIA GPUs was not built or tested.
- Docker with the default float32 was not run, for lack of memory.
- The README's Linux and macOS steps were not followed one by one. macOS is untested.
- Apart from `tokenizers<1`, versions are not fixed, so a future release of a
  dependency may break a new installation.
- The image has no NumPy, so PyTorch prints a warning at startup. It is harmless.
