# Broca

Broca is a local AI inference server and Python library for NVIDIA and AMD GPUs
on Linux and Apple Silicon on macOS. It manages model downloads and serves text,
embeddings, decisions, speech, images, and video from your own machine.

All inference requests are asynchronous and go through a batch scheduler.
Text and embedding pipelines can process multiple requests in one backend
batch. The same async API can run on independent inference workers in a
distributed deployment.

Use Broca when you want to prototype against a local API or keep inference
inputs on hardware you control. GPU acceleration depends on the model and
installed runtime. Use CUDA for NVIDIA, ROCm for supported AMD GPUs, and
Metal or MPS for Apple Silicon.
[llama.cpp accelerator builds](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md),
[PyTorch ROCm](https://docs.pytorch.org/docs/stable/notes/hip.html),
[PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html).

## Usage

Use Python 3.13 or 3.14. From a checkout, run `uv sync --locked` to install
Broca with its inference backends.

### Define a custom AI model

Create an `AiModel` with a Hugging Face repository ID in `lab/model` form.
Choose assets that match the pipeline's backend. For example, save this
text-only EmbeddingGemma configuration as `model.py`.

```python
from broca import AiModel

model = AiModel(
    id="unsloth/embeddinggemma-2-GGUF",
    type="embedding",
    file="embeddinggemma-2-Q8_0.gguf",
    context_window=2048,
)
```

Set `clip` for a compatible multimodal projector or `weights_repo` if the
checkpoint lives in a separate repository. Use `revision` and `weights_revision`
to pin those repositories independently. `AiModel.model_json_schema()` describes
every field. Broca stores assets under `~/ai/{lab}/{model}` and reads gated model
credentials from the Hugging Face credential store or `HF_TOKEN`.

### Run an inference pipeline

Pass your configuration to the matching pipeline class. Download the selected
assets, load the backend, await inference, then unload the backend when done.
Save this example alongside `model.py` and run it with `uv run python infer.py`.

```python
import asyncio

from broca.inference.embedding import EmbeddingPipeline

from model import model

pipeline = EmbeddingPipeline(model=model)
asyncio.run(pipeline.model.download())
pipeline.load()
try:
    result = asyncio.run(pipeline.infer(["A short example"]))
    print(result.vectors[0][:5])
finally:
    pipeline.unload()
```

Each pipeline class uses its built-in model when constructed without arguments.
Each modality package also exports a shared default instance as `pipeline`.

| Import from | Pipeline class | Default model | Backend |
| --- | --- | --- | --- |
| `broca.inference.audio` | `AudioPipeline` | Bark Small (`suno/bark-small`) | Transformers |
| `broca.inference.decision` | `DecisionPipeline` | Bekko System One v0 400M (`hotchpotch/bekko-system-one-v0-400m`) | Sentence Transformers |
| `broca.inference.embedding` | `EmbeddingPipeline` | EmbeddingGemma 2 (`unsloth/embeddinggemma-2-GGUF`) | llama.cpp |
| `broca.inference.images` | `ImagePipeline` | FLUX 3 Image Klein (`black-forest-labs/flux-3-image-klein`) | Diffusers |
| `broca.inference.text` | `TextPipeline` | Gemma 4 E4B IT (`unsloth/gemma-4-E4B-it-GGUF`) | llama.cpp |
| `broca.inference.video` | `VideoPipeline` | Wan 2.2 TI2V 5B (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`) | Diffusers |

The image and video defaults load quantized transformer weights from
`unsloth/flux-3-image-klein-GGUF` and `unsloth/Wan2.2-TI2V-5B-GGUF`,
respectively.

### Choose an embedding task

`POST /v1/embeddings` accepts an optional `task` for the whole batch. The default
`document` adds `title: none | text: ` to each string, including input that looks
like a prompt. Use `search_query` for plain search text, or `preformatted` to
pass an exact string through unchanged, for example a document with a title.

```json
{
  "model": "unsloth/embeddinggemma-2-GGUF",
  "input": ["title: Account access | text: How to reset a forgotten password."],
  "task": "preformatted"
}
```

With the OpenAI Python client, pass `extra_body={"task": "preformatted"}`.
Forward this field through any proxy. Use separate requests for different tasks,
or supply a preformatted batch where each string already includes its instruction.
Other task values are `classification`, `similarity`, `clustering`,
`question_answering`, `fact_checking`, and `code_retrieval`. Broca applies the
[EmbeddingGemma 2 instructions](https://gemma.ai/models/embeddinggemma/model-card-v2/)
for those tasks. The Python pipeline accepts the same names via `EmbeddingOptions`.

### Read inference throughput

Call `pipeline.throughput_history()` in Python or `GET /system/throughput` for
the server process's configured pipelines. Each history has a model ID, a unit,
and up to 300 completed one-second samples in chronological order. Each sample
contains its start time in Unix seconds and the work recorded in that second.
Idle seconds have a value of zero. Histories are held in memory and survive
model unloads within the same process.

Text and embeddings report tokens per second. Native text decoding and media
embedding record each successful batch as it runs. Multimodal chat and text
embedding record the backend's token totals when the call returns. Images report
final images per second. Audio and video report playback seconds per second,
credited in the second the encoded output finishes.

### Run the inference server with FastAPI

Mount Broca's exported router in a FastAPI app. Save this as `app.py`.

```python
from fastapi import FastAPI

from broca import broca_router

app = FastAPI()
app.include_router(broca_router)
```

```bash
uv run --locked uvicorn app:app --host 127.0.0.1 --port 9001
```

The router mounts the inference API under `/v1` and FastAPI serves interactive
API docs at `http://localhost:9001/docs`.

Image generation returns token `usage` in the JSON response or the final
`image_generation.completed` event. Speech streaming includes it in the final
`speech.audio.done` event. Binary speech and video responses carry the same
JSON counts in the `X-Broca-Usage` response header.

Media usage counts the unpadded text prompt. Speech output counts the generated
acoustic codes decoded into the audio. Image and video diffusion produce
continuous latents, so their discrete output token count is zero.

### Run the published package or container

Install a published version with `pip install broca`, then start the server with
`python -m broca`.

On macOS, use the [LaunchAgent setup](runtime/apple/README.md) to start Broca at
login and run it in the background.

The Docker image runs on Linux x86-64. This command persists downloaded models
in the `broca-models` volume and exposes the server on localhost.

```bash
docker run --rm --publish 127.0.0.1:9001:9001 \
  --mount source=broca-models,target=/home/broca/ai \
  lange-labs/mesh:latest
```

For CUDA, install the NVIDIA Container Toolkit and a driver compatible with
CUDA 13.2 on the host, then add `--gpus all` to the command. You can check both
inference backends on the host without downloading a model.

```bash
docker run --rm --gpus all --entrypoint python lange-labs/mesh:latest \
  -c 'import llama_cpp, torch; assert torch.cuda.is_available(); assert llama_cpp.llama_supports_gpu_offload()'
```

## Dashboard

Open the dashboard at `http://localhost:9001/` to download, load, and test models
from the built-in catalog.

![Broca inference dashboard](docs/images/dashboard.png)

## Development

```bash
uv run ruff check .
uv run --locked pytest -q
node --test tests/*.mjs
uv build
```

For joint development with a sibling Mesh checkout, install its Python package
in Broca's environment in editable mode.

```bash
uv sync --locked
uv pip install -e '../mesh/mesh/python[fastapi]'
uv run --no-sync pytest -q
```

New Python processes pick up changes in the Mesh checkout. Use `--no-sync` to
keep the editable installation when running Broca commands. A regular `uv sync`
restores the published version from `uv.lock`, which currently uses the legacy
tool decorator.

The benchmarks use an OpenAI-compatible server on `http://127.0.0.1:8080/v1`.
With a compatible server running, use
`uv run --group benchmarks python tests/benchmarks/gemma_4_llama_cpp.py` or
`uv run --group benchmarks python tests/benchmarks/gemma_4_mlx_vlm.py`.
