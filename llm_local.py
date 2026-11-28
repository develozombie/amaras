"""Offline MLX inference on one dedicated thread for Metal stream affinity."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, TypeVar

from llm_eval import IMPROVED_MODEL

_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="amaras-mlx")
T = TypeVar("T")


def run_local(operation: Callable[[], T]) -> T:
    return _WORKER.submit(operation).result()


@dataclass(frozen=True)
class Generation:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float
    sources: tuple[dict, ...] = ()


@lru_cache(maxsize=1)
def local_model():
    from huggingface_hub import snapshot_download
    from mlx_lm import load

    # Match MLX runtime files; repository documentation is not required offline.
    path = snapshot_download(IMPROVED_MODEL, local_files_only=True, allow_patterns=[
        "*.json", "model*.safetensors", "*.py", "tokenizer.model",
        "*.tiktoken", "tiktoken.model", "*.txt", "*.jsonl", "*.jinja",
    ])
    return load(path)


def generate_messages(messages: list[dict[str, str]]) -> Generation:
    return run_local(lambda: _generate_messages(messages))


def _generate_messages(messages: list[dict[str, str]]) -> Generation:
    try:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        model, tokenizer = local_model()
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        start = time.perf_counter()
        chunks = []
        last = None
        for chunk in stream_generate(
            model, tokenizer, prompt=prompt, max_tokens=260,
            sampler=make_sampler(temp=0),
            logits_processors=make_logits_processors(repetition_penalty=1.1),
        ):
            chunks.append(chunk.text)
            last = chunk
        if last is None or last.finish_reason != "stop":
            raise RuntimeError("Respuesta LLM truncada por límite de tokens; no se mostrará como completa. Prueba una pregunta más concreta.")
        text = "".join(chunks).strip()
        return Generation(
            text, IMPROVED_MODEL, len(tokenizer.encode(prompt)),
            len(tokenizer.encode(text)), time.perf_counter()-start,
        )
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "LLM local no disponible. Requiere Apple Silicon, requirements-llm.txt "
            "y los pesos descargados con llm_eval.py --mejorado. No se generó una respuesta."
        ) from error
