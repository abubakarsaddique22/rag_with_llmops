from __future__ import annotations

# ---------------------------------------------------------
# DEEPEVAL TIMEOUTS (deepeval import hone se PEHLE set hone chahiye)
# Slow reasoning judge (gpt-oss cloud) + max_concurrent=1 ma baad wale test
# cases semaphore ka intezar karte hain, aur wo intezar bhi time budget
# ma count hota ha. Is liye budget barha diya.
# ---------------------------------------------------------
import os

os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "3600")     # ek task ka total budget
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "300")   # judge ki ek call ka limit
os.environ.setdefault("DEEPEVAL_TASK_GATHER_BUFFER_SECONDS_OVERRIDE", "120")    # gather/cleanup buffer
# ---------------------------------------------------------
# Ye 3 DEEPEVAL_* environment variables DeepEval khud parhta ha (import ke waqt
# apni settings banate hue), is liye inhe deepeval import se PEHLE set karna zaroori ha.
#   PER_TASK_TIMEOUT      -> ek metric ka ek test case pe poora kaam (saari judge
#                            calls + retries + semaphore ka intezar) kitni der tak
#                            chal sakta ha. Is se zyada = timeout error. (3600s = 1 ghanta)
#   PER_ATTEMPT_TIMEOUT   -> judge LLM ki EK call kitni der tak. Slow reasoning
#                            model ke liye 300s.
#   TASK_GATHER_BUFFER    -> saare async tasks ikathe (gather) karte waqt extra
#                            buffer time, taake cleanup ke dauran kaam kat na jaye.
# os.environ.setdefault -> sirf tab set karo jab pehle se set na ho, yani .env /
# terminal ma aap ne value di ho to wohi chalegi.
# ---------------------------------------------------------

import json
import re
import time
import asyncio
import logging

from dotenv import load_dotenv
from openai import OpenAI, AsyncOpenAI
from pydantic import BaseModel

from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseEmbeddingModel
from langchain_ollama import OllamaEmbeddings

try:
    import json_repair                     # pip install json-repair
except ImportError:                        # na ho to bhi chalay, bas repair fallback off
    json_repair = None



# .env se OLLAMA_API_KEY waghera (get_judge import ke waqt hi chal sakta ha)
load_dotenv()

log = logging.getLogger("judge")



# =========================================================
# CONFIG (sab params.yaml se; PYTHONPATH me src hona chahiye)
# =========================================================
from config.parameter_config import params_config

evaluation_params = params_config.evaluation
async_params = evaluation_params.async_config

JUDGE_MODEL = evaluation_params.judge_llm
OLLAMA_BASE_URL = "http://localhost:11434/v1"        # local Ollama server
OLLAMA_CLOUD_BASE_URL = "https://ollama.com/v1"      # Ollama Cloud (direct API)
OLLAMA_API_KEY = "ollama"   # local server ke liye: Ollama ignore karta hai, OpenAI client ko chahiye
OLLAMA_MAX_CONCURRENT = async_params.max_concurrent
OLLAMA_TIMEOUT = 300.0
OLLAMA_MAX_RETRIES = 4


def _resolve_endpoint(model: str) -> tuple[str, str, str]:
    """(model_name, base_url, api_key) -- kahan baat karni ha.

    OLLAMA_API_KEY set ho aur model "-cloud" wala ho -> seedha Ollama Cloud
    (GitHub Actions jaisi jagah jahan local Ollama server nahi hota). Direct API
    par "-cloud" suffix nahi lagta: gpt-oss:20b-cloud -> gpt-oss:20b.
    Warna local server (jaisa pehle tha).
    """
    cloud_key = os.environ.get("OLLAMA_API_KEY")
    if cloud_key and model.endswith("-cloud"):
        return model.removesuffix("-cloud"), OLLAMA_CLOUD_BASE_URL, cloud_key
    return model, OLLAMA_BASE_URL, OLLAMA_API_KEY


def _is_rate_limit(err: Exception) -> bool:
    text = str(err).lower()
    return "429" in text or "too many concurrent" in text or "rate limit" in text


def _wait_seconds(err: Exception, attempt: int) -> float:
    # Rate limit ko asli cooldown chahiye, chota backoff wapas 429 hi khayega.
    return 10 * (attempt + 1) if _is_rate_limit(err) else 2 ** attempt


# =========================================================
# OLLAMA JUDGE
# =========================================================

class OllamaJudge(DeepEvalBaseLLM):
    """DeepEval-compatible judge jo Ollama ke OpenAI-compatible /v1 endpoint se
    baat karta ha (local server ya Ollama Cloud -- same code, sirf URL alag)."""

    def __init__(
        self,
        model: str = JUDGE_MODEL,
        base_url: str | None = None,
        api_key: str | None = None,
        max_retries: int = OLLAMA_MAX_RETRIES,
        timeout: float = OLLAMA_TIMEOUT,
        max_concurrent: int = OLLAMA_MAX_CONCURRENT,
    ):
        # base_url / api_key na diye hon to model ke hisab se local ya cloud chunna jata ha
        model, resolved_url, resolved_key = _resolve_endpoint(model)
        base_url = base_url or resolved_url
        api_key = api_key or resolved_key

        self.model = model
        self.base_url = base_url
        self.max_retries = max_retries
        self.max_concurrent = max_concurrent

        # Ollama API key ignore karta ha, lekin OpenAI client ko chahiye.
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.async_client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

        # Semaphore lazily banta ha. Har evaluate() call apna naya event loop
        # chala sakta ha, aur asyncio.Semaphore ek loop se bandh jata ha.
        # Loop badle to naya semaphore -> "bound to a different event loop" error nahi.
        self._semaphore = None
        self._semaphore_loop = None

    # ---------- DeepEval required ----------
    def load_model(self):
        return self.client

    def get_model_name(self):
        return f"ollama/{self.model}"

    # ---------- request ----------
    def _build_kwargs(self, prompt: str, schema, attempt: int = 0):
        kwargs = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt if schema is None else (
                prompt
                + "\n\nReturn ONLY a valid JSON object matching this JSON schema, with no extra text:\n"
                + json.dumps(schema.model_json_schema())
            )}],
            # attempt 0 -> 0.0, phir 0.3, 0.6, 0.9
            # (temperature 0 par retry ka wohi output aata ha, is liye barhate hain)
            "temperature": min(0.3 * attempt, 0.9),
            "max_tokens": 8000,
            "reasoning_effort": "low",
        }

        # DeepEval pydantic schema deta ha (score + reason waghera).
        # Ollama ko bolo exactly wohi JSON shape wapas kare.
        if schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "deepeval_output",
                    "strict": False,
                    "schema": schema.model_json_schema(),
                },
            }

        return kwargs

    # ---------- response ----------
    @staticmethod
    def _extract(response) -> str:
        choice = response.choices[0]
        content = choice.message.content

        if not content:
            raise ValueError(
                f"Ollama judge returned an empty response (finish_reason={choice.finish_reason})"
            )

        return content

    @staticmethod
    def _parse(content: str, schema):
        if schema is None:
            return content

        # ```json fences hata do (kuch models response_format ke bawajood lagate hain)
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())

        try:
            return OllamaJudge._validate(schema, cleaned)
        except Exception:
            if json_repair is None:
                raise
            # missing ] / } jaisi choti ghaltiyan yahan theek ho jati hain
            data = json_repair.loads(cleaned)
            return schema.model_validate(data)

    @staticmethod
    def _validate(schema, text: str):
        try:
            return schema.model_validate_json(text)
        except Exception as first_err:
            if json_repair is not None:
                try:
                    data = json_repair.loads(text)
                    if isinstance(data, dict) and data:
                        return schema.model_validate(data)
                except Exception:
                    pass
            # model ne JSON ke bajaye plain text diya: agar schema me sirf ek field
            # hai (jaise Response.response) to text usi me daal do
            fields = list(schema.model_fields)
            if len(fields) == 1:
                return schema.model_validate({fields[0]: text})
            raise first_err

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self.max_concurrent)
            self._semaphore_loop = loop
        return self._semaphore

    # ---------- DeepEval interface ----------
    def generate(self, prompt: str, schema: BaseModel | None = None):
        last_err = None

        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    **self._build_kwargs(prompt, schema, attempt)
                )
                return self._parse(self._extract(response), schema)
            except Exception as e:  # noqa: BLE001 -- har transient error pe retry
                last_err = e
                if attempt < self.max_retries - 1:
                    wait_s = _wait_seconds(e, attempt)
                    log.warning("judge retry %d/%d in %.0fs: %s", attempt + 1, self.max_retries, wait_s, e)
                    time.sleep(wait_s)

        raise ValueError(f"Ollama judge failed after {self.max_retries} retries: {last_err}")

    async def a_generate(self, prompt: str, schema: BaseModel | None = None):
        last_err = None
        semaphore = self._get_semaphore()

        for attempt in range(self.max_retries):
            try:
                # semaphore sirf request ke dauran pakro, sleep ke dauran nahi,
                # taake retry wali call doosri calls ko block na kare
                async with semaphore:
                    response = await self.async_client.chat.completions.create(
                        **self._build_kwargs(prompt, schema, attempt)
                    )
                return self._parse(self._extract(response), schema)
            except Exception as e:  # noqa: BLE001
                last_err = e
                if attempt < self.max_retries - 1:
                    wait_s = _wait_seconds(e, attempt)
                    log.warning("judge retry %d/%d in %.0fs: %s", attempt + 1, self.max_retries, wait_s, e)
                    await asyncio.sleep(wait_s)

        raise ValueError(f"Ollama judge failed after {self.max_retries} retries: {last_err}")


# =========================================================
# SHARED INSTANCE
# =========================================================
_judges: dict[str, OllamaJudge] = {}


def get_judge(model: str | None = None) -> OllamaJudge:
    """Poore run ke liye ek hi judge instance (har model ka ek).
    Har eval file isay call kare, khud OllamaJudge() na banaye, taake
    config change (.env) har metric pe ek jaisa lage."""
    model = model or JUDGE_MODEL
    if model not in _judges:
        _judges[model] = OllamaJudge(model=model)
        print(f"[judge] {_judges[model].model} @ {_judges[model].base_url} (max_concurrent={OLLAMA_MAX_CONCURRENT})")
    return _judges[model]


# =========================================================
# OLLAMA EMBEDDER (deepeval Synthesizer ke liye, warna OpenAI embeddings maangta hai)
# =========================================================
class OllamaEmbedder(DeepEvalBaseEmbeddingModel):
    def __init__(self, model: str):
        self.model = model
        self._emb = OllamaEmbeddings(model=model)

    def load_model(self):
        return self._emb

    def embed_text(self, text: str):
        return self._emb.embed_query(text)

    def embed_texts(self, texts):
        return self._emb.embed_documents(texts)

    async def a_embed_text(self, text: str):
        return await self._emb.aembed_query(text)

    async def a_embed_texts(self, texts):
        return await self._emb.aembed_documents(texts)

    def get_model_name(self):
        return f"ollama/{self.model}"


def get_embedder(model: str) -> OllamaEmbedder:
    return OllamaEmbedder(model)


# quick smoke test: python judge.py
if __name__ == "__main__":
    class _Check(BaseModel):
        verdict: str
        reason: str

    j = get_judge()
    print("plain :", j.generate("Reply with one word: hello"))
    print("schema:", j.generate('Is 2+2=4? Reply as JSON with keys "verdict" (yes/no) and "reason".', schema=_Check))
