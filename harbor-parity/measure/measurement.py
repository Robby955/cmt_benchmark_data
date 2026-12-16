"""Local, independent CMT measurements. Each phase/side/index has its own reservation."""

import asyncio
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import cmt_benchmark.agent as agent_module
import openai
from cmt_benchmark.single_turn import (
    OPENROUTER_URL,
    PARITY_PROFILE,
    completion_options,
    request_hash,
)
from openai.types.chat import ChatCompletion

ROOT = Path(__file__).resolve().parent
PHASE = os.environ["CMT_PHASE"]
assert PHASE in ("sanity", "round1", "round2", "round3")
INDICES = [1, 4, 9, 16, 37] if PHASE == "sanity" else list(range(50))
REQUESTS = json.loads((ROOT / "native-requests.json").read_text())
PLAN = json.loads((ROOT.parent / "request-check.json").read_text())
assert len(REQUESTS) == 50 and PLAN[
    "planned_options_excluded_from_message_comparison"
] == completion_options(PARITY_PROFILE)


def stamp():
    return datetime.now(UTC).isoformat()


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_bytes(
        data
        if isinstance(data, bytes)
        else (json.dumps(data, indent=2) + "\n").encode()
    )
    temp.replace(path)


class MeasuredClient:
    def __init__(self, profile, side="harbor"):
        assert profile == PARITY_PROFILE
        self.side = side
        self.chat = SimpleNamespace(completions=self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def create(self, **kwargs):
        opts = completion_options(PARITY_PROFILE)
        [i] = [j for j in INDICES if {**REQUESTS[j], **opts} == kwargs]
        original = REQUESTS[i]
        req_hash = request_hash(original)
        assert (
            req_hash
            == PLAN["requests"][i]["original_sha256"]
            == PLAN["requests"][i]["harbor_sha256"]
        )
        expected = {**original, **opts.pop("extra_body"), **opts}
        wire = request_hash(expected)
        root = ROOT / "runs" / PHASE / self.side
        private = ROOT / "raw" / PHASE / self.side
        for d in (root, private):
            d.mkdir(exist_ok=True, parents=True)
        slug = f"cmt-{i:03d}"
        record = root / (slug + ".json")
        answer = root / (slug + ".txt")
        raw = private / (slug + ".json")
        lock = private / (slug + ".dispatch")
        meta = {
            "index": i,
            "side": self.side,
            "phase": PHASE,
            "model": original["model"],
            "request_sha256": req_hash,
            "wire_sha256": wire,
        }
        if raw.exists():
            previous = json.loads(lock.read_text())
            assert {k: previous[k] for k in meta} == meta
            response = ChatCompletion.model_validate_json(raw.read_bytes())
            meta = previous
        else:
            if os.environ.get("CMT_REPLAY_ONLY") == "1":
                raise RuntimeError("Replay requires an existing paid receipt")
            if os.environ.get("CMT_LIVE") != "1":
                raise RuntimeError("Use run.sh --live to run a paid phase")
            key = os.environ["CMT_API_KEY"].strip()

            async def verify(http):
                if (
                    str(http.url) != OPENROUTER_URL + "/chat/completions"
                    or json.loads(http.content) != expected
                ):
                    raise ValueError("Unexpected HTTP request")
                meta["started_at"] = stamp()
                with lock.open("x") as f:
                    json.dump(meta, f)

            async with openai.AsyncOpenAI(
                api_key=key, base_url=OPENROUTER_URL, timeout=600.0, max_retries=0
            ) as client:
                client._client.event_hooks["request"].append(verify)
                for retry in range(5):
                    try:
                        response = await client.chat.completions.create(**kwargs)
                        break
                    except json.JSONDecodeError as error:
                        if error.doc.strip() or retry >= 4:
                            raise
                        lock.rename(private / (slug + f".{time.time_ns()}.nojson"))
                        print(
                            stamp(),
                            slug,
                            self.side,
                            "Empty HTTP body, retrying same request",
                            flush=True,
                        )
                        await asyncio.sleep(3)
                        continue
                    except openai.OpenAIError as e:
                        status = getattr(e, "status_code", None)
                        print(
                            stamp(),
                            slug,
                            self.side,
                            type(e).__name__,
                            status,
                            flush=True,
                        )
                        if isinstance(e, openai.APIConnectionError) and retry < 4:
                            lock.rename(private / (slug + f".{time.time_ns()}.network"))
                            await asyncio.sleep(5 * 2**retry)
                            continue
                        if status == 429 and retry < 4:
                            lock.rename(private / (slug + f".{time.time_ns()}.429"))
                            await asyncio.sleep(10 * 2**retry)
                            continue
                        raise RuntimeError(
                            f"Failed inference {slug}: {type(e).__name__} {status}"
                        ) from None
            save(raw, response.model_dump_json().encode())
        choice = response.choices[0]
        content = choice.message.content
        if not content and choice.message.refusal:
            content = choice.message.refusal
        if content is None and choice.finish_reason == "length":
            assert response.usage.completion_tokens == expected["max_tokens"]
            meta["no_final_answer"] = True
            data = b""
        else:
            assert isinstance(content, str) and choice.finish_reason != "error"
            data = content.encode()
        usage = response.usage
        meta.update(
            answer_sha256=hashlib.sha256(data).hexdigest(),
            completion_id=response.id,
            served_model=response.model,
            provider=response.provider,
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            reasoning_tokens=getattr(
                usage.completion_tokens_details, "reasoning_tokens", None
            ),
            cost_usd=float(usage.cost),
            finished_at=datetime.fromtimestamp(raw.stat().st_mtime, UTC).isoformat(),
        )
        if record.exists():
            assert (
                json.loads(record.read_text()) == meta and answer.read_bytes() == data
            )
        else:
            save(answer, data)
            save(record, meta)
        print(
            stamp(),
            self.side,
            slug,
            meta["served_model"],
            meta["provider"],
            meta["completion_tokens"],
            meta["cost_usd"],
            flush=True,
        )
        return response


class MeasuredAgent(agent_module.CMTAgent):
    async def setup(self, environment):
        agent_module.make_client = MeasuredClient
        await super().setup(environment)


async def native():
    sem = asyncio.Semaphore(16)

    async def one(i):
        async with sem, MeasuredClient(PARITY_PROFILE, "native") as client:
            await client.create(**REQUESTS[i], **completion_options(PARITY_PROFILE))

    errors = await asyncio.gather(*(one(i) for i in INDICES), return_exceptions=True)
    for error in errors:
        if error:
            raise error


if __name__ == "__main__":
    asyncio.run(native())
