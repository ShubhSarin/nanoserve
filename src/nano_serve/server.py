import argparse
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .serving import Runtime


@asynccontextmanager
async def lifespan(app):
    app.state.runtime = Runtime(os.getenv("NANOSERVE_MOCK") == "1")
    yield
    del app.state.runtime


app = FastAPI(lifespan=lifespan)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class Completion(BaseModel):
    model: str = "Qwen/Qwen2.5-3B-Instruct"
    messages: list[Message] = Field(min_length=1)
    stream: Literal[True] = True
    max_tokens: int = Field(default=128, ge=1)
    temperature: float = Field(default=0, ge=0, allow_inf_nan=False)
    use_speculative: bool = True


class TokenResponse(StreamingResponse):
    def __init__(self, events, runtime, sid, tokens):
        super().__init__(events, media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        self.runtime, self.sid, self.tokens = runtime, sid, tokens

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(self.runtime.release, self.sid, self.tokens)


@app.get("/")
async def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/debug/kv_state")
def kv_state(request: Request):
    return request.app.state.runtime.snapshot()


@app.post("/v1/chat/completions")
async def completions(body: Completion, request: Request):
    runtime = request.app.state.runtime
    run = anyio.to_thread.run_sync
    prompt = await run(runtime.encode, [m.model_dump() for m in body.messages])
    sid = await run(runtime.reserve, len(prompt) + body.max_tokens)
    if sid is None:
        raise HTTPException(503, "KV pool capacity exceeded. Shorten the prompt or token budget.")

    metadata = dict(id=f"chatcmpl-{uuid.uuid4().hex}", created=int(time.time()),
                    object="chat.completion.chunk", model=body.model)

    tokens = runtime.generate(sid, prompt, body)

    async def events():
        info = {"source": "target" if body.use_speculative else "paged"}

        def chunk(content, finish=None):
            choice = dict(index=0, delta={"content": content}, finish_reason=finish)
            data = dict(**metadata, choices=[choice], nano_serve=info)
            return f"data: {json.dumps(data)}\n\n"

        count = 0
        while (item := await run(next, tokens, None)) is not None:
            content, source, acceptance = item
            info["source"] = source
            if body.use_speculative:
                info["acceptance_rate"] = acceptance
            count += 1
            yield chunk(content)
        yield chunk("", "length" if count == body.max_tokens else "stop")
        yield "data: [DONE]\n\n"

    return TokenResponse(events(), runtime, sid, tokens)


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.mock:
        os.environ["NANOSERVE_MOCK"] = "1"
    uvicorn.run(app, host="127.0.0.1", port=args.port)
