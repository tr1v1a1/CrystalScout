"""Conservative, idempotent request accounting and bounded tool conversations."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import fcntl
import json
import os
import re
import time
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlsplit

from llm.ballots import (
    api_session,
    cache_key_rejected,
    normalized_usage,
    request_metrics,
)
from physics.assets import read, save
from tools.compiler.protocol import RESERVE, body_size, compact


# ===========================================================
#                     Request Persistence
# ===========================================================
def durable(path, value):
    """将请求事件持久化，供预算核对和失败恢复。"""
    save(path, value)
    for p in (path, path.parent):
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


# ===========================================================
#                       Compiler Budget
# ===========================================================
class CompilerBudget:
    """The file lock covers reservation through receipt. A lone reservation is never sent again."""

    def __init__(self, run, call_limit, *, private_model):
        """Initialize CompilerBudget state and dependencies."""
        self.root = Path(run) / "compiler_posts"
        self.root.mkdir(exist_ok=True)
        self.call_limit = call_limit
        self.private_model = private_model
        self.measured = None

    def records(self):
        """逐项读取已经落盘的请求记录。"""
        for path in sorted(self.root.glob("*/post_reserved.json")):
            record = read(path)
            done = path.with_name("post_finished.json")
            if done.exists():
                final = read(done)
                if final["id"] != record["id"]:
                    raise ValueError("Mismatched completion")
                yield final
            else:
                yield dict(
                    id=record["id"],
                    status="orphan",
                    tokens=0,
                    token_upper=RESERVE,
                    unknown_usage=1,
                    usage=None,
                )

    def usage(self, valid_decisions=None):
        """汇总请求次数、令牌及未能确认的用量。"""
        records = list(self.records())
        return dict(
            calls=len(records),
            tokens=sum(r["tokens"] for r in records),
            token_upper=sum(r["token_upper"] for r in records),
            unknown_usage=sum(r["unknown_usage"] for r in records),
            **request_metrics(records, valid_decisions),
        )

    def post(self, version, wave, turn, attempt, body, transport_fn):
        """记录请求尝试并在预算允许时调用传输层。"""
        if any(type(i) is not int or i < 0 for i in (version, wave, turn, attempt)):
            raise ValueError("Invalid post identity")
        if body_size(body, self.measured) > RESERVE:
            raise ValueError("Oversize post")
        identity = [self.root.parent.name, version, wave, turn, attempt]
        folder = self.root / f"v{version:04d}_w{wave:04d}_t{turn:02d}_a{attempt:02d}"
        with (self.root / "budget.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            folder.mkdir(exist_ok=True)
            reserved, done = (
                folder / "post_reserved.json",
                folder / "post_finished.json",
            )
            if body["model"] != self.private_model:
                raise ValueError("Changed live model")
            record_body = dict(body, model="configured")
            intent = dict(id=identity, body=record_body, token_upper=RESERVE)
            if reserved.exists():
                if read(reserved) != intent:
                    raise ValueError("Changed post identity")
                return next(r for r in self.records() if r["id"] == identity)
            prior = list(self.records())
            if done.exists() or any(r["status"] == "orphan" for r in prior):
                return dict(status="unresolved_reservation")
            if (
                len(prior) >= self.call_limit
                or sum(r["token_upper"] for r in prior) + RESERVE
                > self.call_limit * RESERVE
            ):
                return dict(status="budget_unavailable")
            durable(reserved, intent)
            row = dict(
                id=identity,
                tokens=0,
                usage=None,
                token_upper=RESERVE,
                unknown_usage=1,
                status="transport_error",
            )
            try:
                wire = deepcopy(body)
                row["started"] = time.time()
                try:
                    result = transport_fn(wire)
                finally:
                    row["finished"] = time.time()
                if "http_status" in result:
                    row["http_status"] = result["http_status"]
                    if row["http_status"] != 200:
                        row.update(
                            status="http_error",
                            **{
                                k: result[k]
                                for k in ("error_field", "error_code")
                                if k in result
                            },
                        )
                        raise ValueError("Request failed")
                usage = normalized_usage(result.get("usage"))
                # 以服务端返回的用量结算。没有有效回执时仍占用请求预留，避免重试突破上限。
                if usage["total_tokens"] > RESERVE:
                    raise ValueError("Reported usage exceeds bound")
                row.update(
                    usage=usage,
                    tokens=usage["total_tokens"],
                    token_upper=usage["total_tokens"],
                    unknown_usage=0,
                )
                if not re.fullmatch(
                    re.escape(body["model"]) + r"(?:-\d{4}-\d{2}-\d{2})?",
                    result.get("model", ""),
                ):
                    raise ValueError("Response model mismatch")
                if result.get("status") != "completed":
                    reason = (result.get("incomplete_details") or {}).get("reason")
                    row.update(
                        status="incomplete", truncated=reason == "max_output_tokens"
                    )
                else:
                    row.update(status="completed", output=result["output"])
                    if isinstance(body.get("input"), list) and usage["input_tokens"]:
                        self.measured = (
                            compact(body),
                            len(body["input"]),
                            usage["input_tokens"],
                        )
            except Exception as exc:
                # Do not retain response bodies from transport errors or credentials.
                row["error_type"] = type(exc).__name__
                match = re.search(r"\[Errno (-?\d+)\]", str(exc))
                if match:
                    row["errno"] = int(match.group(1))
            durable(done, row)
            return row


# ===========================================================
#             HTTPS Requests and Response Parsing
# ===========================================================
def https_transport(*, live, timeout=180):
    """为显式启用的在线任务建立传输函数。"""
    if live is not True:
        raise ValueError("Transport requires explicit --live")
    base = os.environ.get("API_BASE_URL", "").strip().rstrip("/")
    endpoint = base.removesuffix("/responses").rstrip("/") + "/responses"
    key = os.environ.get("API_KEY", "").strip()
    url = urlsplit(endpoint)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
        or not key
        or any(c in base + key for c in "\r\n")
    ):
        raise ValueError("A secure endpoint and credential are required")

    def send(body):
        """将请求交给配置的服务并返回响应。"""
        with api_session(endpoint) as session:
            response = session.post(
                endpoint,
                headers={
                    "Authorization": "Bearer " + key,
                    "Content-Type": "application/json",
                },
                data=compact(body).encode(),
                timeout=timeout,
                allow_redirects=False,
            )
            status = response.status_code
            if status != 200:
                # Retain only known protocol field names, never server text.
                failure = dict(http_status=status)
                try:
                    error = response.json().get("error", {})
                    param = error.get("param")
                    if cache_key_rejected(status, error) and "prompt_cache_key" in body:
                        param = "prompt_cache_key"
                    if param in body or param in (
                        "input",
                        "tools",
                        "text.format.schema",
                    ):
                        failure["error_field"] = param
                    if error.get("code") in (
                        "invalid_json_schema",
                        "invalid_function_parameters",
                        "unsupported_parameter",
                        "unsupported_value",
                        "rate_limit_exceeded",
                        "insufficient_quota",
                    ):
                        failure["error_code"] = error["code"]
                except (ValueError, AttributeError, TypeError):
                    pass
                return failure
            result = response.json()
            # Only the public tool exchange and normalized usage belong in receipts.
            output = []
            for item in result.get("output", []):
                if item.get("type") == "function_call":
                    output.append(
                        {
                            k: item.get(k)
                            for k in ("type", "name", "call_id", "arguments")
                        }
                    )
                elif item.get("type") == "message":
                    parts = [
                        dict(type="output_text", text=p.get("text"))
                        for p in item.get("content", [])
                        if p.get("type") == "output_text"
                    ]
                    output.append(dict(type="message", content=parts))
            if any(v in compact(output) for v in (key, url.hostname)):
                raise ValueError("Unsafe service echo")
            return dict(result, output=output, http_status=status)

    return send


def decode(output):
    """解析响应并检查工具调用和计量字段。"""
    calls = [x for x in output if x["type"] == "function_call"]
    if len(calls) != 1 or len(output) != 1:
        raise ValueError("Expected one function call")
    call = {k: calls[0][k] for k in ("type", "name", "call_id", "arguments")}
    if not all(type(v) is str and v for v in call.values()):
        raise ValueError("Malformed tool call")
    return call, json.loads(call["arguments"])
