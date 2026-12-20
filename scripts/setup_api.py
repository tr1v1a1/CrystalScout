"""Configure, inspect, clear, or test local external LLM API settings (.api.env)."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import stat
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


# ===========================================================
#                 Configuration and Constants
# ===========================================================
ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".api.env"
REQUIRED_KEYS = ("API_BASE_URL", "MODEL", "API_KEY")
KEYS = (*REQUIRED_KEYS, "REASONING_EFFORT")
EFFORTS = ("default", "none", "minimal", "low", "medium", "high", "xhigh")


# ===========================================================
#                       Normalize Effort
# ===========================================================
def normalize_effort(raw: str | None) -> str:
    """Keep this setup helper usable without the scientific runtime installed."""
    value = "default" if raw is None else raw.strip().lower() or "default"
    if value not in EFFORTS:
        raise ValueError("REASONING_EFFORT must be one of " + ", ".join(EFFORTS))
    return value


def read_env_file(path: Path = ENV_FILE) -> dict[str, str]:
    """Read allowlisted KEY=VALUE entries from a local .api.env file.

    Args:
        path: Path to the local API environment file.

    Returns:
        Dictionary containing any present keys from KEYS.
    """
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key in KEYS:
            # 保留等号后的原始字符，避免对包含特殊符号的密钥做二次转义
            values[key] = val.strip()
    return values


def normalize_base_url(raw: str) -> tuple[str, bool]:
    """Validate and normalize an HTTP(S) API base URL.

    Args:
        raw: Raw URL string provided by the user.

    Returns:
        Tuple of (normalized_url, stripped_responses_suffix).

    Raises:
        ValueError: If the URL is empty, contains control characters, or lacks http(s) host.
    """
    value = raw.strip()
    if not value or "\n" in value or "\r" in value:
        raise ValueError("API_BASE_URL must be a single non-empty line.")
    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("API_BASE_URL must start with http:// or https:// and include a host.")
    cleaned = value.rstrip("/")
    stripped = False
    # 运行期 ballots.py 会自动拼接 /responses，若用户粘贴了完整端点则自动剥离尾缀
    if cleaned.endswith("/responses"):
        cleaned = cleaned[: -len("/responses")].rstrip("/")
        stripped = True
    return cleaned, stripped


def validate_single_line(name: str, raw: str) -> str:
    """Validate that a required setting is a single non-empty line.

    Args:
        name: Setting name for error reporting.
        raw: Raw string value.

    Returns:
        Stripped setting value.

    Raises:
        ValueError: If empty or multi-line.
    """
    value = raw.strip()
    if not value or "\n" in value or "\r" in value:
        raise ValueError(f"{name} must be a single non-empty line.")
    return value


def mask_secret(secret: str) -> str:
    """Mask a secret key for terminal display without revealing its prefix or body.

    Args:
        secret: Raw secret string.

    Returns:
        Masked string suitable for logs or terminal output.
    """
    if not secret:
        return "(not set)"
    if len(secret) < 8:
        return "****"
    return f"****{secret[-4:]}"


def write_env_file(values: dict[str, str], path: Path = ENV_FILE) -> None:
    """Atomically write API settings to .api.env with owner-only (0600) permissions.

    Args:
        values: Mapping containing API_BASE_URL, MODEL, and API_KEY.
        path: Target file path.
    """
    required = {name: validate_single_line(name, values[name]) for name in REQUIRED_KEYS}
    lines = [
        "# Local external LLM API configuration (gitignored, mode 0600).",
        "# Non-empty environment variables override these settings for live runs.",
        *(f"{key}={value}" for key, value in required.items()),
        f"REASONING_EFFORT={normalize_effort(values.get('REASONING_EFFORT'))}",
        "",
    ]
    payload = "\n".join(lines).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    # 原子写入临时文件并强制 0600 权限，避免密钥在落盘瞬间对其他用户可读
    fd, tmp_name = tempfile.mkstemp(prefix=".api.env.tmp.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(fd, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


# ===========================================================
#                       Effective Config
# ===========================================================
def effective_config(path: Path | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """Resolve effective API settings with environment variables taking precedence over .api.env.

    Args:
        path: Local .api.env file path.

    Returns:
        Tuple of (values, sources). Sources are env, file, default or unset.
    """
    saved = read_env_file(ENV_FILE if path is None else path)
    effective: dict[str, str] = {}
    sources: dict[str, str] = {}
    for key in KEYS:
        env_val = os.environ.get(key, "").strip()
        if env_val:
            effective[key] = env_val
            sources[key] = "env"
        elif saved.get(key):
            effective[key] = saved[key]
            sources[key] = "file"
        else:
            effective[key] = ""
            sources[key] = "unset"
    if not effective["REASONING_EFFORT"]:
        sources["REASONING_EFFORT"] = "default"
    effective["REASONING_EFFORT"] = normalize_effort(effective["REASONING_EFFORT"])
    return effective, sources


def live_config(*, require_https: bool = False) -> dict[str, str]:
    """Resolve only the settings needed by a paid API client."""
    cfg, _ = effective_config()
    values = {name: validate_single_line(name, cfg[name]) for name in REQUIRED_KEYS}
    values["API_BASE_URL"], _ = normalize_base_url(values["API_BASE_URL"])
    if require_https and not values["API_BASE_URL"].startswith("https://"):
        raise ValueError("Goal compilation requires an HTTPS endpoint")
    values["REASONING_EFFORT"] = normalize_effort(cfg.get("REASONING_EFFORT"))
    return values


def clear_api_env() -> None:
    """Remove inherited API settings before running non-model tasks."""
    for key in KEYS:
        os.environ.pop(key, None)


# ===========================================================
#                     No Redirect Handler
# ===========================================================
class _NoRedirectHandler(HTTPRedirectHandler):
    """Reject HTTP 3xx redirects to match ballots.py (allow_redirects=False)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """对重定向请求执行访问限制。"""
        raise HTTPError(req.full_url, code, f"Unexpected redirect to {newurl}", headers, fp)


def _proxy_handler() -> ProxyHandler:
    """Build ProxyHandler honoring CRYSTAL_HTTPS_PROXY like ballots.py."""
    explicit = os.environ.get("CRYSTAL_HTTPS_PROXY")
    if explicit is not None:
        proxy = explicit.strip()
        if not proxy:
            return ProxyHandler({})
        if "://" not in proxy:
            proxy = "http://" + proxy
        return ProxyHandler({"https": proxy, "http": proxy})
    return ProxyHandler()


def test_connection(
    base_url: str, model: str, api_key: str, timeout: int = 60, effort: str = "default"
) -> None:
    """Run a minimal strict json_schema /responses probe matching ballots.py.

    Args:
        base_url: Normalized API base URL.
        model: Target model identifier.
        api_key: Bearer token (never logged).
        timeout: HTTP timeout in seconds.
        effort: An explicit reasoning effort or default for the server setting.

    Raises:
        RuntimeError: If the endpoint fails authentication, protocol checks, or returns invalid output.
    """
    base_url, _ = normalize_base_url(base_url)
    endpoint = base_url + "/responses"
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["action_ids"],
        "properties": {
            "action_ids": {
                "type": "array",
                "minItems": 1,
                "maxItems": 1,
                "items": {"type": "string", "enum": ["probe"]},
            }
        },
    }
    body = {
        "model": model,
        "input": 'Return ONLY compact JSON {"action_ids":["probe"]} with no extra keys.',
        "text": {
            "format": {
                "type": "json_schema",
                "name": "crystal_edits",
                "strict": True,
                "schema": schema,
            }
        },
        "store": False,
        "max_output_tokens": 1024,
    }
    effort = normalize_effort(effort)
    if effort != "default":
        body["reasoning"] = {"effort": effort}
    req = Request(
        endpoint,
        data=json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    opener = build_opener(_proxy_handler(), _NoRedirectHandler())
    started = time.monotonic()
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = resp.status
            raw_reply = resp.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        # An upstream error page can echo request headers.
        raise RuntimeError(f"HTTP {exc.code} from {endpoint}") from exc
    except URLError as exc:
        raise RuntimeError(f"Connection failed to {endpoint}: {exc.reason}") from exc

    elapsed = time.monotonic() - started
    if status != 200:
        raise RuntimeError(f"Unexpected HTTP status {status} from {endpoint}")
    try:
        result = json.loads(raw_reply)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Non-JSON response from {endpoint}") from exc

    returned = str(result.get("model", ""))
    if returned != model and not re.fullmatch(re.escape(model) + r"-\d{4}-\d{2}-\d{2}", returned):
        raise RuntimeError(
            f"Model identity mismatch: requested={model!r}, returned={returned!r}"
        )
    if result.get("status") != "completed":
        reason = (result.get("incomplete_details") or {}).get("reason")
        raise RuntimeError(
            f"Probe response did not complete (status={result.get('status')!r}, reason={reason!r})"
        )
    message = "".join(
        part["text"]
        for item in result.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    )
    try:
        parsed = json.loads(message)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Response text was not valid JSON matching the strict schema.") from exc
    if parsed != {"action_ids": ["probe"]}:
        raise RuntimeError(f"Unexpected structured probe output: {parsed!r}")

    usage = result.get("usage") or {}
    total_tokens = usage.get("total_tokens", "unknown")
    print(
        f"API TEST OK: HTTP 200 | model={returned} | total_tokens={total_tokens} | "
        f"reasoning={effort} | elapsed={elapsed:.2f}s"
    )


# ===========================================================
#                         Show Config
# ===========================================================
def show_config(path: Path = ENV_FILE) -> None:
    """Print masked current API settings and their resolution sources."""
    effective, sources = effective_config(path)
    if path.is_file():
        mode = oct(stat.S_IMODE(path.stat().st_mode))
        print(f"Saved config file: {path} (mode {mode})")
    else:
        print(f"Saved config file: {path} (not created)")
    for name in KEYS:
        source = ".api.env" if sources[name] == "file" else sources[name]
        value = effective[name]
        if name == "API_KEY" and value:
            value = "****"
        print(f"  {name:<16} : {value or '(not set)'} [{source}]")


def prompt_setup(args: argparse.Namespace, path: Path = ENV_FILE) -> dict[str, str]:
    """Collect API settings from flags, environment (--from-env), or interactive prompts.

    Args:
        args: Parsed CLI arguments.
        path: Existing .api.env path for default reuse.

    Returns:
        Validated settings including the optional reasoning effort.
    """
    existing = read_env_file(path)

    raw_effort = getattr(args, "effort", None)
    if args.from_env:
        raw_base = os.environ.get("API_BASE_URL", "")
        raw_model = os.environ.get("MODEL", "")
        raw_key = os.environ.get("API_KEY", "")
        if raw_effort is None:
            raw_effort = os.environ.get("REASONING_EFFORT", "default")
    else:
        raw_base = args.base_url or ""
        raw_model = args.model or ""
        raw_key = args.api_key or ""

    interactive = sys.stdin.isatty() and not args.from_env
    if raw_effort is not None and all(existing.get(k) for k in REQUIRED_KEYS):
        interactive = False

    if not raw_base:
        if not interactive:
            raw_base = existing.get("API_BASE_URL", "")
        else:
            default_base = existing.get("API_BASE_URL", "")
            hint = f" [{default_base}]" if default_base else " (e.g. https://api.example.com/v1)"
            entered = input(f"API_BASE_URL{hint}: ").strip()
            raw_base = entered or default_base

    base_url, stripped = normalize_base_url(raw_base)
    if stripped:
        print(f"Note: stripped trailing /responses -> saved API_BASE_URL={base_url}")

    if not raw_model:
        if not interactive:
            raw_model = existing.get("MODEL", "")
        else:
            default_model = existing.get("MODEL", "")
            hint = f" [{default_model}]" if default_model else ""
            entered = input(f"MODEL{hint}: ").strip()
            raw_model = entered or default_model
    model = validate_single_line("MODEL", raw_model)

    if not raw_key:
        if not interactive:
            raw_key = existing.get("API_KEY", "")
        else:
            default_key = existing.get("API_KEY", "")
            hint = f" [keep {mask_secret(default_key)}]" if default_key else ""
            entered = getpass.getpass(f"API_KEY (hidden){hint}: ").strip()
            raw_key = entered or default_key
    api_key = validate_single_line("API_KEY", raw_key)

    if raw_effort is None:
        saved = existing.get("REASONING_EFFORT") or "default"
        raw_effort = saved
        if interactive:
            hint = "default / low / medium / high / xhigh / none / minimal"
            raw_effort = input(f"REASONING_EFFORT ({hint}) [{saved}]: ").strip() or saved
    return dict(API_BASE_URL=base_url, MODEL=model, API_KEY=api_key,
                REASONING_EFFORT=normalize_effort(raw_effort))


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for API setup."""
    parser = argparse.ArgumentParser(
        prog="bash generate.sh --API setup",
        description="Configure local external LLM API settings (.api.env) for live runs.",
        allow_abbrev=False,
    )
    parser.add_argument("--base-url", help="API base URL (without trailing /responses).")
    parser.add_argument("--model", help="Model identifier for live generation.")
    parser.add_argument("--api-key", "--key", dest="api_key", help="Bearer API key.")
    parser.add_argument(
        "--effort", type=normalize_effort, choices=EFFORTS,
        help="Set REASONING_EFFORT. The default omits reasoning from requests.",
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--from-env",
        action="store_true",
        help="Save API_BASE_URL, MODEL, API_KEY and optional REASONING_EFFORT from the environment.",
    )
    actions.add_argument("--show", action="store_true", help="Show masked effective values and sources.")
    actions.add_argument("--clear", action="store_true", help="Delete the saved local .api.env file.")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Send one real, potentially billable /responses request with the effective settings.",
    )
    parser.add_argument(
        "--no-test",
        action="store_true",
        help="Skip the interactive connectivity test prompt after saving.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP timeout in seconds for --test (default: 60).",
    )
    return parser


# ===========================================================
#                   Command Line Entry Point
# ===========================================================
def main(argv: list[str] | None = None) -> int:
    """Entry point for bash generate.sh --API setup / --setup-api."""
    parser = build_parser()
    args = parser.parse_args(argv)
    direct = any(x is not None for x in (args.base_url, args.model, args.api_key, args.effort))
    if (args.show or args.clear) and (direct or args.test):
        parser.error("Use --show or --clear alone")
    if args.test and args.no_test:
        parser.error("Choose --test or --no-test")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        if args.clear:
            ENV_FILE.unlink(missing_ok=True)
            print("Cleared saved API settings.")
            return 0
        if args.show:
            show_config(ENV_FILE)
            return 0

        run_test = args.test
        if direct or args.from_env or not run_test:
            values = prompt_setup(args, ENV_FILE)
            write_env_file(values, ENV_FILE)
            print(f"Saved local API configuration to {ENV_FILE} (mode 0600, gitignored).")
            show_config(ENV_FILE)
            if not (run_test or args.no_test or direct or args.from_env) and sys.stdin.isatty():
                answer = input("Send a potentially billable /responses test now? [y/N]: ")
                run_test = answer.strip().lower() in ("y", "yes")
        if not run_test:
            return 0
        values = live_config()
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as exc:
        print(f"API setup aborted: {exc}", file=sys.stderr)
        return 2

    try:
        test_connection(
            values["API_BASE_URL"], values["MODEL"], values["API_KEY"],
            timeout=args.timeout, effort=values["REASONING_EFFORT"],
        )
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"API TEST FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
