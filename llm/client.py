"""Client of the agent models (Claude Opus or a Codex GPT model) used by every planning, authoring and review stage."""
import hsi_paths

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

try:
    import claude_agent_sdk as _claude_sdk
except ImportError:
    _claude_sdk = None


def _as_text(payload) -> str:
    """``subprocess.TimeoutExpired`` carries bytes or str; normalise to str."""
    if payload is None:
        return ""
    if isinstance(payload, bytes):
        return payload.decode("utf-8", errors="replace")
    return str(payload)


class ServerConnectionError(RuntimeError):
    """Raised when a server cannot be reached."""


class ServerRequestError(RuntimeError):
    """Raised when a server returns a non-200 response."""


class ServerOutputLimitError(ServerRequestError):
    """The requested output budget was exhausted; transport retry cannot fix it."""

# Transport retry with backoff, ONE place for planner / surfaces / author / verify / repair / review: transient errors (CLI could not start,
# timeout, 5xx, is_error results) wait OPUS_RETRY_WAITS (default 60,300,900 s); a usage / rate limit message waits OPUS_LIMIT_WAITS (default
# 600,1200,1800,1800,1800 s: a 5-hour window reset is survived). Our own validation of the answer (bad JSON etc.) happens in the callers and
# is not retried here. OPUS_RETRY_WAITS= (empty) disables.
_LIMIT_WORDS = ('usage limit', 'rate limit', 'rate_limit', 'limit reached', '429', '529', 'overloaded', '5-hour', '5 hour', 'quota', 'too many requests')


from llm import opus_limit as _opus_limit


class OpusLimitFallback(RuntimeError):
    """Opus hit its usage limit; the caller answers this request with Astra instead (llm/opus_limit.py)."""


def _waits(env, default):
    raw = os.environ.get(env)
    if raw is None: return list(default)
    return [float(x) for x in raw.split(',') if x.strip()]


def opus_retry(call, what='Opus call'):
    """call -> result; retried on any exception with backoff; the last error is raised."""
    waits = None; n = 0
    while True:
        try:
            return call()
        except Exception as exc:   # noqa: BLE001 - transport / SDK / CLI failures of every kind
            if isinstance(exc, ServerOutputLimitError):
                raise
            msg = f'{type(exc).__name__}: {exc}'
            # no waiting when the fallback is on
            if _opus_limit.enabled() and _opus_limit.is_limit(msg):
                _opus_limit.mark(msg, what)
                raise OpusLimitFallback(msg) from exc
            if waits is None:
                waits = _waits('OPUS_LIMIT_WAITS', (600, 1200, 1800, 1800, 1800)) if any(w in msg.lower() for w in _LIMIT_WORDS) \
                    else _waits('OPUS_RETRY_WAITS', (60, 300, 900))
            if n >= len(waits): raise
            wait = waits[n]; n += 1
            print(f'[opus] {what} failed ({msg[:300]}); retry {n}/{len(waits)} in {wait:.0f}s', flush=True)
            time.sleep(wait)
            if os.path.exists(os.environ.get('OPUS_STOP_FILE', f'{hsi_paths.RUN_DIR}/.opus_stop')):   # kill switch
                raise RuntimeError('Opus calls paused (stop file); no retry') from exc



class LLMClient:
    """One text + image call to the selected agent model.

    backend "opus":  Claude Opus through claude_agent_sdk, with the login of the `claude` CLI (or CLAUDE_CODE_OAUTH_TOKEN).
    backend "codex": a GPT model through `codex exec`, with the login of the `codex` CLI.
    No API key is read. Env: OPUS_MODEL / OPUS_EFFORT / OPUS_TIMEOUT / CLAUDE_CLI_PATH, CODEX_MODEL / CODEX_REASONING_EFFORT / CODEX_TIMEOUT / CODEX_BIN.
    """

    def __init__(self, backend: str = "opus") -> None:
        if backend not in ("opus", "codex"):
            raise ValueError(f"unknown backend {backend!r}")
        self.planner_backend = backend
        self.codex_model = os.environ.get("CODEX_MODEL") or None
        self.codex_reasoning_effort = os.environ.get("CODEX_REASONING_EFFORT", "high") or None
        self.codex_bin = os.environ.get("CODEX_BIN", "codex")
        self.codex_timeout = int(os.environ.get("CODEX_TIMEOUT", "900"))
        self.opus_model = os.environ.get("OPUS_MODEL", "claude-opus-5-5")
        effort = self.codex_reasoning_effort
        self.opus_effort = os.environ.get("OPUS_EFFORT", effort if effort in ("low", "medium", "high", "xhigh", "max") else "high")
        self.opus_timeout = int(os.environ.get("OPUS_TIMEOUT", "3600"))
        # The CLI bundled with the SDK can be too old for the model; prefer the installed one.
        nvm_clis = sorted(Path.home().glob(".nvm/versions/node/*/bin/claude"))
        self.claude_cli_path = (os.environ.get("CLAUDE_CLI_PATH") or shutil.which("claude")
                                or (str(nvm_clis[-1]) if nvm_clis else None))
        # Optional directory for per-call logs (full prompt + stdout + stderr).
        self.codex_log_dir = os.environ.get("CODEX_VLM_LOG_DIR") or None

    def planner_generate(self, prompt: str, system: Optional[str] = None, images_b64: Optional[list[str]] = None,
                         max_new_tokens: int = 512) -> str:
        """The answer of the configured backend. images_b64: base64 PNG data without a data: prefix."""
        call = self.opus_generate if self.planner_backend == "opus" else self.codex_generate
        return call(prompt, system, images_b64, max_new_tokens)


    # Sampling presets straight from the Qwen3.5/3.6 model cards.
    # Keyed by whether thinking mode is on.
    _QWEN_SAMPLING_PRESETS = {
        True:  {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
        False: {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5},
    }

    # ── Codex (ChatGPT subscription via the `codex` CLI, used as a VLM) ──────

    def codex_generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        images_b64: Optional[list[str]] = None,
        max_new_tokens: int = 512,
    ) -> str:
        """Send a generation request to OpenAI Codex, used as a plain VLM.

        Drives the ``codex`` CLI non-interactively (``codex exec``), the same
        way ``utils/codex_image.py`` does for image generation, but with a
        read-only sandbox and a wrapper prompt (``prompts/codex_vlm_wrapper.md``)
        that tells the agent to answer directly from the attached image(s)
        instead of running tools. Authenticates through the CLI's own ChatGPT
        login (``codex login``); no API key env var is read.

        Images arrive as base64 PNG (the agents' shared format), are written to
        PNG files in a temporary directory and attached with ``-i`` so the model
        gets them as native vision input on the same turn as the prompt. The
        system prompt is prepended to the user prompt because ``codex exec``
        has no system-prompt flag. The prompt itself goes in on stdin (``-``),
        so there is no argv length limit. The final assistant message is read
        back from the file written by ``-o`` (falling back to stdout).

        Env knobs: CODEX_BIN (binary name/path), CODEX_MODEL (``-m``),
        CODEX_REASONING_EFFORT (``-c model_reasoning_effort=...``),
        CODEX_TIMEOUT (seconds, default 900), CODEX_VLM_LOG_DIR (write a
        per-call log with the full prompt, stdout and stderr).

        Args:
            prompt: User-facing text prompt.
            system: Optional system prompt (prepended to the user prompt).
            images_b64: Optional list of base64-encoded PNG images (data only,
                no data: URI prefix). Image 1 is presented as "the scene".
            max_new_tokens: Advisory only — the CLI exposes no output cap.

        Returns:
            The agent's final message text.
        """
        codex_bin = shutil.which(self.codex_bin)
        if codex_bin is None:
            raise RuntimeError(
                f"codex CLI not found (looked for {self.codex_bin!r}). Install it "
                "and run `codex login`, or point CODEX_BIN at the binary."
            )

        tmpdir = Path(tempfile.mkdtemp(prefix="codex_vlm_"))
        try:
            image_paths: list[Path] = []
            for i, b64 in enumerate(images_b64 or [], start=1):
                path = tmpdir / f"image_{i}.png"
                path.write_bytes(base64.b64decode(b64))
                image_paths.append(path)

            full_prompt = self._codex_wrap_prompt(prompt, system, image_paths)
            last_msg = tmpdir / "last_message.md"

            cmd = [
                codex_bin, "exec",
                "--ephemeral",
                "--sandbox", "read-only",
                "--skip-git-repo-check",
                "-C", str(tmpdir),
                "-o", str(last_msg),
            ]
            usage_json = os.environ.get('CODEX_USAGE_JSON', '0') == '1'
            if usage_json: cmd.append('--json')
            if self.codex_model:
                cmd += ["-m", self.codex_model]
            if self.codex_reasoning_effort:
                cmd += ["-c", f'model_reasoning_effort="{self.codex_reasoning_effort}"']
            for path in image_paths:
                cmd += ["-i", str(path)]
            cmd.append("-")   # read the prompt from stdin

            t0 = time.time()
            try:
                result = subprocess.run(
                    cmd, input=full_prompt, text=True, capture_output=True,
                    timeout=self.codex_timeout,
                )
            except subprocess.TimeoutExpired as exc:
                self._codex_log(cmd, full_prompt, _as_text(exc.stdout),
                                _as_text(exc.stderr), None, time.time() - t0)
                raise ServerConnectionError(
                    f"codex exec timed out after {self.codex_timeout}s "
                    "(raise CODEX_TIMEOUT or lower CODEX_REASONING_EFFORT)."
                ) from exc

            elapsed = time.time() - t0
            log_path = self._codex_log(cmd, full_prompt, result.stdout,
                                       result.stderr, result.returncode, elapsed)
            parsed = None
            if usage_json:
                from llm.codex_usage import parse_events
                parsed = parse_events(result.stdout)
                if log_path:
                    log_path.with_suffix('.usage.json').write_text(json.dumps(dict(
                        source='codex turn.completed usage', model=self.codex_model,
                        started_at=t0, elapsed_seconds=elapsed, returncode=result.returncode,
                        usage=parsed['usage'], reported_turns=parsed['reported_turns']), indent=2)+'\n')
            m = re.search(r"tokens used\s*\n\s*([\d,]+)", result.stderr)
            tokens = parsed['usage']['total_tokens'] if parsed else m.group(1) if m else "?"
            print(f"[codex] exit={result.returncode} in {elapsed:.0f}s, "
                  f"tokens used {tokens}"
                  + (f", log -> {log_path}" if log_path else ""))

            if result.returncode != 0:
                raise ServerRequestError(
                    f"codex exec failed (exit {result.returncode}):\n"
                    f"{result.stderr[-2000:]}"
                )

            answer = last_msg.read_text(encoding="utf-8").strip() if last_msg.exists() else ""
            if not answer:
                # -o was not written (older CLI / no final message): stdout
                # carries only the agent's messages in `exec` mode.
                answer = parsed['answer'].strip() if parsed else result.stdout.strip()
            return answer
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    @staticmethod
    def _codex_wrap_prompt(prompt: str, system: Optional[str],
                           image_paths: list[Path]) -> str:
        """Fill ``prompts/codex_vlm_wrapper.md`` with the images, system and task.

        Uses ``str.replace`` on ``{{KEY}}`` markers instead of ``str.format``
        because the system prompts are full of JSON braces.
        """
        from llm.prompt_loader import load_prompt

        if len(image_paths) == 1:
            image_list = (f"1. Image 1: {image_paths[0].name}  <- the only image; "
                          'this is what the instructions below call "the image" / "the scene"')
        elif image_paths:
            lines = [f"{i}. Image {i}: {p.name}" for i, p in enumerate(image_paths, 1)]
            lines.append("(numbered in the order the instructions use: Image 1, Image 2, ...)")
            image_list = "\n".join(lines)
        else:
            image_list = "(no images attached - this is a text-only task)"

        text = load_prompt("codex_vlm_wrapper")
        text = text.replace("{{IMAGE_LIST}}", image_list)
        system = (system or "").strip()
        if system:
            text = text.replace("{{SYSTEM}}", system)
        else:
            # No system prompt: drop the whole SYSTEM INSTRUCTIONS block.
            text = re.sub(r"={8,}\nSYSTEM INSTRUCTIONS\n={8,}\n+\{\{SYSTEM\}\}\n+", "", text)
        text = text.replace("{{PROMPT}}", prompt.strip())
        return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"

    def _codex_log(self, cmd, prompt, stdout, stderr, rc, elapsed,
                   prefix: str = "codex_vlm") -> Optional[Path]:
        """Write one per-call log under CODEX_VLM_LOG_DIR; None when disabled."""
        if not self.codex_log_dir:
            return None
        log_dir = Path(self.codex_log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / time.strftime(f"{prefix}_%Y%m%d_%H%M%S.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("# cmd\n" + " ".join(cmd) + "\n\n")
            f.write("# prompt\n" + prompt + "\n\n")
            f.write(f"# exit {rc}  elapsed {elapsed:.1f}s\n\n")
            f.write(f"# stdout\n{stdout}\n\n# stderr\n{stderr}\n")
        return log_path

    # ── Opus (Claude subscription, drop-in replacement for the codex VLM) ─────

    def opus_generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        images_b64: Optional[list[str]] = None,
        max_new_tokens: int = 512,
    ) -> str:
        """Same contract as ``codex_generate``, answered by Claude Opus.

        The prompt is wrapped with the identical ``prompts/codex_vlm_wrapper.md``
        text (answer-only, no tools, normalized image coordinates) so the two
        backends receive the same instructions and are directly comparable.
        Images go in as native image blocks in the same order as ``-i`` files.
        Built-in tools are disabled and no CLAUDE.md/settings are loaded.
        Per-call logs land in ``codex_log_dir`` as ``opus_vlm_*.log``.

        Env knobs: OPUS_MODEL (default claude-opus-5-5), OPUS_EFFORT
        (low | medium | high | xhigh | max), OPUS_TIMEOUT (seconds, default 3600;
        procedural authoring at high effort can exceed 900 s).
        """
        # kill switch for NEW Opus calls; in-flight calls are unaffected
        if os.path.exists(os.environ.get('OPUS_STOP_FILE', f'{hsi_paths.RUN_DIR}/.opus_stop')):
            raise RuntimeError('Opus calls paused by '+os.environ.get('OPUS_STOP_FILE', f'{hsi_paths.RUN_DIR}/.opus_stop')+' (delete it to resume)')
        # while Opus is over its usage limit (llm/opus_limit.py) answer with Astra; Opus is tried again after the reset
        left = _opus_limit.limited()
        if left > 0:
            return self._astra_fallback(prompt, system, images_b64, max_new_tokens, f'Opus limited for {left/60:.0f} more min')
        import asyncio

        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        if os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY is set in the environment; it would override "
                "the subscription OAuth token and silently bill the paid API. "
                "Unset it before using the Opus backend."
            )
        if _claude_sdk is None:
            return self._opus_via_sdk_env(prompt, system, images_b64, max_new_tokens)
        if not os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") and not os.path.isfile(
            os.path.expanduser("~/.claude/.credentials.json")
        ):
            raise RuntimeError(
                "No subscription auth found — export CLAUDE_CODE_OAUTH_TOKEN "
                "or run `claude login` before using the Opus backend."
            )

        names = [Path(f"image_{i}.png") for i in range(1, len(images_b64 or []) + 1)]
        full_prompt = self._codex_wrap_prompt(prompt, system, names)
        content_blocks: list[dict] = [
            {"type": "image",
             "source": {"type": "base64", "media_type": "image/png", "data": b64}}
            for b64 in images_b64 or []
        ]
        content_blocks.append({"type": "text", "text": full_prompt})

        async def _stream_input():
            yield {"type": "user", "message": {"role": "user", "content": content_blocks}}

        tmpdir = Path(tempfile.mkdtemp(prefix="opus_vlm_"))
        options = _claude_sdk.ClaudeAgentOptions(
            model=self.opus_model,
            effort=self.opus_effort or None,
            tools=[],
            allowed_tools=[],
            setting_sources=[],
            max_turns=1,
            cwd=str(tmpdir),
            cli_path=self.claude_cli_path,
            # no output cap for Opus; max_new_tokens is ignored here. The cap cut author calls (~90-150k output incl. thinking) and wasted
            # them.
        )
        cmd = ["claude_agent_sdk.query", f"model={self.opus_model}",
               f"effort={self.opus_effort}", f"images={len(names)}",
               "max_output_tokens=uncapped"]

        async def _run() -> tuple[str, str]:
            chunks: list[str] = []
            usage = ""
            async for msg in _claude_sdk.query(prompt=_stream_input(), options=options):
                if isinstance(msg, _claude_sdk.AssistantMessage):
                    if getattr(msg, "error", None) == "max_output_tokens":
                        raise ServerOutputLimitError(f"Opus exhausted max_new_tokens={max_new_tokens}")
                    for block in msg.content:
                        if isinstance(block, _claude_sdk.TextBlock):
                            chunks.append(block.text)
                elif isinstance(msg, _claude_sdk.ResultMessage):
                    usage = repr(getattr(msg, "usage", ""))
                    if getattr(msg, "is_error", False):
                        if any(s in str(msg.result).lower() for s in ("max_output_tokens", "output token maximum")):
                            raise ServerOutputLimitError(f"Opus exhausted max_new_tokens={max_new_tokens}: {msg.result!r}")
                        raise ServerRequestError(f"Opus call failed: {msg.result!r}")
            # One reply can arrive as several text blocks; they are pieces of the SAME text, so concatenate them. Joining with "\n" split
            # tokens inside long JSON/code.
            return "".join(chunks).strip(), usage

        t0 = time.time()

        def attempt():
            t1 = time.time()
            try:
                with _opus_limit.slot('opus'):   # global cap on concurrent Opus calls (llm/opus_limit.py)
                    t1 = time.time()
                    return asyncio.run(asyncio.wait_for(_run(), self.opus_timeout))
            except asyncio.TimeoutError as exc:
                self._codex_log(cmd, full_prompt, "", "timeout", None, time.time() - t1,
                                prefix="opus_vlm")
                raise ServerConnectionError(
                    f"Opus call timed out after {self.opus_timeout}s "
                    "(raise OPUS_TIMEOUT or lower OPUS_EFFORT)."
                ) from exc
            except Exception as exc:
                self._codex_log(cmd, full_prompt, "", repr(exc), 1, time.time() - t1,
                                prefix="opus_vlm")
                raise
        try:
            answer, usage = opus_retry(attempt, 'Opus SDK call')   # transport retry with backoff
        except OpusLimitFallback as exc:
            return self._astra_fallback(prompt, system, images_b64, max_new_tokens, f'Opus usage limit: {str(exc)[:200]}')
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        if _opus_limit.read(): _opus_limit.clear('opus_generate')
        elapsed = time.time() - t0
        log_path = self._codex_log(cmd, full_prompt, answer, usage, 0, elapsed,
                                   prefix="opus_vlm")
        print(f"[opus] {self.opus_model} effort={self.opus_effort} in {elapsed:.0f}s"
              + (f", log -> {log_path}" if log_path else ""))
        return answer

    def _astra_fallback(self, prompt, system, images_b64, max_new_tokens, why) -> str:
        """one Opus request answered by Astra (gpt-6-astra via codex exec, same wrapper / images); logged as opus_to_astra."""
        saved = (self.codex_model, self.codex_timeout, self.codex_reasoning_effort)
        self.codex_model = self.codex_model or os.environ.get('CODEX_MODEL', 'gpt-6-astra')
        self.codex_timeout = max(self.codex_timeout, self.opus_timeout)
        self.codex_reasoning_effort = self.codex_reasoning_effort or 'high'
        print(f'[opus->astra] {why}; this request goes to Astra ({self.codex_model})', flush=True)
        try:
            with _opus_limit.slot('astra'):
                answer = self.codex_generate(prompt, system, images_b64, max_new_tokens)
        finally:
            self.codex_model, self.codex_timeout, self.codex_reasoning_effort = saved
        if self.codex_log_dir:
            try:
                with open(Path(self.codex_log_dir) / 'opus_to_astra.jsonl', 'a') as f:
                    f.write(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), why=why, model=os.environ.get('CODEX_MODEL', 'gpt-6-astra'))) + '\n')
            except OSError:
                pass
        return answer

    def _opus_via_sdk_env(self, prompt, system, images_b64, max_new_tokens) -> str:
        """Run opus_generate in the env that has claude_agent_sdk (OPUS_PYTHON,
        default the agent env) when the current env lacks it."""
        python = os.environ.get("OPUS_PYTHON", hsi_paths.python('agent'))
        if not os.path.isfile(python):
            raise RuntimeError(
                f"claude_agent_sdk is not installed here and OPUS_PYTHON={python!r} "
                "does not exist; point OPUS_PYTHON at a python that has it."
            )
        request = dict(prompt=prompt, system=system, images_b64=images_b64 or [],
                       max_new_tokens=max_new_tokens, opus_model=self.opus_model,
                       opus_effort=self.opus_effort, opus_timeout=self.opus_timeout,
                       claude_cli_path=self.claude_cli_path, log_dir=self.codex_log_dir)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        # the retry lives inside the child (opus_generate -> opus_retry); only a child that could not start at all is retried here
        result = subprocess.run(
            [python, "-u", str(Path(__file__).resolve().parent / "opus_call.py")],
            input=json.dumps(request), text=True, capture_output=True, env=env,
            timeout=self.opus_timeout + 120,
        )
        sys.stderr.write(result.stderr)
        if result.returncode != 0:
            raise ServerRequestError(
                f"Opus call via {python} failed (exit {result.returncode}):\n"
                f"{result.stderr[-2000:]}"
            )
        *progress, last = result.stdout.splitlines()
        if progress:
            print("\n".join(progress))
        return json.loads(last)["answer"]

    # ── Health checks ─────────────────────────────────────────────────────────

