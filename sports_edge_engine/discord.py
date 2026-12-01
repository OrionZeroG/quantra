from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


DISCORD_CONTENT_LIMIT = 2000
DEFAULT_DISCORD_WEBHOOK_ENV = "DISCORD_WEBHOOK_URL"

SECTION_LABELS = {
    "Official picks": "🏆 Official picks",
    "Model-backed +EV picks": "📈 Model-backed +EV",
    "Paper picks": "📝 Paper picks",
    "Market leans": "👀 Market leans",
    "PASS": "⛔ PASS",
}
SECTION_ORDER = tuple(SECTION_LABELS)

_DISCORD_WEBHOOK_RE = re.compile(
    r"https://(?:canary\.|ptb\.)?discord(?:app)?\.com/api/webhooks/[^\s)>\"]+",
    re.IGNORECASE,
)
_SENSITIVE_TOKEN_RE = re.compile(r"\b(webhook_url|discord_webhook_url|token|api_key|secret)=([^\s]+)", re.IGNORECASE)
_MENTION_RE = re.compile(r"@(everyone|here)\b|<@&?\d+>|<#\d+>")


@dataclass(frozen=True)
class DiscordPostResult:
    sent: bool
    dry_run: bool
    status_code: int | None = None
    message: str = ""


def _clean_line(line: str) -> str:
    return " ".join(line.strip().split())


def _sanitize_discord_content(content: str) -> str:
    """Remove webhook-like secrets and neutralize Discord mentions."""
    content = _DISCORD_WEBHOOK_RE.sub("[redacted Discord webhook]", content)
    content = _SENSITIVE_TOKEN_RE.sub(lambda match: f"{match.group(1)}=[redacted]", content)

    def _neutralize(match: re.Match[str]) -> str:
        text = match.group(0)
        if text.startswith("@"):
            return "@\u200b" + text[1:]
        return text[:2] + "\u200b" + text[2:]

    return _MENTION_RE.sub(_neutralize, content)


def _format_pick_bullet(line: str) -> str:
    """Make report bullets shorter and easier to scan in Discord."""
    body = line[2:] if line.startswith("- ") else line
    label, sep, rest = body.partition(": ")
    if not sep:
        return f"• {body}"

    chunks = [chunk.strip() for chunk in rest.split(" | ") if chunk.strip()]
    selection = chunks[0] if chunks else rest
    details = chunks[1:]
    tag = {
        "official pick": "OFFICIAL",
        "model-backed +EV pick": "+EV",
        "paper pick": "PAPER",
        "market lean": "LEAN",
        "PASS": "PASS",
    }.get(label, label.upper())
    detail_text = " | ".join(details[:4])
    return f"• `{tag}` **{selection}**" + (f" — {detail_text}" if detail_text else "")


def render_discord_summary(markdown: str, *, max_chars: int = DISCORD_CONTENT_LIMIT) -> str:
    """Render a Discord-ready summary from a daily Markdown sports edge report.

    The summary uses Discord-compatible Markdown with short, predictable sections
    for official/model-backed/paper/market-lean/PASS rows. It redacts webhook-like
    secrets, neutralizes Discord mentions, includes an analysis-only bankroll
    disclaimer, and caps output for Discord webhook content limits.
    """
    if max_chars < 200:
        raise ValueError("max_chars must be at least 200")

    title = "Sports Edge Daily Slate"
    meta_lines: list[str] = []
    note_lines: list[str] = []
    sections: dict[str, list[str]] = {section: [] for section in SECTION_ORDER}
    current_section = ""

    for raw in markdown.splitlines():
        line = _clean_line(raw)
        if not line:
            continue
        if line.startswith("# "):
            title = line[2:]
            continue
        if line.startswith("## "):
            current_section = line[3:]
            continue
        if line.startswith("Rows:") or line.startswith("Official picks:"):
            meta_lines.append(line)
            continue
        if "Analysis only" in line:
            note_lines.append("Analysis only — no bets placed and not financial advice.")
            continue
        if line.startswith("No model probabilities loaded"):
            note_lines.append("No model probabilities loaded; no model-backed/paper picks were created from baselines.")
            continue
        if line.startswith("- ") and current_section in sections:
            sections[current_section].append(_format_pick_bullet(line))
            continue
        if line == "None" and current_section in sections:
            sections[current_section].append("• None")

    lines: list[str] = [f"**🏟️ {title}**"]
    if meta_lines:
        lines.append("_" + " • ".join(meta_lines) + "_")
    lines.extend(
        [
            "",
            "💰 **Bankroll note:** paper/model units only; size conservatively and follow your own limits.",
            "⚠️ **Analysis only:** no bets placed, no guarantees, not financial advice.",
        ]
    )
    for section in SECTION_ORDER:
        rendered_rows = sections.get(section) or ["• None"]
        rendered_rows = list(dict.fromkeys(rendered_rows))
        lines.extend(["", f"**{SECTION_LABELS[section]}**", *rendered_rows])
    if note_lines:
        deduped = list(dict.fromkeys(note_lines))
        lines.extend(["", "_" + " ".join(deduped) + "_"])

    content = _sanitize_discord_content("\n".join(lines))
    if len(content) <= max_chars:
        return content

    suffix = "\n… truncated for Discord. See full report file."
    return content[: max_chars - len(suffix)].rstrip() + suffix


def render_discord_summary_from_file(path: str | Path, *, max_chars: int = DISCORD_CONTENT_LIMIT) -> str:
    return render_discord_summary(Path(path).read_text(encoding="utf-8"), max_chars=max_chars)


def post_discord_webhook(webhook_url: str, content: str, *, dry_run: bool = True, timeout: float = 10.0) -> DiscordPostResult:
    """Post content to a Discord webhook using stdlib urllib.

    The caller must provide the webhook URL from an environment variable. This
    function never logs or returns the URL. Dry-run mode performs no network IO.
    """
    if not webhook_url or not webhook_url.strip():
        raise ValueError("Discord webhook URL is not configured")
    content = _sanitize_discord_content(content)
    if len(content) > DISCORD_CONTENT_LIMIT:
        raise ValueError(f"Discord content exceeds {DISCORD_CONTENT_LIMIT} characters")
    if dry_run:
        return DiscordPostResult(sent=False, dry_run=True, message="dry run; not sent")

    payload = json.dumps({"content": content}).encode("utf-8")
    request = urllib.request.Request(
        webhook_url,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "sports-edge-engine/discord"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = int(getattr(response, "status", response.getcode()))
    except urllib.error.HTTPError as exc:
        return DiscordPostResult(sent=False, dry_run=False, status_code=exc.code, message=f"Discord webhook HTTP error {exc.code}")
    except urllib.error.URLError as exc:
        return DiscordPostResult(sent=False, dry_run=False, message=f"Discord webhook network error: {exc.reason}")

    return DiscordPostResult(sent=200 <= status < 300, dry_run=False, status_code=status, message="sent" if 200 <= status < 300 else f"unexpected status {status}")
