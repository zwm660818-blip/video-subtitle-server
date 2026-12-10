"""Video-to-subtitle backend.

POST /transcribe starts a background job and returns a job_id immediately
(long videos take 2-4 minutes, past the platform proxy's ~2 minute limit
for one request). Poll GET /jobs/{id} until status is done or error.

Pipeline: parse (zacao, hk0.cc fallback) -> download -> ffmpeg audio
extract -> Groq transcribe (chunked if the mp3 is over 25 MB) -> LLM
proofread of homophone errors.

The Groq API key comes ONLY from the GROQ_API_KEY environment variable.
No secret is stored in this code.
"""

import base64
import io
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

CHROME_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
# Failing to even open the connection (Errno 101 Network is unreachable,
# refused, connect timeout). Retrying the same host never helps, so the
# downloader gives up on that address at once and moves to the next one.
_CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)
ZACAO_URL = "https://video.zacao.top/api/parse/v2"
# zacao /api/detail returns a post's metadata: title, desc (正文/描述),
# type (video/image/note), author, stats. Used by POST /article to
# extract a Douyin article/note's text without downloading any media.
ZACAO_DETAIL_URL = "https://video.zacao.top/api/detail"
# digitaldialogue.com.au /api/info: free public parse API, no key, no
# login. Douyin / TikTok / X / Instagram only (Bilibili and WeChat return
# "不支持的链接"). Added 2026-11-24 after zacao started requiring an API
# key (401) -- Douyin parsing was down to hk0 alone. It calls Douyin's
# own web API through the embed-player lane (Origin open.douyin.com, no
# cookies, no signature) and returns a direct CDN URL + title.
# The direct URL is short-lived (~5 min signed), so it must be downloaded
# immediately -- which the pipeline does (parse then download right away).
# Fetch it WITHOUT Referer and WITHOUT cookies; the download step sends no
# Referer for zjcdn.com URLs, which matches.
DD_INFO_URL = "https://digitaldialogue.com.au/api/info"
DD_HOSTS = ("douyin.com", "tiktok.com", "twitter.com", "x.com", "instagram.com")
HK0_BASE = "https://api.hk0.cc/api"
# hk0.cc fallback parser (no key needed). zacao's WeChat parser broke on
# 2026-11-18 (HTTP 401 for every WeChat link; Douyin/Kuaishou still fine),
# while hk0.cc parses WeChat/Douyin/Kuaishou/Bilibili. Response shape:
# {"code":200,"msg":"解析成功","data":{"url": direct mp4, "title": ...}}.
HK0_ENDPOINTS = [
    ("weixin.qq.com", "wxsph"),
    ("channels.weixin.qq.com", "wxsph"),
    ("douyin.com", "douyin"),
    ("v.douyin.com", "douyin"),
    ("kuaishou.com", "ksjx"),
    ("v.kuaishou.com", "ksjx"),
    ("bilibili.com", "bilibili"),
    ("xiaohongshu.com", "xhs"),
    ("weibo.com", "weibo"),
]
GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
# Proofreading model: Qwen is the strongest Chinese model on Groq's free tier.
# Tested 2026-11-16 on the exact failing game-video lines: fixed 8/8 homophone
# errors (键位/趴键/右探头) with zero new errors. gpt-oss-120b was tried and
# rejected: it over-corrected and invented new errors (秒蹲->秒抢, 左探头->左键).
# llama-3.3-70b-versatile no longer exists on this account (404).
PROOFREAD_MODEL = "qwen/qwen3.8-27b"
PROOFREAD_BATCH = 100  # segments per LLM call

# Groq free tier for the chat model: 8000 tokens/min, shared across every
# chat call this key makes (proofread + annotate). With punctuation on, the
# proofreader returns nearly every line, so one 100-line batch costs ~3700
# tokens (measured 2026-11-19: 2364 prompt + 1318 completion) and the 3rd
# batch inside a minute got 429 -> a 65s retry wait. That is why the
# "整理字幕" step felt slow on long videos (user reported 2026-11-19).
# Pace calls by the tokens the key actually used in the last 60s instead
# of hammering the limit and eating 65s retries.
_CHAT_TOKEN_WINDOW = 60.0
_CHAT_TOKEN_LIMIT = 7900  # just under Groq's 8000/min
_CHAT_TOKEN_LOG: list[tuple[float, int]] = []  # (monotonic time, tokens)
_CHAT_TOKEN_LOCK = threading.Lock()


def _wait_for_chat_budget(estimate: int) -> None:
    """Sleep until this key's token use in the last 60s + estimate fits
    under the free-tier limit. The estimate comes from the request itself
    (input tokens + expected output), so a short video never waits at all
    and a long one spreads its batches across minute windows instead of
    failing into 65s retries."""
    while True:
        with _CHAT_TOKEN_LOCK:
            now = time.monotonic()
            _CHAT_TOKEN_LOG[:] = [
                (t, n) for t, n in _CHAT_TOKEN_LOG if now - t < _CHAT_TOKEN_WINDOW
            ]
            used = sum(n for _, n in _CHAT_TOKEN_LOG)
            if used + estimate <= _CHAT_TOKEN_LIMIT:
                return
            oldest = _CHAT_TOKEN_LOG[0][0]
        time.sleep(max(1.0, _CHAT_TOKEN_WINDOW - (time.monotonic() - oldest) + 0.5))
TRANSLATE_BATCH = 50  # segments per LLM call (translation is heavier)
TRANSLATE_SYSTEM = (
    "你是英中翻译。用户给你一段英文语音转写的分段文本，每行前面有编号。"
    "你的任务：把每行翻译成中文，保持原意，不增删内容、不润色、不解释；"
    "人名、地名、品牌、型号、专有名词保留英文原文；"
    "日期、数字按中文习惯写（例如 October 12 -> 10月12日）；"
    "只返回你翻译过的行，每行格式“编号. 翻译后的文本”；没有翻译的行不要返回；"
    "不要输出任何多余内容。"
)
PROOFREAD_SYSTEM = (
    "你是中文语音转写校对员。用户给你一段中文语音转写的分段文本，每行前面有编号。"
    "你的任务：只修正其中听错的同音字、错别字（例如“键位”被听成“箭位”、“趴”被听成“啪”），"
    "结合上下文和整段内容判断。规则：只改错字，不改句式、不增删内容、不润色、不解释；"
    "如果某句话按字面讲不通，或与前后文的意思对不上（比如前面刚提到左探头，后面出现意思不明的防探头），"
    "按上下文推断最合理的词来修正；"
    "注意检查漏字：转写有时候会漏掉一个字，特别是重复的字、叠词（如“东东”被写成“东”），"
    "或句子读起来少了半截；如果某个词在同一段里别处出现过更完整的写法，"
    "按更完整的写法补全（如别处出现“东东ID”，这里的“东电竞”就该是“东东电竞”）；"
    "注意常见的固定说法：说话里常用“这步棋”“这一招”“这一手”这类讲策略的固定说法；"
    "如果某行读起来别扭、又和某个固定说法发音接近，优先按固定说法修正"
    "（例如“这不岂是多妙”很可能是“这步棋有多妙”）；"
    "讲学习、看辩论、长见识的语境里，“找脑子”应为“长脑子”"
    "（长和找发音接近，Whisper 常把“长脑子”听成“找脑子”，"
    "而“找脑子”字面是“寻找脑子”，讲不通）；"
    "口语里常见的固定搭配要特别留意，读起来别扭时按固定搭配修正："
    "“试错成本”（不是“失落成本”，试和失、错和落音近）、“机会成本”“沉没成本”；"
    "“跟某人分享/交流”（不是“陪某人分享”）；“如果你想……”（不是“如果你将……”，想和将音近）；"
    "想/将、跟/陪/和 这几组近音字最容易听混，通读时要留意，按上下文选最通顺的一个；"
    "如果某行里的型号、编号与上面列出的反复出现的型号只差一两个字母，优先按反复出现的那个修正"
    "（例如视频里 CT5 出现多次，某行出现 CP5 很可能是把 T 听成了 P）；"
    "视频标题里的英文产品名、模型名是正确拼写，正文里读起来别扭的中文同音字或缩写"
    "如果和标题里的英文名发音接近，要还原成那个英文名，不要保留中文音译；"
    "注意中英夹杂：说话人有时会说英文单词，转写可能把英文听成了中文同音字"
    "（例如“畅选”其实是 chance、“来味”其实是 level）；"
    "如果某行中文读起来别扭、又和某个英文单词发音接近、且按英文理解更符合上下文，就改成那个英文单词；"
    "特别注意“趴”要看上下文：讲游戏操作时的“趴键”“趴下”是原意，不要改；"
    "但“参加个趴”“开个趴”“去个趴”这种搭配里，“趴”是 party（派对、聚会）的音译，"
    "要改成 party（例如前后在讲论坛、合影、社交场合时，“我去参加个趴”应改为“我去参加个party”）；"
    "已经写对的英文单词不要改成中文，也不要改动；"
    "输出必须是简体中文，不要出现繁体字；"
    "只返回你改动过的行，每行格式“编号. 修正后的文本”；没有改动的行不要返回；"
    "不要输出任何多余内容。"
)
# Punctuation rule, appended to the proofread prompt when the page's
# "自动加标点" switch is on (default). Whisper's Chinese output has almost
# no punctuation, and the base prompt only says "只改错字", so without this
# the result is one long unpunctuated wall of text (reported 2026-11-19).
# The page switch itself used to be a dead button that only toggled its own
# CSS class and never reached the backend; it is now wired through the
# /transcribe `punctuate` field.
PROOFREAD_PUNCT_RULE = (
    "另外，给文本加上标点符号：按语义断句，短暂停顿用逗号，完整的一句话结束用句号，"
    "问句用问号，感叹用感叹号，列举或并列的短语之间用顿号；"
    "只加标点，不要改任何字、不要增删内容、不要改句式；"
    "没有标点的行也要返回，加了标点就算改动。"
)
# English-gloss step: runs AFTER proofreading (so misheard English like 趴 has
# already been turned back into party) and only on lines that contain English.
ANNOTATE_BATCH = 60  # lines per LLM call; only English-bearing lines are sent
ANNOTATE_SYSTEM = (
    "你是字幕编辑。用户给你一段视频字幕里的若干行（已经校对过），每行前面有编号。"
    "你的任务：给每行里出现的英文单词或英文短语，在它后面紧跟一个全角括号，写上它在这句话里的中文意思，"
    "例如“你去寻找自己的chance”改成“你去寻找自己的chance（机会）”，"
    "“我去参加个party”改成“我去参加个party（派对）”。"
    "规则：中文意思要简短（一般 2 到 6 个字），按这句话的上下文取最贴切的意思；"
    "整个英文短语（如 face to face）作为一个整体只标一个意思，不要拆开；"
    "人名、品牌名、型号编号、缩写、字母加数字的写法（如 CT5、iPhone、ID、GPT-6、OK）不用加释义，保持原样；"
    "常见科技名词、公司名、产品名也不用加释义，例如 GPU、CPU、AI、GPT、Claude、Gemini、ChatGPT、Meet、API、WiFi、USB、Windows、Android、Google、Microsoft、Apple、OpenAI，这些词大家都知道是什么意思；"
    "括号里的中文意思用简体中文，不要用繁体字；"
    "已经带有括号解释的英文词不要重复加；"
    "除了加括号释义，不要改动这一行的任何其他字，不要改标点，不要改中文，不要润色；"
    "只返回你加过释义的行，每行格式“编号. 加好释义的文本”；没有英文词需要加释义的行不要返回；"
    "不要输出任何多余内容。"
)
MAX_GROQ_BYTES = 25 * 1024 * 1024          # Groq rejects files over 25 MB
DOUYIN_REFERER = "https://www.douyin.com/"

MODELS = {
    "fast": "whisper-large-v3-turbo",
    "accurate": "whisper-large-v3",
}

# Traditional -> Simplified: Whisper (language="zh") often outputs Traditional
# Chinese, and the proofreader only rewrites lines it thinks are wrong, so
# Traditional slips through untouched. Normalize everything to Simplified at
# the end of the pipeline. opencc-python-reimplemented is pure Python, no
# system dependencies.
try:
    from opencc import OpenCC
    _T2S = OpenCC("t2s")
except Exception:
    _T2S = None


def _to_simplified(text: str) -> str:
    """Convert Traditional Chinese to Simplified; no-op when unavailable."""
    if _T2S is None:
        return text
    try:
        return _T2S.convert(text)
    except Exception:
        return text

app = FastAPI(title="video-to-subtitle")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # personal trial backend
    allow_methods=["*"],
    allow_headers=["*"],
)


class PipelineError(Exception):
    """A failure in one pipeline step, with a plain-language message."""

    def __init__(self, step: str, message: str, status: int = 502):
        super().__init__(message)
        self.step = step
        self.message = message
        self.status = status


def _run(cmd: list[str], step: str, what: str) -> str:
    """Run a subprocess command; raise PipelineError on failure."""
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        raise PipelineError(step, f"{what}失败: {detail[-1] if detail else '未知错误'}")
    return (proc.stdout or "").strip()


# ---------------------------------------------------------------- pipeline

def _resolve_url(url: str) -> str:
    """Follow redirects to the final URL. Short links (b23.tv, v.douyin.com
    without a host entry, etc.) redirect to the real platform page; the
    parsers match on the host name, so an unresolved short link matches
    nothing and parse fails. Returns the original URL on any failure."""
    try:
        resp = httpx.head(
            url,
            headers={"User-Agent": CHROME_UA},
            timeout=httpx.Timeout(15.0, connect=5.0),
            follow_redirects=True,
        )
        final = str(resp.url)
        if final and final != url:
            print(f"[resolve] {url} -> {final}", flush=True)
            return final
    except httpx.RequestError:
        pass
    # HEAD is sometimes rejected (405/403); try a tiny GET with Range.
    try:
        with httpx.stream(
            "GET", url,
            headers={"User-Agent": CHROME_UA, "Range": "bytes=0-0"},
            timeout=httpx.Timeout(15.0, connect=5.0),
            follow_redirects=True,
        ) as resp:
            final = str(resp.url)
            if final and final != url:
                print(f"[resolve] {url} -> {final}", flush=True)
                return final
    except httpx.RequestError:
        pass
    return url


def _json_loose(text: str):
    """Parse JSON from a response body that may have non-JSON junk prepended
    (hk0's Bilibili endpoint prints PHP Deprecated warnings before the JSON,
    which makes resp.json() raise). Returns the parsed object or None."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    i = text.find("{")
    if i < 0:
        return None
    try:
        return json.loads(text[i:])
    except json.JSONDecodeError:
        return None


def _parse_via_zacao(url: str) -> tuple[str, str, list[str], bool] | None:
    """Try zacao. Returns (video_url, title, backup_urls, is_huge) or None."""
    try:
        resp = httpx.get(
            ZACAO_URL,
            params={"url": url},
            headers={"User-Agent": CHROME_UA},
            timeout=httpx.Timeout(60.0, connect=10.0),
            follow_redirects=True,
        )
    except httpx.RequestError:
        return None
    if resp.status_code != 200:
        return None
    payload = _json_loose(resp.text)
    if not isinstance(payload, dict):
        return None
    if payload.get("code") != 200:
        return None
    data = payload.get("data") or {}
    video_url = (
        data.get("source_video_url")
        or data.get("sourceURL")
        or data.get("video_url")
    )
    if not video_url:
        return None
    # The other URL field, when different, is a second address for the
    # same video (different CDN host) -- a free fallback if the first
    # host is unreachable from the server (Errno 101, seen 2026-11-18).
    backups = []
    for key in ("video_url", "sourceURL", "source_video_url"):
        alt = data.get(key)
        if alt and alt != video_url and alt not in backups:
            backups.append(alt)
    title = (
        data.get("title")
        or data.get("desc")
        or data.get("aweme_desc")
        or "未命名视频"
    )
    return video_url, str(title), backups, False


def _parse_via_hk0(url: str) -> tuple[str, str, list[str], bool] | None:
    """Try hk0.cc (no key). Returns (video_url, title, backups, is_huge)."""
    endpoint = None
    for host, ep in HK0_ENDPOINTS:
        if host in url:
            endpoint = ep
            break
    if not endpoint:
        return None
    try:
        resp = httpx.get(
            f"{HK0_BASE}/{endpoint}",
            params={"url": url},
            headers={"User-Agent": CHROME_UA},
            timeout=httpx.Timeout(60.0, connect=10.0),
            follow_redirects=True,
        )
    except httpx.RequestError:
        return None
    if resp.status_code != 200:
        return None
    payload = _json_loose(resp.text)
    if not isinstance(payload, dict):
        return None
    if payload.get("code") != 200:
        return None
    data = payload.get("data") or {}
    video_url = data.get("url") or data.get("video_url")
    if not video_url:
        return None
    title = data.get("title") or data.get("desc") or "未命名视频"
    # hk0 returns video_backup: same video on other CDN hosts. Its primary
    # URL is sometimes the huge original (e.g. Douyin 751 MB for a 7-min
    # video); the backups are usually the compressed ~60 MB version, so a
    # huge primary goes last in the candidate order.
    backups = []
    for item in data.get("video_backup") or []:
        if isinstance(item, str) and item and item != video_url and item not in backups:
            backups.append(item)
    for key in ("video_url",):
        alt = data.get(key)
        if alt and alt != video_url and alt not in backups:
            backups.append(alt)
    try:
        size = int(data.get("size") or 0)
    except (TypeError, ValueError):
        size = 0
    is_huge = size > 200 * 1024 * 1024
    return video_url, str(title), backups, is_huge


def _parse_via_digitaldialogue(url: str) -> tuple[str, str, list[str], bool] | None:
    """Try digitaldialogue.com.au /api/info (free, no key). Douyin /
    TikTok / X / Instagram only. Returns (video_url, title, backups,
    is_huge) or None. The direct URL is short-lived (~5 min), so the
    pipeline must download it at once -- it does."""
    if not any(host in url for host in DD_HOSTS):
        return None
    try:
        resp = httpx.get(
            DD_INFO_URL,
            params={"url": url},
            headers={"User-Agent": CHROME_UA},
            timeout=httpx.Timeout(60.0, connect=10.0),
            follow_redirects=True,
        )
    except httpx.RequestError:
        return None
    if resp.status_code != 200:
        return None
    payload = _json_loose(resp.text)
    if not isinstance(payload, dict):
        return None
    if payload.get("error"):
        return None
    direct = payload.get("direct") or {}
    video_url = direct.get("url")
    if not video_url:
        return None
    title = payload.get("title") or "未命名视频"
    return video_url, str(title), [], False


PARSERS = [
    ("zacao", _parse_via_zacao),
    ("hk0", _parse_via_hk0),
    ("digitaldialogue", _parse_via_digitaldialogue),
]


def stream_candidates(url: str):
    """Step 1: resolve the link, yielding (title, video_url) AS EACH PARSER
    FINISHES instead of waiting for all of them.

    All three parsers (zacao, hk0.cc, digitaldialogue) are started at the
    same time in background threads. Before, they ran one after the other,
    each allowed up to 60 s, so one slow or hanging parser cost a full
    minute before the other was even asked (a 3-minute video spent ~60 s
    in "parse"). Now the download starts on the first address that
    arrives; the slower parser's addresses are only waited for if the
    first ones fail to download (e.g. Errno 101 on an unreachable CDN
    host), so no time is lost and no fallback is lost either.

    Within one parser's answer the order is: normal address, its backups,
    and a huge original file (hk0 sometimes returns 751 MB for a 7-minute
    video) is held back until every parser has reported, so a compressed
    version from the other parser is preferred.
    Raises PipelineError("parse") only if NO address came out at all."""
    # Resolve short links first (b23.tv -> bilibili.com, etc.): the parsers
    # match on the host name, and an unresolved short link matches nothing.
    url = _resolve_url(url)
    results: "queue.Queue[tuple[str, float, tuple | None]]" = queue.Queue()

    def work(name, fn):
        t0 = time.monotonic()
        try:
            result = fn(url)
        except Exception:
            # A parser must never crash the job.
            result = None
        results.put((name, time.monotonic() - t0, result))

    for name, fn in PARSERS:
        threading.Thread(target=work, args=(name, fn), daemon=True).start()

    seen: set[str] = set()
    deferred: list[tuple[str, str]] = []  # huge originals, tried last
    yielded = 0
    for _ in PARSERS:
        name, took, result = results.get()
        print(f"[parse] {name} {'ok' if result else 'none'} {took:.1f}s", flush=True)
        if not result:
            continue
        video_url, title, backup_urls, is_huge = result
        for u in ([] if is_huge else [video_url]) + list(backup_urls):
            if u and u not in seen:
                seen.add(u)
                yielded += 1
                yield title, u
        if is_huge and video_url and video_url not in seen:
            seen.add(video_url)
            deferred.append((title, video_url))
    for title, u in deferred:
        yielded += 1
        yield title, u
    if not yielded:
        raise PipelineError("parse", "这个链接解析不出来，换个链接试试")


def parse_candidates(url: str) -> tuple[str, list[str]]:
    """Materialised form of stream_candidates: (title, [url, ...]).
    Waits for every parser; the pipeline itself uses the stream."""
    title = ""
    urls: list[str] = []
    for t, u in stream_candidates(url):
        title = title or t
        urls.append(u)
    return title, urls


def parse_link(url: str) -> tuple[str, str]:
    """Back-compat wrapper: first candidate only."""
    title, candidates = parse_candidates(url)
    return candidates[0], title


def download_video(video_url: str, dest: Path) -> None:
    """Step 2: download the video file. For files over 20 MB, fetch 4 byte
    ranges in parallel (several CDNs serve one connection slowly but allow
    concurrent ranges); small files and servers without Range support fall
    back to a single stream. Retries up to 3 times, resuming with HTTP Range
    from where the last attempt stopped: a dropped connection on a large
    file (e.g. Bilibili ~245 MB, peer closed at 82%) picks up the remaining
    bytes instead of starting over."""
    headers = {"User-Agent": CHROME_UA}
    if "douyin" in video_url:
        headers["Referer"] = DOUYIN_REFERER
    # Find the total size with a 1-byte Range probe; fall back to single
    # stream if the server won't tell us (or won't do ranges).
    total = 0
    try:
        with httpx.stream(
            "GET", video_url,
            headers={**headers, "Range": "bytes=0-0"},
            timeout=httpx.Timeout(30.0, connect=10.0),
            follow_redirects=True,
        ) as resp:
            if resp.status_code == 206:
                cr = resp.headers.get("Content-Range", "")
                total = int(cr.split("/")[-1]) if "/" in cr else 0
    except _CONNECT_ERRORS as exc:
        # Can't open a connection at all: don't fall into the 3-retry loop
        # below (it would hit the same wall three times, ~10 s each for a
        # timeout). Let the caller move on to the next candidate address.
        raise PipelineError("download", f"连不上: {exc}")
    except httpx.RequestError:
        total = 0
    if total > 20 * 1024 * 1024:
        try:
            _download_parallel(video_url, dest, total, headers)
            if dest.stat().st_size == total:
                return
        except Exception:
            pass  # fall through to the single-stream path
    last_exc: Exception | None = None
    for _attempt in range(3):
        downloaded = dest.stat().st_size if dest.exists() else 0
        req_headers = dict(headers)
        if downloaded > 0:
            req_headers["Range"] = f"bytes={downloaded}-"
        try:
            with httpx.stream(
                "GET",
                video_url,
                headers=req_headers,
                timeout=httpx.Timeout(600.0, connect=10.0),
                follow_redirects=True,
            ) as resp:
                if resp.status_code not in (200, 206):
                    raise PipelineError("download", f"视频下载失败，HTTP {resp.status_code}")
                # Server ignored Range and answered 200: restart from scratch.
                mode = "ab" if (resp.status_code == 206 and downloaded > 0) else "wb"
                with open(dest, mode) as f:
                    for chunk in resp.iter_bytes(1024 * 256):
                        f.write(chunk)
        except _CONNECT_ERRORS as exc:
            if downloaded == 0:
                # Never got a connection: same fail-fast rule as the probe.
                raise PipelineError("download", f"连不上: {exc}")
            # A resume after a mid-stream drop could not reconnect: that is
            # a flaky host rather than an unreachable one, so keep trying.
            last_exc = exc
            time.sleep(2)
            continue
        except httpx.RequestError as exc:
            last_exc = exc
            time.sleep(2)
            continue
        if dest.stat().st_size == 0:
            raise PipelineError("download", "视频下载下来是空文件")
        return
    raise PipelineError("download", f"下载中断，重试3次仍失败: {last_exc}")


def download_video_any(candidates, dest: Path) -> str:
    """Try each candidate URL in order until one downloads.

    A candidate that fails (e.g. its CDN host is unreachable from this
    server) must not poison the next one: the partial file and any
    .part* chunks are deleted first, because download_video resumes from
    the existing file size -- resuming a different video's bytes would
    corrupt the file. Returns the URL that worked."""
    failures: list[str] = []
    tried = 0
    for video_url in candidates:
        tried += 1
        for suffix in ("", ".part0", ".part1", ".part2", ".part3"):
            try:
                (dest.with_suffix(suffix) if suffix else dest).unlink(missing_ok=True)
            except OSError:
                pass
        try:
            download_video(video_url, dest)
        except PipelineError as exc:
            reason = exc.message
        except Exception as exc:  # pragma: no cover - safety net
            reason = f"{type(exc).__name__}: {exc}"
        else:
            if dest.exists() and dest.stat().st_size > 0:
                print(f"[download] ok {_describe_host(video_url)}", flush=True)
                return video_url
            reason = "视频下载下来是空文件"
        # Record WHICH host failed and what addresses it resolves to: when a
        # job fails, this is the only clue to why (e.g. an IPv6-only CDN host
        # gives Errno 101 on a server with no IPv6 route).
        failures.append(f"{_describe_host(video_url)} {reason}")
        print(f"[download] fail {failures[-1]}", flush=True)
    if not failures:
        raise PipelineError("download", "没有可用的下载地址")
    raise PipelineError(
        "download",
        f"视频下载失败，试了{tried}个地址都不行，请过一会儿再试。详情：" + "；".join(failures[:4]),
    )


def _describe_host(video_url: str) -> str:
    """Short 'host（IPv4×n，IPv6×m）' label for logs and error messages.

    Never raises and never blocks long: it only runs on the failure path."""
    try:
        host = urlsplit(video_url).hostname or video_url[:40]
    except ValueError:
        return video_url[:40]
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return f"{host}（域名解析失败）"
    v4 = len({i[4][0] for i in infos if i[0] == socket.AF_INET})
    v6 = len({i[4][0] for i in infos if i[0] == socket.AF_INET6})
    return f"{host}（IPv4×{v4}，IPv6×{v6}）"


def download_with_reparse(url: str, candidates, dest: Path) -> str:
    """Download from the candidates (a list or a lazy stream); if every one
    fails, parse the link again and try the fresh addresses once more.

    The CDN hosts and signed URLs change with every parse (e.g.
    v11/v13-default.365yg.com), so a second parse often yields an address
    that works, and it also gives a transient failure a second chance."""
    try:
        return download_video_any(candidates, dest)
    except PipelineError as first:
        if first.step == "parse":
            # Nothing could be parsed at all (not a download failure): a
            # second parse would only cost another wait.
            raise
        time.sleep(3)
        try:
            return download_video_any((u for _t, u in stream_candidates(url)), dest)
        except PipelineError as second:
            if second.step == "parse":
                raise first
            raise


def _download_parallel(video_url: str, dest: Path, total: int, headers: dict) -> None:
    """Download a file in 4 concurrent Range chunks, then concatenate."""
    import concurrent.futures

    parts = 4
    chunk_size = (total + parts - 1) // parts
    part_paths = [dest.with_suffix(f".part{i}") for i in range(parts)]

    def fetch(i: int) -> None:
        start = i * chunk_size
        end = min(total - 1, start + chunk_size - 1)
        with httpx.stream(
            "GET", video_url,
            headers={**headers, "Range": f"bytes={start}-{end}"},
            timeout=httpx.Timeout(600.0, connect=10.0),
            follow_redirects=True,
        ) as resp:
            if resp.status_code != 206:
                raise PipelineError("download", f"并行下载失败，HTTP {resp.status_code}")
            with open(part_paths[i], "wb") as f:
                for chunk in resp.iter_bytes(1024 * 256):
                    f.write(chunk)

    with concurrent.futures.ThreadPoolExecutor(max_workers=parts) as pool:
        list(pool.map(fetch, range(parts)))
    with open(dest, "wb") as out:
        for p in part_paths:
            with open(p, "rb") as f:
                out.write(f.read())
            p.unlink()


def probe_duration(video_path: Path) -> float:
    """ffprobe: video duration in seconds."""
    out = _run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        "audio",
        "读取视频时长",
    )
    try:
        return float(out)
    except ValueError:
        raise PipelineError("audio", "读取视频时长失败")


def extract_audio(video_path: Path, tmpdir: Path) -> Path:
    """Step 3: get the audio track. First try a stream copy (no re-encode,
    nearly instant when the video's audio is already AAC); fall back to
    re-encoding to 128k MP3. Returns the audio file path (may be .m4a)."""
    m4a_path = tmpdir / "audio.m4a"
    try:
        _run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(video_path),
                "-vn", "-c:a", "copy",
                str(m4a_path),
            ],
            "audio",
            "提取音频",
        )
        if m4a_path.stat().st_size > 0:
            return m4a_path
    except (PipelineError, OSError):
        pass
    mp3_path = tmpdir / "audio.mp3"
    _run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(video_path),
            "-vn", "-c:a", "libmp3lame", "-b:a", "128k",
            str(mp3_path),
        ],
        "audio",
        "提取音频",
    )
    if mp3_path.stat().st_size == 0:
        raise PipelineError("audio", "提取出来的音频是空的")
    return mp3_path


def split_audio(mp3_path: Path, duration: float, tmpdir: Path) -> list[tuple[Path, float]]:
    """Split the audio into chunks under the Groq size limit.

    Returns a list of (chunk_path, time_offset_seconds). Each chunk is cut
    with a stream copy (no re-encode, nearly instant) when the source
    allows it; falls back to re-encoding to 128k MP3. Chunk length is
    sized from the source's actual bitrate (23 MB target), so a
    high-bitrate AAC source gets shorter chunks than a 128k MP3.
    """
    size = mp3_path.stat().st_size
    if size <= MAX_GROQ_BYTES:
        return [(mp3_path, 0.0)]
    # Size chunks by the ACTUAL bitrate, not an assumed 128k: a 1507s chunk
    # of 166k AAC is ~31 MB and Groq rejects it with 413 (seen 2026-11-24
    # on a 27-min Bilibili video). 23 MB target leaves headroom under the
    # 25 MB limit; floor at 60s so a very high-bitrate source still moves.
    bytes_per_sec = size / duration if duration > 0 else 16000
    chunk_seconds = max(60, int((23 * 1024 * 1024) / bytes_per_sec))
    chunks: list[tuple[Path, float]] = []
    start = 0.0
    index = 0
    while start < duration:
        chunk_path = tmpdir / f"chunk{index}.m4a"
        copied = False
        try:
            _run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", str(start), "-t", str(chunk_seconds),
                    "-i", str(mp3_path),
                    "-vn", "-c:a", "copy",
                    str(chunk_path),
                ],
                "audio",
                "切分长音频",
            )
            copied = chunk_path.stat().st_size > 0
        except (PipelineError, OSError):
            copied = False
        if not copied:
            chunk_path = tmpdir / f"chunk{index}.mp3"
            _run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", str(start), "-t", str(chunk_seconds),
                    "-i", str(mp3_path),
                    "-vn", "-c:a", "libmp3lame", "-b:a", "128k",
                    str(chunk_path),
                ],
                "audio",
                "切分长音频",
            )
        chunks.append((chunk_path, start))
        start += chunk_seconds
        index += 1
    return chunks


# Whisper verbose_json returns the detected language as a name
# ("english", "chinese", ...). Groq's `language` parameter wants an
# ISO 639-1 code, so map the common names back to codes. Anything
# unmapped falls back to auto-detect (omit the parameter).
_LANG_NAME_TO_CODE = {
    "english": "en", "chinese": "zh", "japanese": "ja", "korean": "ko",
    "spanish": "es", "french": "fr", "german": "de", "italian": "it",
    "portuguese": "pt", "russian": "ru", "arabic": "ar", "hindi": "hi",
    "indonesian": "id", "vietnamese": "vi", "thai": "th", "turkish": "tr",
    "dutch": "nl", "polish": "pl", "ukrainian": "uk", "swedish": "sv",
}


def _detect_lang_code(result: dict) -> str:
    """Normalize Whisper's detected language to an ISO 639-1 code (or "")."""
    lang = (result.get("language") or "").strip().lower()
    if not lang:
        return ""
    if len(lang) == 2 and lang.isalpha():
        return lang
    return _LANG_NAME_TO_CODE.get(lang, "")


def _cjk_ratio(text: str) -> float:
    """Fraction of CJK characters among letters in text (0 when no text)."""
    if not text:
        return 0.0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    letters = sum(1 for ch in text if ch.isalpha())
    total = cjk + letters
    return (cjk / total) if total else 0.0


def transcribe_file(audio_path: Path, model: str, api_key: str, language: str = None) -> dict:
    """Step 4: one Groq transcription call (verbose_json -> segments).

    language: ISO 639-1 code to force, or None to let Whisper auto-detect.
    Forcing "zh" on an English video makes Whisper translate the English
    into garbled Chinese (e.g. "December 12, 2026" -> "在12月12日2026年"),
    so callers auto-detect from the first chunk instead.
    """
    with open(audio_path, "rb") as f:
        files = {"file": (audio_path.name, f, "audio/mpeg")}
        data = {
            "model": model,
            # NOTE: do NOT add a `prompt` here. Tested 2026-11-17: an
            # instructional bilingual prompt ("中文写中文，英文写英文…")
            # makes Whisper echo the prompt itself ("中文写中文，") instead
            # of transcribing the audio. English words misheard as Chinese
            # ("畅选" for chance) are fixed downstream by the proofreader,
            # which has the full context to tell them apart.
            "response_format": "verbose_json",
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            # Cloudflare in front of api.groq.com blocks non-browser UAs (403/1010)
            "User-Agent": CHROME_UA,
        }
        try:
            resp = httpx.post(
                GROQ_URL,
                headers=headers,
                files=files,
                data=data,
                timeout=httpx.Timeout(600.0, connect=10.0),
            )
        except httpx.RequestError as exc:
            raise PipelineError("transcribe", f"转写服务连不上: {exc}")
    if resp.status_code == 401:
        raise PipelineError("transcribe", "Groq API key 无效，请检查服务器上的 GROQ_API_KEY")
    if resp.status_code != 200:
        raise PipelineError("transcribe", f"转写失败，Groq 返回 HTTP {resp.status_code}")
    try:
        return resp.json()
    except json.JSONDecodeError:
        raise PipelineError("transcribe", "转写服务返回了无法识别的内容")


def _extract_anchors(segments: list[dict], title: str = "") -> str:
    """Find proper names / model codes worth anchoring the proofreader to.

    Whisper often mishears one letter of a code once (CT5 -> CP5) while
    getting it right everywhere else. A proofreader that only sees 100
    segments at a time cannot spot that inconsistency, so the frequent
    forms are collected up front and handed to every batch as anchors.
    Letter+digit tokens count (CT5, 4S, GPT-6), and so do capitalised
    English words that recur (Neon, Hydrogen, Orchestrator -- model and
    product names in AI videos; reported 2026-12-07, when "Neon" came
    out as the Chinese homophone 奶 and nothing anchored it back).
    English tokens from the video title always count: the title spelling
    is authoritative even when the name appears only once in the body.
    Most frequent first, capped so the prompt stays small.
    Returns "" when there is nothing worth anchoring.
    """
    counts: Counter[str] = Counter()
    token_re = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")
    for seg in segments:
        for token in token_re.findall(seg.get("text", "")):
            has_digit = any(c.isdigit() for c in token)
            capitalised = token[0].isupper() and len(token) >= 3
            if (has_digit and len(token) >= 2) or capitalised:
                counts[token] += 1
    title_tokens = []
    for token in token_re.findall(title or ""):
        if len(token) >= 3 and token not in title_tokens:
            title_tokens.append(token)
    frequent = [(tok, n) for tok, n in counts.most_common(12) if n >= 2]
    parts = [f"{tok}（标题）" for tok in title_tokens[:8]]
    parts += [f"{tok}（{n}次）" for tok, n in frequent if tok not in title_tokens]
    return "、".join(parts[:16])


def _proofread_batch(
    batch: list[dict],
    title: str,
    api_key: str,
    anchors: str = "",
    system: str = PROOFREAD_SYSTEM,
    extra_chars: int = 20,
    max_tokens: int = 4096,
) -> dict[int, str] | None:
    """Proofread one batch; returns {1-based index: corrected text}.

    Returns only the lines the model changed (sparse output); {} means the
    model ran and found nothing to change. On any failure returns None (the
    caller keeps the originals AND counts the batch as failed, so the page
    can say the proofreading did not run instead of silently showing
    uncorrected text). Retries on 429: the free tier
    for this model allows only 8000 tokens/min, so a long video's batches
    will hit the limit -- wait out the minute window and try again.

    `system` and `extra_chars` let the English-gloss step reuse this same
    call/parse/retry logic with its own prompt and a bigger length allowance
    (a line can legitimately grow by a few "（中文意思）" groups).
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": CHROME_UA,
        "Content-Type": "application/json",
    }
    numbered = "\n".join(f"{i + 1}. {s.get('text', '')}" for i, s in enumerate(batch))
    user_msg = f"视频标题：{title}\n"
    if anchors:
        user_msg += f"标题与正文中的专名/型号（正确拼写）：{anchors}\n"
    user_msg += f"转写分段：\n{numbered}"
    # Token cost of this call, for the pacing check: input tokens from the
    # request size, output tokens ~ input when punctuation is on (the model
    # returns nearly every line, max_tokens 8192) and small otherwise.
    input_tokens = int((len(system) + len(user_msg)) / 1.5)
    est_tokens = input_tokens + (input_tokens if max_tokens > 4096 else 300)
    for attempt in range(4):
        _wait_for_chat_budget(est_tokens)
        try:
            resp = httpx.post(
                GROQ_CHAT_URL,
                headers=headers,
                json={
                    "model": PROOFREAD_MODEL,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": 0,
                    "max_tokens": max_tokens,
                },
                timeout=httpx.Timeout(120.0, connect=10.0),
            )
        except Exception:
            return None
        if resp.status_code == 429:
            wait = 65
            try:
                retry_after = int(resp.headers.get("retry-after", "0"))
                if 0 < retry_after <= 120:
                    wait = retry_after
            except ValueError:
                pass
            if attempt < 3:
                time.sleep(wait)
                continue
            return None
        if resp.status_code != 200:
            return None
        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except Exception:
            return None
        # Record what this call actually spent, so the next call paces
        # against the real budget instead of guessing.
        try:
            spent = int(data.get("usage", {}).get("total_tokens") or 0)
        except Exception:
            spent = 0
        with _CHAT_TOKEN_LOCK:
            _CHAT_TOKEN_LOG.append((time.monotonic(), spent or est_tokens))
        parsed: dict[int, str] = {}
        for line in content.strip().splitlines():
            line = line.strip().strip("`").strip()
            if not line or "." not in line:
                continue
            num, _, text = line.partition(".")
            num = num.strip()
            text = text.strip()
            if not num.isdigit() or not text:
                continue
            idx = int(num)
            if not 1 <= idx <= len(batch):
                continue
            original = batch[idx - 1].get("text", "")
            # Guard against a runaway "correction" that rewrites the line.
            if len(text) > max(3 * len(original), len(original) + extra_chars):
                continue
            parsed[idx] = text
        return parsed
    return None


# Deterministic fixed-phrase corrections, applied after the LLM proofreader.
# These are Whisper homophone traps the proofreader has already missed in
# real videos, so they are enforced in code instead of relying on the model:
# - "找脑子" -> "长脑子": Whisper hears 长 (zhang) as 找 (zhao) in both
#   fast and accurate modes; user reported 2026-11-18 on the debate video
#   ("长脑子最累的方式就是多看辩论赛"), proofreader changed 6 other lines
#   in that job but left this one. "长脑子" is the idiom for growing one's
#   brain; "找脑子" (searching for a brain) makes no sense in context.
# - "长脑子最贵的方式" -> "长脑子最累的方式": same debate video, first
#   sentence. Whisper hears 累 (lei) as 贵 (gui); verified live 2026-11-19
#   the line still came out "最贵" after the 找脑子 fix. Scoped to the full
#   phrase on purpose: bare "最贵" is often correct elsewhere ("最贵的手机"),
#   so only this exact opening line is rewritten.
FIXED_PHRASES = {
    "找脑子": "长脑子",
    "长脑子最贵的方式": "长脑子最累的方式",
    # Reported 2026-11-20 on the GPT-6.2 video: the lightweight model is
    # "Sol", but the tool wrote "Zoom" ("轻量版Zoom"). Scoped to "轻量版Zoom"
    # on purpose: bare "Zoom" is a real app name (video conferencing) and
    # must not be rewritten elsewhere.
    "轻量版Zoom": "轻量版Sol",
    # Reported 2026-11-20 on the Anthropic IPO video (transcribed with this
    # tool). Whisper mishears the company/product names and several set
    # phrases. Only the clear, unambiguous ones are listed; the garbled
    # fragments that can't be pinned down ("老黄俗世缠身灯", "钱包馆",
    # "你玄智的心意", "EFOIT", "垄断器人", "真正的猫") are left alone.
    # Company / product names Whisper gets wrong:
    "Astrobic": "Anthropic",
    "Acerobic": "Anthropic",
    "Cloud Code": "Claude Code",
    "Chad GPT": "ChatGPT",
    "CHPT": "ChatGPT",
    "月支暗面": "月之暗面",
    # "语述人行机器人" must come before "人行机器人" (it contains it).
    "语述人行机器人": "宇树人形机器人",
    "语书": "宇树",
    "人行机器人": "人形机器人",
    # Set phrases Whisper mangles (the wrong form is not a real phrase):
    "试梦旅": "市梦率",
    "试梦率": "市梦率",
    "大步行": "大模型",
    "库城河": "护城河",
    "多头压柱": "多头押注",
    "总规会": "总归会",
    "尽亏损": "净亏损",
    "一年十月": "一年十倍",
    "那他们怎么付的": "那他们怎么富的",
    "东戈一刀西凯一块": "东割一刀西砍一块",
    "给老爷打公案": "给老A打工",
    "压住了B端市场": "押注了B端市场",
    "区别波动": "剧烈波动",
    "一把就掳到了": "一把就撸到了",
    # "Cloud" on its own = Claude (see FIXED_PATTERNS for the scoped cases);
    # this one exact phrase is the Uber usage-rate line.
    "Cloud的使用率": "Claude的使用率",
    # "AI" heard as "AMI" ("担心 AMI一哪天"). Real "AMI" (Amazon Machine
    # Image) is rare in these videos; a stray "AMI" token is Whisper.
    "AMI": "AI",
    # Reported 2026-11-25 on the Douyin video "年少有为真的不是什么好事":
    # "负战" is Whisper mishearing 负债 (fu zhai) as 负战 (fu zhan).
    # "负战" is not a real phrase, so it is safe to rewrite outright.
    # The same mishearing also comes out as "复战" (the user's run) --
    # that one IS a real word (rematch), so it is only handled by the
    # scoped regex in FIXED_PATTERNS below, not here.
    "负战": "负债",
    # Same video: the famous quote 王侯将相宁有种乎 came out as
    # "王洪江、向宁永走". The wrong form is not a real phrase.
    "王洪江、向宁永走": "王侯将相宁有种乎",
    # Reported 2026-11-25 on the Douyin video "挣钱的底层逻辑": the
    # gap-filled turbo segment heard 大号 (big account, da hao) as 大傲
    # (da ao). "这个大傲" is not a real phrase; in context it is always
    # "这个大号" (my big account, e.g. one with 90万 followers).
    "这个大傲": "这个大号",
    # Reported 2026-11-25 on the same video (verified by a second pass
    # with local faster-whisper small+medium): three more mishearings.
    # "一上来就说哈" is Whisper hearing 梭哈 (suo ha, go all-in, the
    # gambling term) as 说哈. The full phrase is not a real expression.
    "一上来就说哈": "一上来就梭哈",
    # "他会反评" is Whisper hearing 返贫 (fan pin, become poor again) as
    # 反评. "反评" is not a word; "挣到钱之后又返贫" is the only sense.
    "会反评": "会返贫",
    # "这个时候可听就会有同学问了" is Whisper hearing 肯定 (ken ding,
    # definitely) as 可听. "可听" IS a real word (audible), so only the
    # full phrase is rewritten, never bare "可听".
    "这个时候可听就会有同学问了": "这个时候肯定就会有同学问了",
    # Reported 2026-11-30 on the video about 十五五规划 / AI 自媒体博主赚钱:
    # four mishearings, all in the closing summary.
    # "十五部规划" is Whisper hearing 十五五规划 (the 15th Five-Year Plan)
    # as 十五部规划. The wrong form is not a real term. The same error also
    # comes out with digits as "15部估计划" (the user's screenshot) and
    # "十五部估计划" -- all three variants are listed.
    "十五部规划": "十五五规划",
    "十五部估计划": "十五五规划",
    "15部估计划": "十五五规划",
    # "趁热点" is Whisper hearing 蹭热点 (riding trending topics) as 趁热点.
    # "蹭热点" is the standard term for this kind of content; "趁热点" is
    # not a set phrase, so it is safe to rewrite outright.
    "趁热点": "蹭热点",
    # "很定的解法" is Whisper hearing 恒定的解法 (the fixed/constant
    # solution) as 很定的解法. "很定" is not a word, so the full phrase
    # is rewritten; bare "很定" is left alone.
    "很定的解法": "恒定的解法",
    # "西东见" is Whisper hearing 雄起 (xiong qi, the Sichuan cheer "rise
    # up") as 西东见. "西东见" is gibberish, not a real phrase.
    "西东见": "雄起",
    # Reported 2026-12-03 on the Douyin video of Sun Yuchen talking about
    # the AI bubble (Lin Ke interview): Whisper mishears English names
    # and several set phrases. Only the clear, unambiguous ones are
    # listed; the garbled fragments that can't be pinned down ("就家人二指了",
    # "小豆", "W装神弄鬼", "买烂的装备股票", "如果你撤过的话") and the
    # desktop AI agent tool names it couldn't identify ("Growth Board",
    # "MuseGorkobot") are left alone.
    # Dario Amodei (Anthropic founder) comes out as Darrell / Darrow /
    # Darrel. All three are real names elsewhere, but in a Chinese AI
    # video they are Whisper hearing "Dario"; same trade-off as "AMI"->"AI"
    # above (the real use is rare in these videos).
    "Darrell": "Dario",
    "Darrow": "Dario",
    "Darrel": "Dario",
    # Anthropic comes out as "Anthony Chobik". Same kind of mishearing
    # as "Astrobic"/"Acerobic" above; the wrong form is not a real name.
    "Anthony Chobik": "Anthropic",
    # OpenAI comes out as "OVN". "OVN" is a real tech term (Open Virtual
    # Network), so only rewrite it in the two spoken constructions from
    # the video, never bare "OVN".
    "用OVN": "用OpenAI",
    "OVN老": "OpenAI老",
    # "模棱两可" (ambiguous, hedging) heard as "摸了两个". "摸了两个"
    # is not a set phrase; only the full "说摸了两个" is rewritten.
    "说摸了两个": "说模棱两可",
    # Restaurant booking: 订位 (ding wei) heard as 定个位 / 定位 / 听到位.
    # "定个位" is not standard; "订位" is the restaurant term.
    "定个位": "订个位",
    # "定位" IS a real word (GPS/market positioning), so only rewrite it
    # in the exact spoken construction from the video.
    "可以回答，可以去定位": "可以回答，可以去订位",
    # "听到位" (heard clearly) is a real phrase, so only rewrite it in
    # the exact spoken construction from the video.
    "一定能听到位": "一定能订到位",
    # "车轱辘话" (talking in circles) heard as "扯咕噜话". "咕噜话"
    # is not a set phrase; "车轱辘话" is the idiom.
    "扯咕噜话": "扯车轱辘话",
    # "判断" (judgment) heard as "盘子" (plate). "盘子" is a real word
    # (a dish), so only rewrite it in the exact spoken construction.
    "就会给你一个盘子": "就会给你一个判断",
    # "价钱" heard as "情价". "情价" is not a word.
    "同样的情价": "同样的价钱",
    # Garbled sentence about accountability for bid-ranking ads. The
    # wrong form is nonsensical, so the whole phrase is rewritten.
    "也没有道理对你调避责任": "也没人能追究你的责任",
    # Clause-initial "Cloud" = Claude ("Cloud的宪法", "Cloud今天能",
    # "Cloud最大程度上"). Bare "Cloud" is not rewritten (Google Cloud /
    # iCloud are real names); the prefixed cases are in FIXED_PATTERNS.
    "Cloud的宪法": "Claude的宪法",
    "Cloud今天能": "Claude今天能",
    "Cloud最大程度上": "Claude最大程度上",
    # Reported 2026-12-07 on the Douyin Antigravity tutorial
    # (科特viktor, Gemini 4 Neon): a pile of AI product-name mishearings,
    # each verified against the video's burned-in subtitles / on-screen
    # UI. Only unambiguous forms are listed.
    # "媲美" (pi mei, comparable to) heard as "屏蔽" (ping bi, block):
    # "已经可以屏蔽甚至超越" is nonsensical; only the full construction
    # is rewritten, bare "屏蔽" (block ads etc.) is a real word.
    "可以屏蔽甚至超越": "可以媲美甚至超越",
    # "不降智" (no dumbing-down of the model) heard as "不降质".
    # "降质" is a real word elsewhere (image quality), so only the
    # "不降质正常用" construction from the video is rewritten.
    "不降质正常用": "不降智正常用",
    # "不用担心被封号" came out as "不用担心对方号" (gibberish).
    "不用担心对方号": "不用担心被封号",
    # Product name spelling: Google's product is "Antigravity" (one
    # word, no hyphen). Whisper writes Anti-Gravity / AntiGravity.
    "Anti-Gravity": "Antigravity",
    "AntiGravity": "Antigravity",
    # Orchestrator mode: the executor model is Hydrogen, heard as
    # "Zen" in "开着Zen当手脚" (Neon plans, Hydrogen executes).
    "开着Zen当手脚": "开着Hydrogen当手脚",
    # Live re-run 2026-12-07 heard the executor as "Neon" itself
    # ("开着 Neon 当手脚"); Neon is the brain, Hydrogen the hands.
    "开着 Neon 当手脚": "开着 Hydrogen 当手脚",
    "开着Neon当手脚": "开着Hydrogen当手脚",
    # "Neon" also heard as "Nian" in the orchestrator description.
    "拿 Nian 当脑子": "拿 Neon 当脑子",
    "交给 Nian": "交给 Neon",
    "用 Nian 加": "用 Neon 加",
    "Gemini Nian": "Gemini 4 Neon",
    # "Claude 的 Opus" heard as "Cloud 的 Opus" (live re-run).
    "Cloud 的 Opus": "Claude 的 Opus",
    "Cloud的Opus": "Claude的Opus",
    # "反代" (reverse-proxying quota to another shell) heard as
    # "反带"; only in the quota construction.
    "额度反带到": "额度反代到",
    # "Magpie" (the quota-relay tool named on screen) heard as "MacPi".
    "MacPi": "Magpie",
    # The slash command is /grill-me (interview-style clarification),
    # heard as "GrowMe".
    "GrowMe": "grill-me",
    # The localisation project is "antigravity2-cn" (on screen in the
    # video), heard as "Antigravity to CN". Must come after the
    # Anti-Gravity -> Antigravity normalisation above.
    "Antigravity to CN": "antigravity2-cn",
}
# Regex rules for the same kind of trap, where the wrong form varies.
# Reported 2026-11-19 on a "advice for young people" video, all three missed
# by the LLM proofreader in "accurate" mode:
# - "失落成本" -> "试错成本": 试(shi)错(cuo) heard as 失(shi)落(luo); "失落成本"
#   is not a phrase anyone says, "试错成本" is the standard one. The other
#   variants (实错/是错/使错/失错成本) are the same mishearing.
# - "陪他们分享" -> "跟他们分享": 跟(gen) heard as 陪(pei). "陪" + 分享/交流/聊聊
#   directly after the person word is unnatural; "陪他们一起分享" has 一起
#   in between so it is left alone.
# - "如果你将给年轻人" -> "如果你想给年轻人": 想(xiang) heard as 将(jiang) right
#   after 如果/要是/假如 + 你, before 给/跟.
FIXED_PATTERNS = [
    (re.compile(r"(?:失落|失错|实错|是错|使错)成本"), "试错成本"),
    (re.compile(r"陪(他们|她们|你们|大家|我们|你|他|她)(分享|交流|聊聊|聊一聊)"), r"跟\1\2"),
    (re.compile(r"(如果|要是|假如|假设)你将(给|跟)"), r"\1你想\2"),
    # Reported 2026-11-20 on the Anthropic IPO video: standalone "Cloud"
    # means Claude ("这个Cloud", "这Cloud", "老A的Cloud"). Bare "Cloud" is
    # NOT rewritten: Google Cloud / iCloud are real names.
    # Extended 2026-12-03 (Sun Yuchen AI-bubble video): also "那个Cloud"
    # and "用Cloud". The (?![a-zA-Z]) guard keeps "Cloudflare" intact.
    # Extended again 2026-12-03 after live verification of job 521732718857:
    # "看好Cloud" (bullish on Claude) was the one Cloud left unconverted.
    (re.compile(r"(这个|这|那个|老A的|用|看好)Cloud(?![a-zA-Z])"), r"\1Claude"),
    # Reported 2026-11-25 on the Douyin video "年少有为真的不是什么好事":
    # "复战" is the same 负债 mishearing as "负战" above (the user's run
    # had "复战" where a re-run had "负战"). But "复战" is a real word
    # (rematch, sports), so only rewrite it in debt constructions:
    # 会/变成/变/是 + 复战, or 复战 + 累累 (负债累累 is the set phrase).
    (re.compile(r"(会|变成|变|是)复战"), r"\1负债"),
    (re.compile(r"复战(累累)"), r"负债\1"),
    # Reported 2026-11-25 by the user himself on the Douyin video
    # "挣钱的底层逻辑": the speaker says 深耕 (shen geng, cultivate
    # deeply in an industry), Whisper hears 生根 (sheng gen, take root).
    # "生根" IS a real word (a plant taking root), so only rewrite it
    # after the industry context words 那就是 / 一直不断的去 / 行业 /
    # 说的 -- in a business video that is always 深耕, never 生根.
    (re.compile(r"(那就是|一直不断的去|行业|说的)生根"), r"\1深耕"),
    # Reported 2026-12-07 (Antigravity tutorial): model names heard as
    # Chinese homophones / abbreviations, verified on screen.
    # "Gemini4奶" = Gemini 4 Neon (奶 ~ the first syllable of Neon).
    (re.compile(r"Gemini\s*4\s*奶"), "Gemini 4 Neon"),
    # "OPS5.5" = Claude Opus 5.5. Scoped to OPS + version number;
    # bare "OPS" (operations) is left alone.
    (re.compile(r"(?<![A-Za-z])OPS\s*(\d)"), r"Opus \1"),
    # The orchestration mode is "Orchestrator", heard as
    # "Architecture" in "编排模式，英文叫Architecture".
    (re.compile(r"(编排模式[，,]英文叫)(\s*)Architecture"), r"\1\2Orchestrator"),
    # Live re-run wrote "不降质，正常用" with a comma.
    (re.compile(r"不降质([，,]?正常用)"), r"不降智\1"),
    # "Cloud 的 Opus" survived the phrase table on the live server
    # 2026-12-07; enforce it as a pattern as well.
    (re.compile(r"Cloud\s*的\s*Opus"), "Claude 的 Opus"),
]


def _apply_fixed_phrases(segments: list[dict]) -> int:
    """Replace known misheard fixed phrases; returns number of lines changed."""
    changed = 0
    for seg in segments:
        text = seg.get("text", "")
        new_text = text
        for wrong, right in FIXED_PHRASES.items():
            new_text = new_text.replace(wrong, right)
        for pattern, repl in FIXED_PATTERNS:
            new_text = pattern.sub(repl, new_text)
        if new_text != text:
            seg["text"] = new_text
            changed += 1
    return changed


def proofread_segments(segments: list[dict], title: str, api_key: str, punctuate: bool = True) -> tuple[list[dict], dict]:
    """Fix Whisper homophone errors with an LLM, keeping timestamps.

    Whisper hears sounds and guesses characters, so fast game slang comes out
    wrong in both fast and accurate modes (键位->箭位, 趴键->啪箭, 右探头->防探头).
    A language model reading the whole passage can fix these from context.
    Never raises: on any failure the original segments come back untouched.
    Returns (segments, stats) where stats counts changed lines and batches.

    `punctuate` (default True, from the page's 自动加标点 switch): also add
    punctuation, since Whisper's Chinese output has almost none. Adding
    punctuation makes nearly every line "changed", so the batch gets a bigger
    output-token cap and a bigger length allowance (the runaway guard would
    otherwise reject long punctuated lines).
    """
    if not segments:
        return segments, {"changed": 0, "batches": 0, "failed": 0}
    fixed = [dict(s) for s in segments]
    changed = 0
    batches = 0
    failed = 0  # batches where the model call itself failed (429, timeout, bad reply)
    system = PROOFREAD_SYSTEM + PROOFREAD_PUNCT_RULE if punctuate else PROOFREAD_SYSTEM
    extra_chars = 60 if punctuate else 20
    max_tokens = 8192 if punctuate else 4096
    # Anchor terms are computed once over the whole transcript and given to
    # every batch, so a one-off mishearing (CP5) can be caught against the
    # form that recurs (CT5) even when the two never share a batch.
    anchors = _extract_anchors(segments, title)
    for base in range(0, len(segments), PROOFREAD_BATCH):
        batch = segments[base:base + PROOFREAD_BATCH]
        batches += 1
        try:
            parsed = _proofread_batch(
                batch, title, api_key, anchors,
                system=system, extra_chars=extra_chars, max_tokens=max_tokens,
            )
        except Exception:
            parsed = None
        if parsed is None:
            # Not "nothing to fix": the proofreader did not run on this batch.
            # Counted so the page can warn that errors may remain.
            failed += 1
            print(f"[proofread] batch {batches} failed (model call error / rate limit)", flush=True)
            parsed = {}
        for idx, text in parsed.items():
            if fixed[base + idx - 1]["text"] != text:
                fixed[base + idx - 1]["text"] = text
                changed += 1
        # A short pause between batches: the free tier is 8000 tokens/min and
        # a full batch is ~1500 tokens, so back-to-back batches risk a 429
        # (which would cost a 65s retry and blow the proxy timeout). Two
        # seconds is enough to stay under the limit without stalling a
        # long video past the ~2 minute proxy ceiling.
        if base + PROOFREAD_BATCH < len(segments):
            time.sleep(2)
    return fixed, {"changed": changed, "batches": batches, "failed": failed}


_ENGLISH_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_GLOSS_RE = re.compile(r"（[^（）]*）")


def _only_glosses_added(original: str, new_text: str) -> bool:
    """True if new_text equals original once the （…） glosses are removed.

    This is the safety net for the gloss step: the model may only INSERT
    parenthesised meanings. If it also rewrote the Chinese, fixed the
    punctuation or dropped words, the line is rejected and the original is
    kept. ASCII parentheses are normalised first, and whitespace is ignored
    (Whisper segments often start with a space).
    """
    def norm(s: str) -> str:
        s = s.replace("(", "（").replace(")", "）")
        return re.sub(r"\s+", "", s)

    new_norm = norm(new_text)
    if "（" not in new_norm:
        return False
    return _GLOSS_RE.sub("", new_norm) == _GLOSS_RE.sub("", norm(original))


# Words everyone already knows -- never gloss these, even if the model does.
# The prompt tells the model to skip them, but it still glosses some (GPU,
# GPT, Claude, meet), so this is a code-level safety net.
NO_GLOSS = {
    # common tech terms
    "gpu", "cpu", "ai", "api", "wifi", "usb", "5g", "4g", "vr", "ar",
    "pc", "tv", "app", "os", "ios", "id", "ok", "vip", "diy",
    # companies / products (user: these need no explanation)
    "gpt", "claude", "gemini", "chatgpt", "meet", "google", "microsoft",
    "apple", "openai", "anthropic", "meta", "amazon", "tesla", "nvidia",
    "intel", "amd", "iphone", "ipad", "mac", "macbook", "windows",
    "android", "chrome", "safari", "firefox", "edge", "zoom", "teams",
    "slack", "discord", "telegram", "whatsapp", "wechat", "douyin",
    "tiktok", "youtube", "instagram", "facebook", "twitter", "reddit",
    "github", "git", "python", "java", "javascript", "html", "css",
    "sql", "linux", "docker",
    # AI model names (also need no explanation)
    "grok", "llama", "astra", "opus", "sonnet", "haiku", "mistral",
    "qwen", "deepseek", "kimi", "doubao", "glm", "ernie", "hunyuan",
    # units
    "kg", "km", "cm", "mm", "ml", "gb", "mb", "tb", "hz",
}
_GLOSS_WORD_RE = re.compile(r"([A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)?)\s*（[^（）]*）")


def _strip_denylisted_glosses(text: str) -> str:
    """Remove （中文意思） after words everyone already knows.

    Only the gloss is removed; the English word itself is kept.
    """
    def repl(m):
        token = m.group(1)
        base = token.lower().split("-")[0]
        if token.lower() in NO_GLOSS or base in NO_GLOSS:
            return token
        return m.group(0)
    return _GLOSS_WORD_RE.sub(repl, text)


def annotate_segments(segments: list[dict], title: str, api_key: str) -> tuple[list[dict], int]:
    """Add （中文意思） after English words, keeping timestamps.

    Only lines that contain an English word are sent to the LLM, so this
    costs few tokens (usually a handful of lines). Never raises: on any
    failure the segments come back unchanged. Returns (segments, count of
    lines that got glosses).
    """
    fixed = [dict(s) for s in segments]
    idxs = [i for i, s in enumerate(fixed) if _ENGLISH_WORD_RE.search(s.get("text", ""))]
    if not idxs:
        return fixed, 0
    annotated = 0
    for base in range(0, len(idxs), ANNOTATE_BATCH):
        sub_idx = idxs[base:base + ANNOTATE_BATCH]
        sub = [fixed[i] for i in sub_idx]
        try:
            parsed = _proofread_batch(
                sub, title, api_key, system=ANNOTATE_SYSTEM, extra_chars=60
            )
        except Exception:
            parsed = {}
        # None = the model call failed; for the optional gloss step that just
        # means no glosses on this batch.
        for k, text in (parsed or {}).items():
            i = sub_idx[k - 1]
            original = fixed[i].get("text", "")
            if not _only_glosses_added(original, text):
                continue
            # Keep Whisper's leading space, if any, so spacing stays consistent.
            lead = original[: len(original) - len(original.lstrip())]
            glossed = _strip_denylisted_glosses(
                text.strip().replace("(", "（").replace(")", "）")
            )
            new_text = lead + glossed
            # If every gloss was on a denylisted word, the line is unchanged
            # and doesn't count as annotated.
            if new_text != original:
                fixed[i]["text"] = new_text
                annotated += 1
        if base + ANNOTATE_BATCH < len(idxs):
            time.sleep(2)
    return fixed, annotated


_SENTENCE_END = set(".!?。！？…")
_TRAILING_QUOTE = "\"”’）】})]"


def merge_segments(segments: list[dict], max_chars: int = 220, max_gap: float = 3.0) -> list[dict]:
    """Merge Whisper segments that are continuations of the same sentence.

    Whisper splits at pauses, so a sentence like "over a trillion dollars"
    can land as "...over a trillion" in one segment and "dollars ..." in the
    next -- the sentence reads as broken, and translating segment by segment
    keeps the break (the reader hits "超过一万亿" at 06:04 and only meets
    "美元" at 06:09). Merge a segment into the previous one when the
    previous does not end with sentence-ending punctuation, the gap is
    short, and the merged text stays readable. The merged segment keeps the
    first segment's start and the last one's end. Fewer, coherent segments
    also mean fewer tokens, so /translate is faster and less likely to hit
    the Groq rate limit.
    """
    if not segments:
        return segments
    merged: list[dict] = [dict(segments[0])]
    for seg in segments[1:]:
        prev = merged[-1]
        prev_text = (prev.get("text") or "").strip()
        cur_text = (seg.get("text") or "").strip()
        if not cur_text:
            continue
        if not prev_text:
            prev.update(seg)
            continue
        stripped = prev_text.rstrip(_TRAILING_QUOTE)
        last_char = stripped[-1] if stripped else ""
        gap = float(seg.get("start", 0)) - float(prev.get("end", 0))
        # Join with a space unless both sides are CJK (Chinese needs none).
        joiner = "" if ('\u4e00' <= last_char <= '\u9fff' and '\u4e00' <= cur_text[0] <= '\u9fff') else " "
        combined = prev_text + joiner + cur_text
        if (last_char not in _SENTENCE_END
                and gap <= max_gap
                and len(combined) <= max_chars):
            prev["text"] = combined
            prev["end"] = seg.get("end", prev.get("end"))
        else:
            merged.append(dict(seg))
    return merged


def _fill_transcript_gaps(primary: list[dict], secondary: list[dict], gap_threshold: float = 4.0, tol: float = 1.0, duration: float = 0.0) -> list[dict]:
    """Fill long silence gaps in the primary transcript with secondary-model segments.

    Whisper sometimes skips whole passages -- the model just doesn't emit
    them -- and the two models skip DIFFERENT passages. Verified 2026-11-25
    on the Douyin video 挣钱的底层逻辑: large-v3 dropped the ~15s passage
    about the 90万-follower account that turbo caught, while turbo dropped
    the 放马后炮 and 运气占80% passages that large-v3 caught. So when the
    primary transcript has a long gap (> gap_threshold) between two segments,
    fill it with secondary segments that fall inside the gap. A gap is only
    filled when the secondary model actually heard speech there, so a real
    silence stays empty. The tolerance is 1.0s on purpose: the two models
    split the same speech at slightly different times, so a segment that
    holds unique content can straddle the gap edge by a fraction of a
    second. That also lets a boundary segment slip in twice, so after
    merging, adjacent segments with identical text and overlapping times
    are de-duplicated. Returns a new time-sorted list. The proofreader
    runs after this, so any mishearing in the inserted segments gets the
    same correction pass.
    """
    if not primary or not secondary:
        return primary
    primary = sorted(primary, key=lambda s: float(s.get("start", 0)))
    secondary = sorted(secondary, key=lambda s: float(s.get("start", 0)))

    def inside(lo: float, hi: float) -> list[dict]:
        return [dict(s) for s in secondary
                if float(s.get("start", 0)) >= lo - tol
                and float(s.get("end", 0)) <= hi + tol
                and (s.get("text") or "").strip()]

    merged: list[dict] = []
    first_start = float(primary[0].get("start", 0))
    if first_start > gap_threshold:
        merged.extend(inside(0.0, first_start))
    for i, seg in enumerate(primary):
        merged.append(dict(seg))
        if i + 1 < len(primary):
            gap_start = float(seg.get("end", 0))
            gap_end = float(primary[i + 1].get("start", 0))
            if gap_end - gap_start > gap_threshold:
                merged.extend(inside(gap_start, gap_end))
    # Tail gap: primary ends well before the video does (2026-12-10
    # Kuaishou 富爸爸 video: large-v3 stopped at 21.66s of 28.3s, turbo
    # heard the whole thing as ONE segment 0-27.98s, so inside() could
    # never match it). Take secondary segments overlapping the tail; when
    # one straddles the gap start, keep only the text after the part the
    # primary already has (aligned on punctuation-stripped text).
    if duration and primary:
        tail_start = float(primary[-1].get("end", 0))
        if duration - tail_start > gap_threshold:
            have = "".join((x.get("text") or "") for x in primary)
            strip = lambda t: "".join(ch for ch in t if ch.isalnum())
            have_n = strip(have)
            for seg in secondary:
                if float(seg.get("end", 0)) <= tail_start + tol:
                    continue
                text = (seg.get("text") or "").strip()
                if not text:
                    continue
                if float(seg.get("start", 0)) >= tail_start - tol:
                    merged.append(dict(seg))
                    continue
                # Straddling segment: align stripped texts, suffix is new.
                pos, matched = 0, 0
                for i, ch in enumerate(text):
                    if not ch.isalnum():
                        continue
                    if matched < len(have_n) and ch == have_n[matched]:
                        matched += 1
                        pos = i + 1
                    elif matched >= len(have_n) * 0.9:
                        break
                suffix = text[pos:].strip(" ，。；：、")
                if suffix and matched >= len(have_n) * 0.8:
                    merged.append({"start": round(tail_start, 2),
                                   "end": round(float(seg.get("end", duration)), 2),
                                   "text": suffix})
    merged.sort(key=lambda s: float(s.get("start", 0)))
    # De-duplicate: the 1.0s tolerance can re-insert a boundary segment
    # the primary already has (same speech, split at a slightly different
    # time). Drop a segment when its text matches the previous one and
    # their times overlap or touch.
    deduped: list[dict] = []
    for seg in merged:
        if deduped:
            prev = deduped[-1]
            same_text = (seg.get("text") or "").strip() == (prev.get("text") or "").strip()
            overlap = float(seg.get("start", 0)) <= float(prev.get("end", 0)) + 1.0
            if same_text and overlap and (seg.get("text") or "").strip():
                continue
        deduped.append(seg)
    return deduped


def do_transcribe(
    url: str, mode: str, api_key: str, on_stage=None, annotate: bool = False, punctuate: bool = True,
    local_file: str | None = None, local_title: str | None = None,
    keep_video_dir: Path | None = None,
) -> dict:
    """Run the whole pipeline in a worker thread. Returns the response dict.

    on_stage, when given, is called with the current stage name so a caller
    running this in the background can report real progress: parse, download,
    audio, transcribe, proofread.

    local_file: when set, the video/audio is already on disk (user upload),
    so parse/download are skipped and the job starts at the audio stage.
    local_title is the display title for an upload (its filename).

    keep_video_dir: when set, the video file is kept there after the job
    (link jobs: copied to <dir>/video.mp4; upload jobs: the uploaded file
    itself) and the result carries _video_path/_video_dir, so the manual
    (图文操作手册) feature can screenshot it later. The caller owns the
    dir and must delete it when the job expires. When None, the video is
    deleted with the temp dir, as before.
    """
    # Stage marks -> per-stage seconds, returned as "timings" and printed to
    # the log, so "where did the time go" is a fact, not a guess.
    marks: list[tuple[str, float]] = []

    def stage(name: str):
        if not marks or marks[-1][0] != name:
            marks.append((name, time.monotonic()))
        if on_stage is not None:
            try:
                on_stage(name)
            except Exception:
                pass

    def timings() -> dict:
        now = time.monotonic()
        out: dict[str, float] = {}
        for i, (name, t0) in enumerate(marks):
            t1 = marks[i + 1][1] if i + 1 < len(marks) else now
            out[name] = round(out.get(name, 0.0) + (t1 - t0), 1)
        return out

    model = MODELS.get(mode, MODELS["fast"])
    with tempfile.TemporaryDirectory(prefix="vts-") as tmp:
        tmpdir = Path(tmp)
        if local_file is not None:
            # Local upload: the file is already on disk, so there is no
            # parse/download step. The job goes straight to the audio stage.
            title = local_title or "本地上传"
            video_path = Path(local_file)
            stage("audio")
        else:
            stage("parse")
            title_box = {"title": "未命名视频"}

            def candidate_urls():
                # Lazy: the first address from either parser starts the download
                # at once; the slower parser is only waited for if needed.
                for t, u in stream_candidates(url):
                    if not title_box.get("seen"):
                        title_box["title"] = t
                        title_box["seen"] = True
                    stage("download")
                    yield u

            video_path = tmpdir / "video.mp4"
            # Tries every candidate address; if all fail, re-parses the link for
            # fresh addresses and tries those too.
            download_with_reparse(url, candidate_urls(), video_path)
            title = title_box["title"]
            stage("audio")
        duration = probe_duration(video_path)
        audio_path = extract_audio(video_path, tmpdir)
        chunks = split_audio(audio_path, duration, tmpdir)

        stage("transcribe")
        segments: list[dict] = []
        segments_fast: list[dict] = []
        detected_lang = ""
        for chunk_path, offset in chunks:
            # First chunk auto-detects the language; the rest reuse it so
            # a mixed-language video doesn't flip languages mid-way.
            if mode == "accurate":
                # Accurate mode also runs turbo and fills the gaps large-v3
                # skipped (see _fill_transcript_gaps). Turbo is the
                # secondary here: it catches passages large-v3 drops, and
                # its own mishearings get fixed by the proofreader below.
                # Fast mode stays single-model so it stays fast.
                #
                # The two models used to run one after the other; they are
                # independent Groq calls, so run them side by side instead.
                # Same models, same outputs, just concurrent -- the
                # transcription itself is unchanged, only the wall time
                # drops (a 4-minute video's transcribe step was 5.5s with
                # the two calls sequential; in parallel it is ~3s). The
                # language is detected from the large-v3 result, as before;
                # turbo gets the same language hint on later chunks.
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    fut_main = pool.submit(
                        transcribe_file, chunk_path, model, api_key,
                        language=detected_lang or None,
                    )
                    fut_fast = pool.submit(
                        transcribe_file, chunk_path, MODELS["fast"], api_key,
                        language=detected_lang or None,
                    )
                    result = fut_main.result()
                    result_fast = fut_fast.result()
                if not detected_lang:
                    detected_lang = _detect_lang_code(result)
                for seg in result.get("segments", []) or []:
                    segments.append({
                        "start": round(float(seg.get("start", 0)) + offset, 2),
                        "end": round(float(seg.get("end", 0)) + offset, 2),
                        "text": seg.get("text", ""),
                    })
                for seg in result_fast.get("segments", []) or []:
                    segments_fast.append({
                        "start": round(float(seg.get("start", 0)) + offset, 2),
                        "end": round(float(seg.get("end", 0)) + offset, 2),
                        "text": seg.get("text", ""),
                    })
            else:
                result = transcribe_file(chunk_path, model, api_key, language=detected_lang or None)
                if not detected_lang:
                    detected_lang = _detect_lang_code(result)
                for seg in result.get("segments", []) or []:
                    segments.append({
                        "start": round(float(seg.get("start", 0)) + offset, 2),
                        "end": round(float(seg.get("end", 0)) + offset, 2),
                        "text": seg.get("text", ""),
                    })
        if mode == "accurate" and segments_fast:
            segments = _fill_transcript_gaps(segments, segments_fast, duration=duration)
        # Merge Whisper's pause-splits back into whole sentences before
        # proofreading and translation, so a sentence is never cut in half
        # across two segments (e.g. "over a trillion" / "dollars").
        segments = merge_segments(segments)
        # The Chinese proofreader, the English-gloss annotator and the
        # Traditional->Simplified pass all assume a Chinese transcript.
        # On a non-Chinese video (e.g. an English documentary) they would
        # mangle the English, so skip them and return the raw transcript.
        # is_chinese: detected language is Chinese, or the transcript is
        # mostly CJK (covers a first chunk that was silent/music).
        full_text = "".join(s.get("text", "") for s in segments)
        is_chinese = (detected_lang in ("zh", "chinese")) or _cjk_ratio(full_text) > 0.3
        # Proofread: fix homophone errors from context. Never breaks the
        # transcription itself -- on failure the raw segments are returned.
        stage("proofread")
        proofread_stats = {"changed": 0, "batches": 0, "failed": 0}
        if is_chinese:
            try:
                segments, proofread_stats = proofread_segments(segments, title, api_key, punctuate)
            except Exception as e:
                # Never silently swallow this: a crash here looks exactly like
                # "nothing to fix" (stats 0/0/0) and cost a whole deploy round
                # in 2026-11-19 when a str+tuple TypeError killed proofreading.
                print(f"[proofread] crashed, returning raw segments: {type(e).__name__}: {e}", flush=True)
            # Optional: put （中文意思） after English words. Runs after proofreading
            # so misheard English has already been restored. It reuses the
            # "proofread" stage name on purpose: the page only knows the stages
            # parse/download/audio/transcribe/proofread, and an unknown name would
            # make its progress steps jump back to step 1.
            if annotate:
                try:
                    segments, annotated = annotate_segments(segments, title, api_key)
                    proofread_stats["annotated"] = annotated
                except Exception:
                    pass
            # Fixed-phrase corrections run after the LLM proofreader (and
            # after annotating, so a gloss never lands on a wrong phrase):
            # the model has missed these in real jobs, code enforces them.
            proofread_stats["fixed_phrases"] = _apply_fixed_phrases(segments)
            # Normalize everything to Simplified Chinese: Whisper (language="zh")
            # often outputs Traditional, and the proofreader doesn't rewrite lines
            # it thinks are already right, so Traditional slips through. This is
            # the final guarantee -- it runs after proofreading and annotating.
            for s in segments:
                s["text"] = _to_simplified(s.get("text", ""))
        stage_seconds = timings()
        print(f"[timing] {stage_seconds} total={sum(stage_seconds.values()):.1f}s", flush=True)
        # Keep the video for the manual feature: copy it out of the temp
        # dir before the `with` block deletes it. A failed copy is not
        # fatal to the transcription -- the manual feature is simply
        # unavailable for this job, and the caller cleans the dir.
        kept_path: str | None = None
        kept_dir: str | None = None
        if keep_video_dir is not None:
            try:
                if local_file is not None:
                    kept_path = str(video_path)
                    kept_dir = str(Path(video_path).parent)
                else:
                    keep_video_dir.mkdir(parents=True, exist_ok=True)
                    kept_path = str(keep_video_dir / "video.mp4")
                    kept_dir = str(keep_video_dir)
                    shutil.copyfile(video_path, kept_path)
            except Exception as exc:
                print(f"[keep-video] copy failed: {exc}", flush=True)
                kept_path = None
                kept_dir = None
        result = {
            "title": title,
            "duration": round(duration, 1),
            "language": detected_lang or "",
            "transcript": "".join(s["text"] for s in segments),
            "segments": segments,
            "proofread": proofread_stats,
            "timings": stage_seconds,
        }
        if kept_path is not None:
            result["_video_path"] = kept_path
            result["_video_dir"] = kept_dir
        return result


# ---------------------------------------------------------------- jobs
# Long videos take 2-4 minutes end to end (download + transcribe +
# proofread), but the platform proxy kills synchronous requests after
# ~2 minutes (HTTP 524, seen twice on a 20-minute video). So /transcribe
# only starts a background job and returns immediately; the page polls
# /jobs/{id} until the job is done. Jobs live in memory only -- a
# container that sleeps mid-job loses it, and the page must retry.

jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
JOB_TTL_SECONDS = 3600
# A finished manual lives longer than its source video: the video file
# is the disk hog (tens of MB), the manual itself is only its steps +
# screenshots (~2 MB in memory, ~1 MB of JPEGs on disk). So a manual
# job gets 24 h on the server while the source video is deleted after
# 1 h; viewing/editing/exporting the manual still works, only
# recapture (+/-2s) needs a fresh transcription. Nothing survives a
# container restart -- the browser keeps its own copy too (IndexedDB).
MANUAL_TTL_SECONDS = 86400


def _run_job(job_id: str, url: str, mode: str, api_key: str, annotate: bool = False, punctuate: bool = True) -> None:
    """Background worker: run the pipeline and store the outcome."""
    def on_stage(name: str):
        with jobs_lock:
            job = jobs.get(job_id)
            if job is not None:
                job["stage"] = name

    try:
        job_dir = Path(tempfile.mkdtemp(prefix="vts-job-"))
        try:
            result = do_transcribe(url, mode, api_key, on_stage=on_stage, annotate=annotate, punctuate=punctuate,
                                   keep_video_dir=job_dir)
        except Exception:
            # Transcription failed: nothing to keep, drop the dir.
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        with jobs_lock:
            jobs[job_id] = {"status": "done", "stage": "done", **result}
        if "_video_path" not in result:
            # Video copy failed: the dir only holds a partial download.
            shutil.rmtree(job_dir, ignore_errors=True)
    except PipelineError as exc:
        with jobs_lock:
            jobs[job_id] = {
                "status": "error", "stage": "error",
                "error": exc.message, "step": exc.step,
            }
    except Exception as exc:  # pragma: no cover - safety net
        with jobs_lock:
            jobs[job_id] = {
                "status": "error", "stage": "error",
                "error": f"服务器内部出错: {exc}", "step": "server",
            }


def _run_file_job(job_id: str, file_path: str, filename: str, mode: str, api_key: str,
                  annotate: bool = False, punctuate: bool = True) -> None:
    """Background worker for an uploaded file. Same pipeline as a link,
    minus parse/download. Deletes the uploaded file when the job ends,
    success or failure, so uploads don't fill the container disk."""
    def on_stage(name: str):
        with jobs_lock:
            job = jobs.get(job_id)
            if job is not None:
                job["stage"] = name

    try:
        title = Path(filename).stem or "本地上传"
        result = do_transcribe(
            "", mode, api_key, on_stage=on_stage,
            annotate=annotate, punctuate=punctuate,
            local_file=file_path, local_title=title,
            keep_video_dir=Path(file_path).parent,
        )
        with jobs_lock:
            jobs[job_id] = {"status": "done", "stage": "done", **result}
    except PipelineError as exc:
        with jobs_lock:
            jobs[job_id] = {
                "status": "error", "stage": "error",
                "error": exc.message, "step": exc.step,
            }
    except Exception as exc:  # pragma: no cover - safety net
        with jobs_lock:
            jobs[job_id] = {
                "status": "error", "stage": "error",
                "error": f"服务器内部出错: {exc}", "step": "server",
            }
    finally:
        # Delete the upload only when the job did NOT keep it: on success
        # the video stays in its dir (with _video_path recorded) so the
        # manual feature can screenshot it; _cleanup_jobs removes the dir
        # when the job expires. On failure there is nothing to keep.
        keep = False
        with jobs_lock:
            job = jobs.get(job_id)
            keep = bool(job and job.get("_video_path"))
        if not keep:
            try:
                parent = Path(file_path).parent
                Path(file_path).unlink(missing_ok=True)
                parent.rmdir()
            except Exception:
                pass


def _cleanup_jobs() -> None:
    now = time.time()
    with jobs_lock:
        def _ttl(job: dict) -> float:
            # Manual jobs (they carry _source_job_id) live 24 h; a plain
            # transcription job and its video live 1 h.
            return MANUAL_TTL_SECONDS if job.get("_source_job_id") else JOB_TTL_SECONDS
        stale = [
            jid for jid, job in jobs.items()
            if now - job.get("created_at", now) > _ttl(job)
        ]
        # A stale transcription job loses only its video file: its dir
        # (with the screenshots) survives while a live manual job still
        # references it, so the manual keeps working after the video is
        # gone. Recapture is the only thing that needs the video back.
        for jid in stale:
            job = jobs[jid]
            if not job.get("_source_job_id"):
                vp = job.get("_video_path")
                if vp:
                    try:
                        Path(vp).unlink(missing_ok=True)
                    except Exception:
                        pass
        # A dir is deleted only when no live job references it any more.
        live_dirs = {
            jobs[j].get("_video_dir") for j in jobs if j not in stale
        }
        dirs = set()
        for jid in stale:
            d = jobs[jid].get("_video_dir")
            if d and d not in live_dirs:
                dirs.add(d)
            del jobs[jid]
    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------- routes

@app.get("/health")
async def health():
    return {"ok": True}


@app.post("/transcribe")
async def transcribe(request: Request):
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "请求不是有效的 JSON", "step": "input"},
        )
    url = (body.get("url") or "").strip()
    mode = (body.get("mode") or "fast").strip().lower()
    if not url:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "请先粘贴视频链接", "step": "input"},
        )
    if not (url.startswith("http://") or url.startswith("https://")):
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "链接不对，要以 http 开头", "step": "input"},
        )
    if mode not in MODELS:
        mode = "fast"
    # Optional switch from the page: add （中文意思） after English words.
    # Absent or anything else means off, so older pages behave as before.
    annotate = body.get("annotate") in (True, 1, "1", "true", "True")
    # Punctuation switch from the page (自动加标点). Absent means ON: the
    # switch defaults on in the page, and older pages never sent the field.
    punct_raw = body.get("punctuate", True)
    punctuate = punct_raw in (True, 1, "1", "true", "True")

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return JSONResponse(
            status_code=500,
            content={
                "ok": False,
                "error": "服务器没有设置 GROQ_API_KEY，请在部署平台的环境变量里添加后再试",
                "step": "config",
            },
        )

    _cleanup_jobs()
    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        jobs[job_id] = {
            "status": "processing", "stage": "parse",
            "created_at": time.time(),
        }
    thread = threading.Thread(
        target=_run_job, args=(job_id, url, mode, api_key, annotate, punctuate), daemon=True
    )
    thread.start()
    return JSONResponse(
        status_code=202,
        content={"job_id": job_id, "status": "processing"},
    )


# Uploads: a phone video can be big, but the container disk is not.
MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500MB


@app.post("/transcribe-file")
async def transcribe_file_upload(
    file: UploadFile = File(...),
    mode: str = Form("fast"),
    annotate: str = Form("false"),
    punctuate: str = Form("true"),
):
    """Transcribe a file the user uploaded from their device.

    Same pipeline as /transcribe, minus link parsing and downloading: the
    file is already here. This is the fallback for when a platform's link
    parser breaks -- save the video locally and upload it instead.
    """
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return JSONResponse(
            status_code=500,
            content={
                "ok": False,
                "error": "服务器没有设置 GROQ_API_KEY，请在部署平台的环境变量里添加后再试",
                "step": "config",
            },
        )
    if file is None or not file.filename:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "没有收到文件，请重新选择", "step": "input"},
        )
    mode = (mode or "fast").strip().lower()
    if mode not in MODELS:
        mode = "fast"
    annotate_flag = str(annotate).strip().lower() in ("1", "true", "on")
    punctuate_flag = str(punctuate).strip().lower() not in ("0", "false", "off", "")

    # Save the upload to a per-job temp dir, streaming in 1MB chunks so a
    # big phone video doesn't sit whole in memory. Enforce the size cap
    # while writing so an oversized upload fails fast.
    job_dir = Path(tempfile.mkdtemp(prefix="vts-upload-"))
    safe_name = Path(file.filename).name or "upload.bin"
    dest = job_dir / safe_name
    size = 0
    try:
        with open(dest, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise ValueError("文件超过 500MB 上限")
                out.write(chunk)
    except ValueError as exc:
        try:
            dest.unlink(missing_ok=True)
            job_dir.rmdir()
        except Exception:
            pass
        return JSONResponse(
            status_code=413,
            content={"ok": False, "error": f"{exc}，请传小一点的文件或剪短再传", "step": "input"},
        )
    except Exception as exc:
        try:
            dest.unlink(missing_ok=True)
            job_dir.rmdir()
        except Exception:
            pass
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": f"文件保存失败: {exc}", "step": "upload"},
        )
    finally:
        try:
            await file.close()
        except Exception:
            pass
    if size == 0:
        try:
            dest.unlink(missing_ok=True)
            job_dir.rmdir()
        except Exception:
            pass
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "文件是空的，请重新选择", "step": "input"},
        )

    _cleanup_jobs()
    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        jobs[job_id] = {
            "status": "processing", "stage": "audio",
            "created_at": time.time(),
        }
    thread = threading.Thread(
        target=_run_file_job,
        args=(job_id, str(dest), safe_name, mode, api_key, annotate_flag, punctuate_flag),
        daemon=True,
    )
    thread.start()
    return JSONResponse(
        status_code=202,
        content={"job_id": job_id, "status": "processing"},
    )


@app.get("/jobs/{job_id}")
async def job_status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        return JSONResponse(
            status_code=404,
            content={
                "status": "error",
                "error": "任务不存在或已过期，请重新提交",
                "step": "input",
            },
        )
    with jobs_lock:
        snapshot = {
            k: v for k, v in jobs[job_id].items()
            if not k.startswith("_")  # _video_path/_video_dir are server-side only
        }
    snapshot.pop("created_at", None)
    return JSONResponse(status_code=200, content=snapshot)


# ---------------------------------------------------------------- manual: 图文操作手册
# One-click tutorial manual from a finished transcription job.
#
# The video only lives on disk while its source job is alive (1h TTL):
# do_transcribe keeps it in the job dir, _cleanup_jobs deletes the dir
# with the job. So every manual call first checks the video is still
# there and answers 410 ("视频已过期清理") when it is not.
# Screenshots live in <job dir>/shots/ and are returned as Base64 data
# URIs inside the manual job (never as bare URLs: the container restarts
# and the URL dies with it). Export reads the same files from disk by
# step number -- the frontend never sends a server path.

MANUAL_MAX_STEPS = 18
MANUAL_SHOT_WIDTH = 1000
MANUAL_FONT_PATH = Path(__file__).resolve().parent / "fonts" / "NotoSansSC-VF.ttf"
MANUAL_STEPS_SYSTEM = (
    "你是一位教程拆解助手。用户给你一段视频教程的字幕，每行前面是该段的开始时间（秒）。"
    "请把教程拆成一份能照着做完的操作手册：每一个独立操作、每一个分支情况、"
    "每一个前置条件和每一条警告都要有自己的步骤，不要合并不同的情况，"
    "不要因为步数多就省略；只过滤开场白、寒暄、广告、重复和感想。"
    "只返回一个 JSON 数组，不要任何解释、不要 markdown 代码块："
    "[{\"step\": 1, \"title\": \"官网下载\", \"timestamp\": 12.0, \"pos\": 0.5, "
    "\"desc\": \"打开 openai.com，点右上角“产品”选 Codex，再点“下载”，按你的系统（Windows 或 Mac）下对应版本。"
    "装好后先启动一次，看到登录界面说明安装成功；如果官网打不开，就用电脑自带的微软商店，搜 ChatGPT 安装，效果一样。\"}]。"
    "规则：最多 18 步，宁可多拆也不要漏；timestamp 必须是下面字幕里某一段的 start 值，不要编造；"
    "pos 是这个步骤在它所在那段字幕文字里的相对位置：0 表示这段开头就提到，1 表示这段结尾才提到，"
    "按步骤在文字里出现的位置估算（比如提到在段落文字一半处就填 0.5）；"
    "注意：说话人经常先说、后演示，画面上的操作往往比提到它晚几秒到二十秒，"
    "所以 pos 要按操作实际在段落里出现的位置估，不要一律填 0；"
    "步骤按时间顺序；title 不超过 12 个字；"
    "desc 每步写 3 到 4 句话、90 到 180 个字，把四件事写全：从哪里进（网址域名或完整菜单路径）、"
    "具体点什么/输什么（按钮、菜单、命令写界面上的原字，输入内容写原句）、"
    "什么情况下走这一步（分支条件）、做完怎么确认或有什么警告（不可撤销、封号、额度等）。"
    "不要只写一两句摘要，不要只写“官网”“会员页面”“账号页面”“设置”“商店”这种笼统词；"
    "凡是涉及网站、下载、账号、会员、插件的步骤，desc 第一句必须写出能直接打开的域名或完整网址，"
    "比如 Antigravity 写 antigravity.google、Gemini 写 gemini.google.com、Claude 写 claude.com、"
    "Google One 写 one.google.com、Google 账号写 myaccount.google.com、GitHub 写 github.com；"
    "遇到其他知名产品的官网，自己想想它的官方域名写出来；"
    "只有确定是官方域名才写，不确定的就写产品名加完整菜单路径，千万不要编造网址；"
    "网址只写两种：字幕里明确出现过的，或者所指产品众所周知的官方域名。"
    "如果给了画面文字（OCR），用它补字幕没说出口的产品名、插件名、命令和网址，"
    "比如字幕只说“这个开源插件”而画面上写了插件名，就把插件名写进 desc；"
    "OCR 可能有错字，只采用读得通的英文名和网址，乱码忽略。"
)


def _groq_chat(system: str, user: str, api_key: str, max_tokens: int = 4096) -> str | None:
    """One chat completion, with the same 429 retry + token-budget pacing
    as _proofread_batch. Returns the message content, or None on failure.

    The estimate is capped at 7500: _wait_for_chat_budget loops forever
    (and then crashes on an empty log) when the estimate alone exceeds
    the 7900 limit, and a 429 retry is the backstop for a bad estimate.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": CHROME_UA,
        "Content-Type": "application/json",
    }
    est = min(int((len(system) + len(user)) / 1.5) + 1200, 7500)
    for attempt in range(4):
        _wait_for_chat_budget(est)
        try:
            resp = httpx.post(
                GROQ_CHAT_URL,
                headers=headers,
                json={
                    "model": PROOFREAD_MODEL,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "temperature": 0,
                    "max_tokens": max_tokens,
                },
                timeout=httpx.Timeout(120.0, connect=10.0),
            )
        except Exception:
            return None
        if resp.status_code == 429:
            wait = 65
            try:
                retry_after = int(resp.headers.get("retry-after", "0"))
                if 0 < retry_after <= 120:
                    wait = retry_after
            except ValueError:
                pass
            if attempt < 3:
                time.sleep(wait)
                continue
            return None
        if resp.status_code != 200:
            return None
        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except Exception:
            return None
        try:
            spent = int(data.get("usage", {}).get("total_tokens") or 0)
        except Exception:
            spent = 0
        with _CHAT_TOKEN_LOCK:
            _CHAT_TOKEN_LOG.append((time.monotonic(), spent or est))
        return content
    return None


def _strip_json_fences(text: str) -> str:
    """Drop a ```json ... ``` wrapper (and stray backticks) from model output."""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    if m:
        return m.group(1).strip()
    return text.strip("`").strip()


def _split_segments(segments: list[dict]) -> list[dict]:
    """Split long transcript segments into sentences with interpolated
    start times, so the step model gets finer time anchors.

    Whisper merges minutes of narration into a handful of 25-35s
    segments; a step anchored to such a segment can land 20s away from
    its on-screen demo (measured 2026-12-05 on the Codex tutorial).
    Narration runs roughly linearly inside a segment, so a sentence's
    start is estimated by its character offset within the segment.
    Segments without sentence punctuation pass through unchanged.
    """
    out = []
    for s in segments:
        text = str(s.get("text", "")).strip()
        start = float(s.get("start", 0))
        end = float(s.get("end", start))
        parts, buf = [], ""
        for ch in text:
            buf += ch
            if ch in "。！？；":
                parts.append(buf)
                buf = ""
        if buf.strip():
            parts.append(buf)
        if len(parts) <= 1:
            out.append({"start": round(start, 1), "text": text})
            continue
        total = sum(len(p) for p in parts) or 1
        used = 0
        for p in parts:
            out.append({"start": round(start + (used / total) * (end - start), 1),
                        "text": p.strip()})
            used += len(p)
    return out


def _concrete_domains(text: str) -> str:
    """Replace a bare 'X官网' / 'X页面' in step text with the verified
    official domain (2026-12-05: the user raised the OpenAI case -- a
    step that only says 'OpenAI官网' does not tell the reader where to
    go; 2026-12-07: an Antigravity manual had no URLs at all, only
    'Anti-Gravity 官网' and '谷歌会员页面'). The domains below are all
    verified, not guessed -- openai.com is OpenAI's official site;
    ccswitch.io is CC Switch's only official website per its README;
    meta.com is Meta Platforms' official site (the pattern only matches
    a bare 'Meta官网', never 'Meta AI官网', which is meta.ai);
    antigravity.google is Google Antigravity's official site/download;
    gemini.google.com is the Gemini web app; one.google.com is Google
    One membership; myaccount.google.com is the Google Account page;
    policies.google.com/terms and .../country-association-form are
    Google's terms page and region-change form; github.com is GitHub.
    Any other wording is left exactly as the model wrote it -- in
    particular an unknown product's '官网' is never mapped to an
    invented domain. The prompt also asks the model to reason out
    official domains itself; this is only a backstop for verified cases.
    """
    import re
    out = (text or "").strip()
    if not out:
        return out
    # (pattern, replacement, domain that must not already be present)
    for pattern, replacement, domain in (
        (r"openai\s*官网", "openai.com", "openai.com"),
        (r"cc\s*switch\s*官网", "ccswitch.io", "ccswitch.io"),
        (r"(?<!ai\s)meta\s*官网", "meta.com", "meta.com"),
        (r"(?:anti-?gravity|反重力)\s*官网", "antigravity.google", "antigravity.google"),
        (r"gemini\s*官网", "gemini.google.com", "gemini.google.com"),
        (r"(?:谷歌|google\s*one)\s*会员页面", "one.google.com", "one.google.com"),
        (r"google\s*one\s*页面", "one.google.com", "one.google.com"),
        (r"(?:谷歌|google)\s*账号页面", "myaccount.google.com", "myaccount.google.com"),
        (r"更改关联地区[”\"']?的?申请表",
         "policies.google.com/country-association-form（更改关联地区申请表）",
         "country-association-form"),
        (r"服务条款页面", "policies.google.com/terms（服务条款页面）",
         "policies.google.com/terms"),
        (r"github\s*官网", "github.com", "github.com"),
        # OCR/model garble of the SMS plugin name seen live 2026-12-07.
        (r"google-ar-sms-helper", "google-qr-sms-helper",
         "google-qr-sms-helper"),
    ):
        if domain not in out.lower():
            out = re.sub(pattern, replacement, out, flags=re.IGNORECASE)
    return out


def _parse_steps(content: str, duration: float, segments: list[dict]) -> list[dict] | None:
    """Parse the model's JSON array into validated steps, or None if unusable.

    Timestamps are interpolated inside their segment, not snapped to the
    segment start: the model returns `pos` (0-1, where in the segment's
    text the step is described) and ts = seg_start + pos * seg_len.
    This matters because the on-screen demo lags the narration by 10-20s
    in tutorial videos (measured 2026-12-05 on the Codex tutorial: step
    timestamps taken from segment starts showed the previous step's
    screen). Items without a valid `pos` fall back to the old behaviour
    (snap to the nearest segment start). Out-of-range values are clamped,
    steps closer than 3s are spread apart (two steps must not share one
    frame), then steps are re-sorted by time and renumbered 1..n. An
    empty list is a valid result (the video simply has no real steps);
    None means the model output could not be parsed at all.
    """
    try:
        data = json.loads(_strip_json_fences(content))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    starts = sorted(
        float(s.get("start", 0)) for s in segments
        if isinstance(s.get("start"), (int, float))
    )
    steps = []
    for item in data:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        desc = str(item.get("desc", "")).strip()
        if not title or not desc:
            continue
        try:
            ts = float(item.get("timestamp"))
        except (TypeError, ValueError):
            continue
        ts = max(0.0, min(duration, ts))
        pos = item.get("pos")
        try:
            pos = float(pos) if pos is not None else None
        except (TypeError, ValueError):
            pos = None
        if pos is not None and starts:
            pos = max(0.0, min(1.0, pos))
            # Segment containing ts: largest start <= ts.
            seg_idx = max(i for i, s in enumerate(starts) if s <= ts) if any(s <= ts for s in starts) else 0
            seg_start = starts[seg_idx]
            seg_end = starts[seg_idx + 1] if seg_idx + 1 < len(starts) else duration
            ts = seg_start + pos * max(0.0, seg_end - seg_start)
            ts = max(0.0, min(duration, ts))
        elif starts:
            ts = min(starts, key=lambda s: abs(s - ts))
        steps.append({
            "step": 0,  # renumbered below
            "title": title[:24],
            "timestamp": round(ts, 1),
            "desc": _concrete_domains(desc),
        })
    steps.sort(key=lambda s: s["timestamp"])
    # Two steps must not share one frame: spread steps closer than 3s.
    for i in range(1, len(steps)):
        if steps[i]["timestamp"] - steps[i - 1]["timestamp"] < 3.0:
            steps[i]["timestamp"] = round(min(duration, steps[i - 1]["timestamp"] + 3.0), 1)
    steps.sort(key=lambda s: s["timestamp"])
    steps = steps[:MANUAL_MAX_STEPS]
    for i, st in enumerate(steps, 1):
        st["step"] = i
    return steps


def _manual_quality_issues(steps: list[dict], duration: float) -> list[str]:
    """Spot the failure modes the user reported on 2026-12-07: a manual
    that abbreviates every step into one or two summary sentences, omits
    branches, and never writes a URL. Returns human-readable issues for
    a one-shot rewrite request; [] means the manual is acceptable.
    """
    issues = []
    if duration >= 240 and 0 < len(steps) < 10:
        issues.append(f"只有 {len(steps)} 步，长教程的分支和警告被省略了")
    brief = [s["step"] for s in steps if len(s.get("desc", "")) < 75]
    if brief:
        issues.append(f"第 {brief} 步说明太简略（不足 75 字）")
    vague = [
        s["step"] for s in steps
        if re.search(r"官网|会员页面|账号页面|下载页面", s.get("desc", ""))
        and not re.search(r"[a-z0-9-]+\.[a-z]{2,}", s.get("desc", ""), re.I)
    ]
    if vague:
        issues.append(f"第 {vague} 步只写了官网/页面、没写域名网址")
    return issues


def _extract_steps(segments: list[dict], title: str, duration: float, api_key: str,
                   screen_text: str = "") -> list[dict] | None:
    """Ask the chat model to pull concrete operation steps out of the transcript.

    Returns the validated step list (possibly [] when the video has no real
    steps) or None when the model never returned usable JSON. Reuses the
    proofreader's model, budget pacing and 429 retries via _groq_chat.
    """
    # Split long segments into sentences so the model anchors each step
    # to a ~5s window instead of a 30s one (see _split_segments).
    fine_segments = _split_segments(segments)
    lines = "\n".join(
        f"[{float(s.get('start', 0)):.1f}] {s.get('text', '')}" for s in fine_segments
    )
    if len(lines) > 15000:
        # Very long video: keep the head of the transcript so the request
        # stays inside the free-tier token window. Steps past the cut are
        # lost, but the call itself stays reliable.
        lines = lines[:15000]
    user = f"视频标题：{title}\n视频时长：{duration:.0f} 秒\n字幕：\n{lines}"
    if screen_text:
        user += f"\n画面文字（OCR）：\n{screen_text}"
    best = None
    for attempt in range(2):
        content = _groq_chat(MANUAL_STEPS_SYSTEM, user, api_key, max_tokens=6144)
        if content is None:
            continue
        steps = _parse_steps(content, duration, fine_segments)
        if steps is None:
            continue
        if best is None:
            best = steps
        issues = _manual_quality_issues(steps, duration)
        if not issues:
            return steps
        if attempt == 0:
            # One rewrite pass naming the exact defects (too brief, no
            # URLs, branches omitted) instead of silently shipping the
            # abbreviated manual the user complained about.
            user += (
                "\n\n上一版不合格：" + "；".join(issues) + "。"
                "请重新输出完整 JSON：每个分支和警告单独成步，"
                "每步 desc 写 3 到 4 句话、90 到 180 个字，"
                "涉及网站/下载/账号/会员/插件的步骤第一句写域名网址。"
            )
            continue
        # Second attempt still imperfect: keep whichever version has
        # more steps (more complete), never lose a usable manual.
        if len(steps) > len(best):
            best = steps
    return best


def _capture_frame(video_path: str, ts: float, out_path: Path, width: int = MANUAL_SHOT_WIDTH) -> None:
    """Grab one frame at ts seconds, scaled to `width` px wide.

    Accurate seek: fast-seek to 3s before the target (keyframe), then
    decode exactly 3s. A plain -ss before -i lands on a keyframe and can
    be seconds off the moment the narrator actually clicks.
    """
    ts = max(0.0, float(ts))
    if ts >= 3:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{ts - 3:.3f}", "-i", str(video_path),
            "-ss", "3", "-frames:v", "1",
            "-vf", f"scale={width}:-1", "-q:v", "3", str(out_path),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(video_path), "-ss", f"{ts:.3f}",
            "-frames:v", "1",
            "-vf", f"scale={width}:-1", "-q:v", "3", str(out_path),
        ]
    _run(cmd, "manual", "截取画面")


def _ocr_screen_text(video_path: str, duration: float,
                     segments: list[dict] | None = None) -> str:
    """OCR sampled frames for on-screen English names/URLs.

    Tutorial narration often says "这个开源插件" while the plugin name
    only appears on screen (2026-12-07: Google QR SMS Helper), so a
    transcript-only manual cannot name it and the user called the
    manual incomplete. Sampling every frame is too slow on the free
    server (tesseract ~1s/frame at 800px; 60 frames took minutes on a
    1.5-CPU box), so sample sparsely (every ~30s) plus densely (every
    5s) inside segments whose narration points at something unnamed
    on screen ("这个插件", "开源项目", "列到屏幕上"...). Cap 28 frames,
    OCR English only (names/commands/URLs are English), two frames at
    a time with fast seek (exact frame does not matter here), keep
    readable Latin lines, dedupe. Any failure (no tesseract in the
    image, unreadable frame) just yields less text -- the manual still
    generates from the transcript alone.
    """
    if not shutil.which("tesseract") or duration <= 0:
        return ""
    targeted = []
    for seg in segments or []:
        if re.search(r"这个插件|开源插件|开源项目|屏幕上|这个工具",
                     seg.get("text", "")):
            start = float(seg.get("start", 0))
            end = float(seg.get("end", start))
            t = start + 2.5
            while t < end:
                targeted.append(t)
                t += 5.0
    sparse = []
    interval = max(30.0, duration / 16)
    t = interval / 2
    while t < duration:
        sparse.append(t)
        t += interval
    times = []
    for t in targeted + sparse:
        if all(abs(t - kept) >= 4.0 for kept in times):
            times.append(t)
        if len(times) >= 28:
            break
    times.sort()

    def ocr_one(args):
        idx, ts, tmp = args
        frame = Path(tmp) / f"frame-{idx}.jpg"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", f"{ts:.1f}",
                 "-i", str(video_path), "-frames:v", "1",
                 "-vf", "scale=800:-1", "-q:v", "4", str(frame)],
                capture_output=True, timeout=30,
            )
            proc = subprocess.run(
                ["tesseract", str(frame), "stdout", "-l", "eng"],
                capture_output=True, text=True, timeout=30,
                # One thread each: two multithreaded tesseracts on a
                # 1.5-CPU free box thrash and take minutes per frame.
                env={**os.environ, "OMP_THREAD_LIMIT": "1"},
            )
            return ts, proc.stdout or ""
        except Exception:
            return ts, ""

    try:
        from concurrent.futures import ThreadPoolExecutor
        with tempfile.TemporaryDirectory(prefix="vts-ocr-") as tmp:
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(ocr_one,
                                        [(i, ts, tmp) for i, ts in enumerate(times)]))
    except Exception:
        return ""
    seen: set[str] = set()
    blocks = []
    for ts, text in sorted(results):
        lines = []
        for line in text.splitlines():
            line = " ".join(line.split())
            if len(line) < 4 or not re.search(r"[A-Za-z]{3,}", line):
                continue
            if line in seen:
                continue
            seen.add(line)
            lines.append(line)
        if lines:
            blocks.append(f"[{ts:.0f}s] " + " | ".join(lines)[:300])
    return "\n".join(blocks)[:6000]


def _run_manual_job(manual_id: str, source_id: str, api_key: str) -> None:
    """Background worker: extract steps, then screenshot each one."""
    def on_stage(name: str):
        with jobs_lock:
            job = jobs.get(manual_id)
            if job is not None:
                job["stage"] = name

    try:
        with jobs_lock:
            src = jobs.get(source_id)
        if src is None or src.get("status") != "done":
            raise PipelineError("manual", "原视频任务不存在或已过期")
        video_path = src.get("_video_path") or ""
        video_dir = src.get("_video_dir") or ""
        if not video_path or not Path(video_path).exists():
            raise PipelineError("manual", "视频已过期清理，请重新转写")
        segments = src.get("segments") or []
        duration = float(src.get("duration") or 0)
        title = src.get("title") or ""
        on_stage("extract")
        screen_text = _ocr_screen_text(video_path, duration, segments)
        steps = _extract_steps(segments, title, duration, api_key,
                               screen_text=screen_text)
        if steps is None:
            raise PipelineError("manual", "提炼步骤失败（大模型没返回可用结果），请重试")
        on_stage("shots")
        shots_dir = Path(video_dir) / "shots"
        shots_dir.mkdir(parents=True, exist_ok=True)
        for st in steps:
            out = shots_dir / f"step-{st['step']}.jpg"
            try:
                _capture_frame(video_path, float(st["timestamp"]), out)
                st["image"] = "data:image/jpeg;base64," + base64.b64encode(out.read_bytes()).decode()
            except Exception as exc:
                print(f"[manual] shot step {st['step']} failed: {exc}", flush=True)
                st["image"] = ""
        with jobs_lock:
            job = jobs.get(manual_id)
            if job is not None:
                job.update({
                    "status": "done", "stage": "done",
                    "title": title, "duration": duration, "steps": steps,
                })
    except PipelineError as exc:
        with jobs_lock:
            job = jobs.get(manual_id)
            if job is not None:
                job.update({
                    "status": "error", "stage": "error",
                    "error": exc.message, "step": exc.step,
                })
    except Exception as exc:
        with jobs_lock:
            job = jobs.get(manual_id)
            if job is not None:
                job.update({
                    "status": "error", "stage": "error",
                    "error": f"服务器内部出错: {exc}", "step": "manual",
                })


@app.post("/manual/generate")
async def manual_generate(request: Request):
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "请求不是有效的 JSON", "step": "input"},
        )
    job_id = (body.get("job_id") or "").strip()
    api_key = os.environ.get("GROQ" + "_API_KEY", "")
    if not api_key:
        return JSONResponse(
            status_code=500,
            content={
                "ok": False,
                "error": "服务器没有设置 GROQ_API_KEY，请在部署平台的环境变量里添加后再试",
                "step": "config",
            },
        )
    _cleanup_jobs()
    with jobs_lock:
        src = jobs.get(job_id)
    if src is None:
        return JSONResponse(
            status_code=404,
            content={"ok": False, "error": "原视频任务不存在或已过期", "step": "input"},
        )
    if src.get("status") != "done":
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "原视频还没转完，等转写完成再生成手册", "step": "input"},
        )
    video_path = src.get("_video_path") or ""
    if not video_path or not Path(video_path).exists():
        return JSONResponse(
            status_code=410,
            content={"ok": False, "error": "视频已过期清理，请重新转写或重新上传后再生成手册", "step": "manual"},
        )
    manual_id = "m" + uuid.uuid4().hex[:11]
    with jobs_lock:
        jobs[manual_id] = {
            "status": "processing", "stage": "extract",
            "created_at": time.time(),
            "_source_job_id": job_id,
            "_video_path": video_path,
            "_video_dir": src.get("_video_dir", ""),
        }
        # Generating a manual means the user is actively using this video:
        # give the source job a fresh hour so it can't expire mid-edit.
        jobs[job_id]["created_at"] = time.time()
    thread = threading.Thread(
        target=_run_manual_job, args=(manual_id, job_id, api_key), daemon=True
    )
    thread.start()
    return JSONResponse(
        status_code=202,
        content={"manual_job_id": manual_id, "status": "processing"},
    )


@app.post("/manual/recapture")
async def manual_recapture(request: Request):
    """Re-shoot one step's frame at a new timestamp (the +/-2s nudge)."""
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "请求不是有效的 JSON", "step": "input"},
        )
    manual_id = (body.get("manual_job_id") or "").strip()
    try:
        step_no = int(body.get("step"))
        ts = float(body.get("timestamp"))
    except (TypeError, ValueError):
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "step 和 timestamp 不对", "step": "input"},
        )
    _cleanup_jobs()
    with jobs_lock:
        job = jobs.get(manual_id)
    if job is None:
        return JSONResponse(
            status_code=404,
            content={"ok": False, "error": "手册任务不存在或已过期", "step": "input"},
        )
    if job.get("status") != "done":
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "手册还没生成完", "step": "input"},
        )
    steps = job.get("steps") or []
    idx = next((i for i, s in enumerate(steps) if s.get("step") == step_no), None)
    if idx is None:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "找不到这一步", "step": "input"},
        )
    duration = float(job.get("duration") or 0)
    if not 0 <= ts <= duration:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "时间点超出视频时长", "step": "input"},
        )
    video_path = job.get("_video_path") or ""
    if not video_path or not Path(video_path).exists():
        return JSONResponse(
            status_code=410,
            content={"ok": False, "error": "视频已过期清理，请重新转写后再生成手册", "step": "manual"},
        )
    shots_dir = Path(job.get("_video_dir") or "") / "shots"
    out = shots_dir / f"step-{step_no}.jpg"
    try:
        _capture_frame(video_path, ts, out)
        image = "data:image/jpeg;base64," + base64.b64encode(out.read_bytes()).decode()
    except PipelineError as exc:
        return JSONResponse(
            status_code=502,
            content={"ok": False, "error": exc.message, "step": exc.step},
        )
    with jobs_lock:
        job = jobs.get(manual_id)
        if job is None:
            return JSONResponse(
                status_code=410,
                content={"ok": False, "error": "手册任务已过期", "step": "manual"},
            )
        job["steps"][idx]["timestamp"] = round(ts, 1)
        job["steps"][idx]["image"] = image
        # Using the manual keeps it alive: fresh 24 h for the manual
        # itself (the source video's own 1 h clock is untouched).
        job["created_at"] = time.time()
        src_id = job.get("_source_job_id")
        if src_id and src_id in jobs:
            jobs[src_id]["created_at"] = time.time()
    return JSONResponse(
        status_code=200,
        content={"ok": True, "step": step_no, "timestamp": round(ts, 1), "image": image},
    )


def _build_manual_pdf(title: str, steps: list[dict], shots_dir: Path) -> bytes:
    """Build the manual as a real PDF (ReportLab + bundled CJK font).

    ReportLab is pure Python: WeasyPrint needs system libs and Puppeteer
    needs Chromium, neither of which fits the free container. The font
    file ships in the repo (fonts/NotoSansSC-VF.ttf) because the server
    has no system Chinese fonts at all.
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        Image as RLImage, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
    )
    from xml.sax.saxutils import escape as _xml_escape

    if not MANUAL_FONT_PATH.exists():
        raise PipelineError("manual", "服务器缺少中文字体文件，PDF 导出暂不可用")
    if "NotoSansSC" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("NotoSansSC", str(MANUAL_FONT_PATH)))
    title_style = ParagraphStyle("ManualTitle", fontName="NotoSansSC", fontSize=18, leading=24, spaceAfter=12)
    h_style = ParagraphStyle("ManualH", fontName="NotoSansSC", fontSize=13, leading=18, spaceBefore=10, spaceAfter=6)
    body_style = ParagraphStyle("ManualBody", fontName="NotoSansSC", fontSize=11, leading=16, spaceAfter=6)
    max_w = A4[0] - 144  # 72pt margins each side
    story = [Paragraph(_xml_escape(title), title_style)]
    for st in steps:
        block = [Paragraph(
            _xml_escape(f"步骤 {st['step']}：{st['title']}"), h_style,
        )]
        img_path = shots_dir / f"step-{st['step']}.jpg"
        if img_path.exists():
            from PIL import Image as PILImage
            with PILImage.open(img_path) as im:
                iw, ih = im.size
            scale = min(1.0, max_w / iw)
            block.append(RLImage(str(img_path), width=iw * scale, height=ih * scale))
            block.append(Spacer(1, 6))
        if st.get("desc"):
            block.append(Paragraph(_xml_escape(st["desc"]), body_style))
        story.append(KeepTogether(block))
    buf = io.BytesIO()

    def _hf(canvas, doc):
        canvas.saveState()
        canvas.setFont("NotoSansSC", 9)
        canvas.setFillGray(0.5)
        canvas.drawString(72, A4[1] - 40, title)
        canvas.drawRightString(A4[0] - 72, A4[1] - 40, "图文操作手册")
        canvas.drawCentredString(A4[0] / 2, 36, f"第 {canvas.getPageNumber()} 页")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=72, rightMargin=72, topMargin=56, bottomMargin=56,
        title=title, author="视频转字幕",
    )
    doc.build(story, onFirstPage=_hf, onLaterPages=_hf)
    return buf.getvalue()


def _build_manual_docx(title: str, steps: list[dict], shots_dir: Path) -> bytes:
    """Build the manual as an editable .docx (python-docx, pure Python)."""
    from docx import Document
    from docx.shared import Inches

    doc = Document()
    doc.add_heading(title, level=0)
    for st in steps:
        doc.add_heading(f"步骤 {st['step']}：{st['title']}", level=1)
        img_path = shots_dir / f"step-{st['step']}.jpg"
        if img_path.exists():
            doc.add_picture(str(img_path), width=Inches(6))
        if st.get("desc"):
            doc.add_paragraph(st["desc"])
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@app.post("/manual/export")
async def manual_export(request: Request):
    """Export the user-edited steps as a PDF or .docx file download.

    The frontend sends the edited text + step numbers only. Screenshots
    come from the job dir on disk (by step number) -- a frontend-supplied
    server path would be a path-traversal hole.
    """
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "请求不是有效的 JSON", "step": "input"},
        )
    manual_id = (body.get("manual_job_id") or "").strip()
    fmt = (body.get("format") or "pdf").strip().lower()
    if fmt not in ("pdf", "docx"):
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "format 只能是 pdf 或 docx", "step": "input"},
        )
    _cleanup_jobs()
    with jobs_lock:
        job = jobs.get(manual_id)
    if job is None:
        return JSONResponse(
            status_code=404,
            content={"ok": False, "error": "手册任务不存在或已过期", "step": "input"},
        )
    if job.get("status") != "done":
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "手册还没生成完", "step": "input"},
        )
    # Exporting is active use: the manual gets a fresh 24 h.
    with jobs_lock:
        job["created_at"] = time.time()
    steps_in = body.get("steps")
    if not isinstance(steps_in, list) or not steps_in:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "步骤为空，没什么可导出的", "step": "input"},
        )
    steps = []
    for s in steps_in:
        if not isinstance(s, dict):
            continue
        try:
            n = int(s.get("step"))
        except (TypeError, ValueError):
            continue
        steps.append({
            "step": n,
            "title": str(s.get("title", "")).strip(),
            "desc": str(s.get("desc", "")).strip(),
        })
    if not steps:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "步骤为空，没什么可导出的", "step": "input"},
        )
    shots_dir = Path(job.get("_video_dir") or "") / "shots"
    title = job.get("title") or "视频操作手册"
    safe = re.sub(r"[^\w\-]+", "_", title, flags=re.UNICODE).strip("_")[:40] or "manual"
    try:
        if fmt == "pdf":
            data = _build_manual_pdf(title, steps, shots_dir)
            filename = f"{safe}-操作手册.pdf"
            media = "application/pdf"
        else:
            data = _build_manual_docx(title, steps, shots_dir)
            filename = f"{safe}-操作手册.docx"
            media = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    except PipelineError as exc:
        return JSONResponse(
            status_code=502,
            content={"ok": False, "error": exc.message, "step": exc.step},
        )
    return Response(
        content=data, media_type=media,
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"},
    )


# ---------------------------------------------------------------- translate
def _translate_batch(batch: list[dict], api_key: str) -> dict[int, str]:
    """Translate one batch; returns {1-based index: translated text}.

    Same sparse-output + 429-retry shape as _proofread_batch: on any
    failure returns {} and the caller keeps the original English lines.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": CHROME_UA,
        "Content-Type": "application/json",
    }
    numbered = "\n".join(f"{i + 1}. {s.get('text', '')}" for i, s in enumerate(batch))
    for attempt in range(4):
        try:
            resp = httpx.post(
                GROQ_CHAT_URL,
                headers=headers,
                json={
                    "model": PROOFREAD_MODEL,
                    "messages": [
                        {"role": "system", "content": TRANSLATE_SYSTEM},
                        {"role": "user", "content": f"英文分段：\n{numbered}"},
                    ],
                    "temperature": 0,
                    "max_tokens": 4096,
                },
                timeout=httpx.Timeout(120.0, connect=10.0),
            )
        except Exception:
            return {}
        if resp.status_code == 429:
            wait = 65
            try:
                retry_after = int(resp.headers.get("retry-after", "0"))
                if 0 < retry_after <= 120:
                    wait = retry_after
            except ValueError:
                pass
            if attempt < 3:
                time.sleep(wait)
                continue
            return {}
        if resp.status_code != 200:
            return {}
        try:
            content = resp.json()["choices"][0]["message"]["content"]
        except Exception:
            return {}
        parsed: dict[int, str] = {}
        for line in content.strip().splitlines():
            line = line.strip().strip("`").strip()
            if not line or "." not in line:
                continue
            num, _, text = line.partition(".")
            num = num.strip()
            text = text.strip()
            if not num.isdigit() or not text:
                continue
            idx = int(num)
            if not 1 <= idx <= len(batch):
                continue
            original = batch[idx - 1].get("text", "")
            if len(text) > max(3 * len(original), len(original) + 20):
                continue
            parsed[idx] = text
        return parsed
    return {}


@app.post("/translate")
def translate(body: dict):
    """Translate English segments to Chinese, one-to-one, keeping timestamps.

    Body: {"segments": [{"start": float, "end": float, "text": str}, ...]}.
    Returns {"segments": [...] } with the same start/end and translated text.
    Lines the model doesn't return keep their original English.
    """
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": "服务器没有设置 GROQ_API_KEY"},
        )
    segments = body.get("segments") or []
    if not isinstance(segments, list) or not segments:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "没有可翻译的字幕段"},
        )
    if len(segments) > 2000:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "字幕段太多（超过 2000 段），请分段翻译"},
        )
    out: list[dict] = []
    for base in range(0, len(segments), TRANSLATE_BATCH):
        batch = segments[base:base + TRANSLATE_BATCH]
        try:
            parsed = _translate_batch(batch, api_key)
        except Exception:
            parsed = {}
        for i, seg in enumerate(batch):
            text = parsed.get(i + 1, seg.get("text", ""))
            out.append({
                "start": seg.get("start", 0),
                "end": seg.get("end", 0),
                "text": text,
            })
        if base + TRANSLATE_BATCH < len(segments):
            time.sleep(2)
    return JSONResponse(status_code=200, content={"segments": out})


# ---------------------------------------------------------------- article
# Douyin article / note text extraction (goal: Douyin article extractor).
# A Douyin article is NOT a video, so /transcribe can't handle it (no
# audio). This endpoint takes a share text or link, pulls the post's
# metadata from zacao /api/detail, and returns its text (desc).
#
# Hard limit, verified 2026-11-19: a bare Douyin share code (口令, e.g.
# "La8W6zvXwb9") with NO link in the text cannot be resolved by any tool
# -- zacao, hk0, and every GitHub Douyin parser all work by extracting a
# URL from the share text, and a commercial extractor (LinkDigest) states
# outright "只有口令、没有链接的那种读不了". The code is an opaque
# server-side lookup only the Douyin app can open (it is NOT a
# v.douyin.com short code either -- that redirects to the homepage).
# So when the text has no URL we return a clear 400 telling the user to
# open the article in the Douyin app -> 分享 -> 复制链接 and paste the
# text that contains the link.
_URL_RE = re.compile(r"https?://[^\s<>\"']+")


def _extract_url_from_text(text: str) -> str | None:
    """First http(s) URL in a share text, or None (bare share code)."""
    m = _URL_RE.search(text or "")
    return m.group(0).rstrip(".,)]}") if m else None


def _fetch_article_detail(url: str) -> tuple[dict | None, str]:
    """Call zacao /api/detail. Returns (data, '') or (None, error)."""
    try:
        resp = httpx.post(
            ZACAO_DETAIL_URL,
            json={"text": url},
            headers={"User-Agent": CHROME_UA, "Content-Type": "application/json"},
            timeout=httpx.Timeout(60.0, connect=10.0),
        )
    except httpx.RequestError as exc:
        return None, f"解析服务连不上：{exc}"
    if resp.status_code != 200:
        return None, f"解析服务返回 {resp.status_code}"
    try:
        payload = resp.json()
    except json.JSONDecodeError:
        return None, "解析服务返回的不是 JSON"
    if payload.get("code") != 200 or not payload.get("succ", True):
        return None, str(payload.get("message") or payload.get("msg") or "链接不可识别")
    data = payload.get("data") or {}
    if not data:
        return None, "解析服务没有返回内容"
    return data, ""


@app.post("/article")
def article(body: dict):
    """Extract a Douyin article/note's text.

    Body: {"text": "<share text or link>"}.
    Returns {"ok": true, "title", "desc", "type", "author", "work_id",
    "publish_time_str", "stats", "url"}. For image-carousel notes
    (type "image") desc is only the caption -- the body text is baked
    into the images, so the response flags that.
    """
    text = (body.get("text") or "").strip()
    if not text:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "请先粘贴文章的分享文字或链接"},
        )
    url = _extract_url_from_text(text)
    if not url:
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "error": (
                    "这段文字里没有链接，只有一串口令码，解析工具解不出来。"
                    "口令码只有抖音 App 自己能打开：请在抖音里打开这篇文章，"
                    "点分享 → 复制链接，把带链接的那段文字发过来再提。"
                ),
                "step": "share_code_only",
            },
        )
    data, err = _fetch_article_detail(url)
    if data is None:
        return JSONResponse(
            status_code=502,
            content={"ok": False, "error": err, "step": "parse"},
        )
    author = data.get("author") or {}
    content_type = str(data.get("type") or "")
    desc = str(data.get("desc") or "")
    return JSONResponse(
        status_code=200,
        content={
            "ok": True,
            "title": str(data.get("title") or ""),
            "desc": desc,
            "type": content_type,
            "author": str(author.get("nickname") or ""),
            "work_id": str(data.get("work_id") or ""),
            "publish_time_str": str(data.get("publish_time_str") or ""),
            "stats": data.get("stats") or {},
            "url": url,
            # Image-carousel notes keep their body text in the pictures,
            # not in desc -- say so instead of pretending desc is the
            # whole article.
            "note": (
                "这条是图文，配文只有上面这段，正文在图片里，暂不支持图片识字。"
                if content_type == "image"
                else ""
            ),
        },
    )
