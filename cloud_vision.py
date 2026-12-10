"""
翼巡 AeroX · 云端增强（可选）

把照片交给 DeepSeek 视觉模型复核，作为本地初筛的补充：
- 默认关闭，不填 Key 时完全不联网，功能照常可用；
- 只有用户点「云端复核」才会把照片发出去；
- 返回的故障代码必须落在本地故障库里，避免模型自由发挥。

接口：POST https://api.deepseek.com/chat/completions
模型：deepseek-flash（OpenAI 兼容，content 为分块数组，图片用 image_url）
"""
from __future__ import annotations

import json
import re
from typing import Iterable

import requests

import vision

ENDPOINT = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
TIMEOUT = 90

# 每个部位允许云端返回的代码，和本地故障库保持一致。
ALLOWED_CODES = {
    "blade": ["blade_crack", "blade_chip", "arm_crack"],
    "body": ["body_crack", "gear_deform", "water_stain"],
    "motor": ["motor_rust", "motor_debris", "lens_scratch", "lens_smudge"],
    "battery": ["battery_crack", "battery_bulge", "battery_damage", "battery_burn"],
}

SYSTEM_PROMPT = (
    "你是无人机外观检查助手。用户会给你同一部位的多张照片，请你只根据照片里真实可见的迹象做判断。"
    "要求：\n"
    "1. 不确定就降低 confidence，不要为了给结论而编造；\n"
    "2. 只允许使用给定的故障代码，不要新造；\n"
    "3. 照片模糊、过暗、过曝、角度不对时，把 quality 标为 retake 并说明；\n"
    "4. 只输出一个 JSON 对象，不要 Markdown、不要解释文字。"
)


def _code_list(part: str) -> str:
    rows = []
    for code in ALLOWED_CODES.get(part, []):
        lib = vision._FAULT_LIB.get(code, {})
        rows.append(f"- {code}：{lib.get('title', code)}（{lib.get('why', '')}）")
    return "\n".join(rows)


def build_messages(images: Iterable[bytes], part: str, profile: dict | None = None):
    part_name = vision.PARTS.get(part, part)
    p = profile or {}
    ctx = f"机型：{p.get('model', '未知')}；机龄：{p.get('buy_year', '未知')} 年购入；累计循环：{p.get('cycles', 0)} 次。"
    text = (
        f"检查部位：{part_name}。{ctx}\n"
        f"可用故障代码：\n{_code_list(part)}\n\n"
        "请输出 JSON：\n"
        '{"quality":"ok 或 retake","quality_note":"照片质量问题，没有就留空",'
        '"findings":[{"code":"上面列表里的代码","confidence":0.0,'
        '"detail":"在图里的位置、形态、颜色，20 字内"}],'
        '"summary":"一句话结论，30 字内"}'
    )
    content = [{"type": "text", "text": text}]
    for data in images:
        content.append({
            "type": "image_url",
            "image_url": {"url": vision.b64_data_url(data, max_side=1280), "detail": "high"},
        })
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _parse_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("模型没有返回 JSON")
    return json.loads(m.group(0))


def review(images: list[bytes], part: str, api_key: str, profile: dict | None = None) -> dict:
    """调用 DeepSeek 复核。成功返回统一结构，失败返回 {ok: False, error: ...}。"""
    if not api_key:
        return {"ok": False, "error": "没有填写 DeepSeek API Key"}
    if not images:
        return {"ok": False, "error": "没有可复核的照片"}
    payload = {
        "model": MODEL,
        "messages": build_messages(images[:6], part, profile),
        "temperature": 0.1,
        "max_tokens": 900,
        "response_format": {"type": "json_object"},
    }
    try:
        resp = requests.post(
            ENDPOINT,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=TIMEOUT,
        )
    except requests.RequestException as exc:
        return {"ok": False, "error": f"网络请求失败：{exc.__class__.__name__}"}
    if resp.status_code != 200:
        msg = resp.text[:200].replace("\n", " ")
        return {"ok": False, "error": f"接口返回 {resp.status_code}：{msg}"}
    try:
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        if isinstance(text, list):
            text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
        parsed = _parse_json(text)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"返回内容无法解析：{exc}"}

    findings = []
    allowed = ALLOWED_CODES.get(part, [])
    for item in parsed.get("findings") or []:
        code = str(item.get("code", "")).strip()
        if code not in allowed or code not in vision._FAULT_LIB:
            continue
        lib = vision._FAULT_LIB[code]
        conf = max(0.0, min(1.0, float(item.get("confidence", 0) or 0)))
        findings.append(dict(code=code, part=part, severity=lib["severity"],
                             confidence=round(conf, 2),
                             detail=str(item.get("detail", ""))[:40] or "云端复核提示",
                             title=lib["title"], source="cloud"))
    findings.sort(key=lambda f: (vision.SEVERITY_ORDER.get(f["severity"], 0), f["confidence"]),
                  reverse=True)
    worst = findings[0]["severity"] if findings else "low"
    level = vision.LEVEL_BY_SEVERITY.get(worst, "可用")
    weight = {"critical": 95, "high": 78, "medium": 55, "low": 30, "info": 20}
    score = int(max([weight.get(f["severity"], 40) * (0.6 + 0.4 * f["confidence"]) for f in findings] or [0]))
    quality = str(parsed.get("quality", "ok")).lower()
    return {
        "ok": True,
        "engine": "cloud",
        "part": part,
        "part_name": vision.PARTS.get(part, part),
        "level": "重拍" if quality == "retake" and not findings else level,
        "score": score,
        "findings": findings,
        "quality": "retake" if quality == "retake" else "ok",
        "quality_note": str(parsed.get("quality_note", ""))[:80],
        "summary": str(parsed.get("summary", ""))[:80] or "云端复核完成。",
        "model": MODEL,
    }
