"""
翼巡 AeroX · 本地拍照诊断引擎

定位：不联网也能用的「初筛」。用图像特征 + 轻量随机森林给出可见缺陷的倾向，
再由部位规则映射成「能不能飞 / 怎么修 / 大概多少钱」。

它不是鉴定：
- 只在照片拍清楚、光线正常时有效；
- 疑点按保守策略提示，宁可疑点也不放过明显裂纹；
- 需要确认时，用页面里的「云端增强」把照片交给 DeepSeek 视觉模型复核。

模型文件 models/vision_rf.joblib 由 tools/train_vision.py 生成，
训练数据是程序合成的正常/缺陷样本，可复现、不依赖外部图片版权。
"""
from __future__ import annotations

import base64
import io
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "models" / "vision_rf.joblib"

PARTS = {
    "blade": "桨叶与机臂",
    "body": "机身与起落架",
    "motor": "电机、云台与镜头",
    "battery": "电池外观",
}
PART_KEYS = list(PARTS)

DEFECT_LABELS = {
    "normal": "未见异常",
    "crack": "裂纹/裂口",
    "chip": "缺角/缺口",
    "rust": "锈蚀/氧化",
    "stain": "污渍/水痕",
    "burn": "烧蚀/发黑",
}

FEATURE_NAMES = [
    "sharp", "bright", "contrast", "clip_hi", "clip_lo", "sat", "colorful",
    "edge", "blackhat", "blackhat_long", "dark", "rust", "stain", "sym",
    "blobs", "entropy", "hf", "part_blade", "part_body", "part_motor", "part_battery",
]

_FAULT_LIB = {
    "blade_crack": dict(
        title="桨叶疑似裂纹", part="blade", severity="high", code="blade_crack",
        why="桨叶在高转速下受力很大，裂纹会在几秒内扩展成断裂。",
        steps=["立即停飞，不要再起桨。", "成对更换同批次桨叶，不要只换一片。", "检查桨夹、螺丝与电机轴有无变形。", "复飞前空载低速试转，确认无抖动异响。"],
        cost="¥40–120 / 对", fly="停飞"),
    "blade_chip": dict(
        title="桨叶疑似缺角", part="blade", severity="high", code="blade_chip",
        why="缺角会破坏动平衡，带来抖动、噪音和轴承额外磨损。",
        steps=["停飞并更换该桨叶。", "检查同侧另一片是否也受损。", "检查机臂末端与桨夹有无撞击痕迹。"],
        cost="¥40–120 / 对", fly="停飞"),
    "arm_crack": dict(
        title="机臂疑似裂纹", part="blade", severity="critical", code="arm_crack",
        why="机臂是承力结构，裂纹会导致飞行中折断。",
        steps=["立即停飞，不要尝试用胶水粘合。", "联系售后更换机臂总成。", "同时检查同侧电机座与减震件。"],
        cost="¥200–600", fly="停飞"),
    "body_crack": dict(
        title="机身疑似裂纹/破损", part="body", severity="high", code="body_crack",
        why="机身裂纹可能影响结构强度与防水防尘。",
        steps=["停飞检查裂纹深度与长度。", "贯穿性裂纹需返厂更换上/下壳。", "进过水的机身先干燥并做通电检测。"],
        cost="¥150–500", fly="停飞"),
    "gear_deform": dict(
        title="起落架疑似变形", part="body", severity="medium", code="gear_deform",
        why="起落架不平会影响起降姿态，严重时刮伤云台。",
        steps=["对比左右起落架高度与角度。", "可拆件直接更换，不要强行掰回。", "起降时检查机身是否水平。"],
        cost="¥30–120", fly="注意"),
    "water_stain": dict(
        title="表面疑似水痕/污渍", part="body", severity="low", code="water_stain",
        why="水痕可能来自雨雾或储存环境潮湿，长期会腐蚀接插件。",
        steps=["用微湿无绒布擦净并彻底干燥。", "检查电池仓与接口有无氧化。", "确认无异味后再通电。"],
        cost="¥0", fly="可用"),
    "motor_rust": dict(
        title="电机疑似锈蚀/氧化", part="motor", severity="high", code="motor_rust",
        why="锈蚀会增加轴承阻力，导致过热、异响甚至卡死。",
        steps=["停飞，手动转动电机感受阻力。", "有涩感或异响应更换电机/轴承。", "检查同侧电机与桨叶是否进水。"],
        cost="¥120–400 / 个", fly="停飞"),
    "motor_debris": dict(
        title="电机/云台疑似异物", part="motor", severity="medium", code="motor_debris",
        why="沙尘、草屑进入电机或云台缝隙会造成抖动与卡顿。",
        steps=["用气吹清理，不要用嘴吹。", "云台轴位异物需拆罩清理。", "清理后做云台自动校准。"],
        cost="¥0–80", fly="注意"),
    "lens_scratch": dict(
        title="镜头疑似划痕", part="motor", severity="medium", code="lens_scratch",
        why="划痕会造成眩光、鬼影，影响成像与测绘精度。",
        steps=["用镜头笔与气吹清洁后再判断。", "确认为划痕则更换 UV/保护镜。", "镜头本体划伤需返厂。"],
        cost="¥30–300", fly="注意"),
    "lens_smudge": dict(
        title="镜头疑似污渍", part="motor", severity="low", code="lens_smudge",
        why="指纹与油污会让画面发灰、对比度下降。",
        steps=["气吹除尘后用镜头布螺旋擦拭。", "拍摄前确认画面无雾感。"],
        cost="¥0", fly="可用"),
    "battery_bulge": dict(
        title="电池疑似鼓包", part="battery", severity="critical", code="battery_bulge",
        why="鼓包是电芯产气的表现，继续使用有起火风险。",
        steps=["立即停用，放到通风、远离可燃物的地方。", "不要充电、不要挤压、不要放回飞机。", "联系回收点处理，不要丢生活垃圾。"],
        cost="新电池 ¥300–900", fly="停飞"),
    "battery_crack": dict(
        title="电池壳体疑似裂纹", part="battery", severity="high", code="battery_crack",
        why="壳体裂纹可能伤及电芯封装，存在短路风险。",
        steps=["停止使用并单独隔离。", "不要尝试用胶带或胶水修补。", "更换新电池，旧电池按回收规范处理。"],
        cost="新电池 ¥300–900", fly="停飞"),
    "battery_damage": dict(
        title="电池外壳疑似破损", part="battery", severity="critical", code="battery_damage",
        why="外壳破损可能伤及电芯，存在短路与起火风险。",
        steps=["停止使用并单独隔离。", "不要尝试修补外壳。", "按当地电池回收规范处理。"],
        cost="新电池 ¥300–900", fly="停飞"),
    "battery_burn": dict(
        title="电池接口疑似烧蚀", part="battery", severity="critical", code="battery_burn",
        why="接口发黑通常是接触不良打火，继续使用会烧毁飞机端。",
        steps=["停用该电池与对应机身接口。", "检查飞机端触点是否发黑变形。", "接口烧蚀需更换电池/机身接口组件。"],
        cost="¥80–400", fly="停飞"),
    "quality_blur": dict(
        title="照片不够清晰", part="any", severity="info", code="quality_blur",
        why="模糊会让裂纹、锈蚀等细节无法判断。",
        steps=["把手机靠近到 20–30 cm，点屏幕对焦后再拍。", "手不稳时靠着桌面或双手持机。", "光线不足时打开补光，不要用数码变焦。"],
        cost="—", fly="重拍"),
    "quality_dark": dict(
        title="照片偏暗", part="any", severity="info", code="quality_dark",
        why="暗部细节丢失，容易漏掉裂纹和锈蚀。",
        steps=["在窗边或白光灯下重拍。", "避免逆光，让光从镜头方向照向部件。"],
        cost="—", fly="重拍"),
    "quality_bright": dict(
        title="照片过曝", part="any", severity="info", code="quality_bright",
        why="高光溢出会掩盖表面纹理。",
        steps=["避开直射强光与反光。", "点击画面亮部测光后再拍。"],
        cost="—", fly="重拍"),
    "quality_small": dict(
        title="分辨率偏低", part="any", severity="info", code="quality_small",
        why="像素太少，细节不足以判断。",
        steps=["用手机原相机拍摄，不要用截图或聊天软件压缩图。", "保证短边不低于 800 像素。"],
        cost="—", fly="重拍"),
}

PART_FAULTS = {
    "blade": ["blade_crack", "blade_chip", "arm_crack"],
    "body": ["body_crack", "gear_deform", "water_stain"],
    "motor": ["motor_rust", "motor_debris", "lens_scratch", "lens_smudge"],
    "battery": ["battery_crack", "battery_bulge", "battery_damage", "battery_burn"],
}

SEVERITY_ORDER = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
LEVEL_BY_SEVERITY = {"critical": "停飞", "high": "尽快处理", "medium": "注意", "low": "可用", "info": "重拍"}


def fault_card(code: str) -> dict:
    return _FAULT_LIB.get(code, {})


def _open(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    return img


def _resize(img: Image.Image, max_side: int = 1000) -> Image.Image:
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    return img


def _roi_box(part: str, w: int, h: int):
    if part == "motor":
        return int(w * 0.18), int(h * 0.18), int(w * 0.82), int(h * 0.82)
    if part == "battery":
        return int(w * 0.12), int(h * 0.12), int(w * 0.88), int(h * 0.88)
    return 0, 0, w, h


def _colorfulness(rgb: np.ndarray) -> float:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def extract_features(img: Image.Image, part: str) -> tuple[np.ndarray, dict]:
    """返回 (特征向量, 可读指标)。训练与推理共用，保证口径一致。"""
    img = _resize(img)
    arr = np.asarray(img, dtype=np.float32)
    box = _roi_box(part, img.width, img.height)
    arr = arr[box[1]:box[3], box[0]:box[2]]
    h, w = arr.shape[:2]
    gray = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32)[box[1]:box[3], box[0]:box[2]] / 255.0
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    lap = ndimage.laplace(gray)
    sharp = float(np.var(lap) * 255 ** 2)
    bright = float(gray.mean())
    contrast = float(gray.std())
    clip_hi = float((gray > 0.97).mean())
    clip_lo = float((gray < 0.03).mean())

    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    mag = np.hypot(gx, gy)
    edge_thr = np.percentile(mag, 95) if mag.size else 1.0
    edges = mag > max(edge_thr, 0.12)
    edge = float(edges.mean())

    # 黑帽：闭运算减原图，突出细窄的暗色裂纹
    closing = ndimage.grey_closing(gray, size=(9, 9))
    blackhat = np.clip(closing - gray, 0, 1)
    bh = blackhat > 0.10
    blackhat_ratio = float(bh.mean())
    if bh.any():
        lab, n = ndimage.label(bh, structure=np.ones((3, 3)))
        sizes = ndimage.sum(bh, lab, range(1, n + 1)) if n else np.array([0])
        blackhat_long = float((sizes.max() if len(sizes) else 0) / bh.size)
    else:
        blackhat_long = 0.0

    dark = float((val < 0.16).mean())
    rust = float(((hue > 0.03) & (hue < 0.13) & (sat > 0.32) & (val > 0.12) & (val < 0.72)).mean())
    stain = float(((sat < 0.16) & (val > 0.12) & (val < 0.52)).mean())

    mirror = np.fliplr(gray)
    sym = float(1.0 - np.mean(np.abs(gray - mirror)))

    dark_mask = (val < 0.14) & (sat < 0.55)
    if dark_mask.any():
        lab, n = ndimage.label(dark_mask)
        blobs = sum(1 for i in range(1, n + 1) if (lab == i).sum() > 40)
    else:
        blobs = 0

    hist, _ = np.histogram(gray, bins=32, range=(0, 1))
    prob = hist / max(1, hist.sum())
    entropy = float(-(prob[prob > 0] * np.log2(prob[prob > 0])).sum())

    low = np.asarray(img.filter(ImageFilter.GaussianBlur(2)).convert("L"), dtype=np.float32)[box[1]:box[3], box[0]:box[2]] / 255.0
    hf = float(np.mean(np.abs(gray - low)))

    vec = np.array([
        min(sharp, 4000.0), bright, contrast, clip_hi, clip_lo,
        float(sat.mean()), _colorfulness(arr / 255.0), edge,
        blackhat_ratio, blackhat_long, dark, rust, stain, sym,
        min(blobs, 60), entropy, hf,
        1.0 if part == "blade" else 0.0,
        1.0 if part == "body" else 0.0,
        1.0 if part == "motor" else 0.0,
        1.0 if part == "battery" else 0.0,
    ], dtype=np.float32)
    metrics = dict(sharp=sharp, bright=bright, contrast=contrast,
                   clip_hi=clip_hi, clip_lo=clip_lo,
                   edge=edge, blackhat=blackhat_ratio, blackhat_long=blackhat_long,
                   dark=dark, rust=rust, stain=stain, sym=sym, blobs=blobs,
                   entropy=entropy, hf=hf, w=w, h=h)
    return vec, metrics


_MODEL = None
_MODEL_LOADED = False


def _model():
    global _MODEL, _MODEL_LOADED
    if _MODEL_LOADED:
        return _MODEL
    _MODEL_LOADED = True
    if not MODEL_PATH.exists():
        _MODEL = None
        return None
    try:
        import joblib
        _MODEL = joblib.load(MODEL_PATH)
    except Exception:
        _MODEL = None
    return _MODEL


def _quality_findings(img: Image.Image, m: dict) -> list:
    out = []
    if min(img.width, img.height) < 480:
        out.append(("quality_small", 0.9, f"照片仅 {img.width}×{img.height}，细节不足。"))
    if m["sharp"] < 35:
        out.append(("quality_blur", 0.85, f"清晰度 {m['sharp']:.0f}，低于可用阈值 35。"))
    if m["bright"] < 0.14:
        out.append(("quality_dark", 0.85, f"平均亮度 {m['bright']:.2f}，偏暗。"))
    elif m["bright"] > 0.88 or m["clip_hi"] > 0.22:
        out.append(("quality_bright", 0.8, f"高光占比 {m['clip_hi']:.0%}，局部过曝。"))
    return out


def _cue_scores(part: str, m: dict) -> dict:
    """把可读指标折成 0~1 的线索强度；阈值偏保守，宁可漏报也不乱报。"""
    crack = min(1.0, m["blackhat_long"] / 0.0035) * 0.7 + min(1.0, m["blackhat"] / 0.006) * 0.3
    rust = min(1.0, m["rust"] / 0.025)
    return dict(crack=crack, rust=rust)


CONFIRM_ITEMS = {
    "blade": [
        ("blade_chip", "桨叶边缘有缺角、缺口吗？", "对着光转动桨叶，看边缘是否完整"),
        ("arm_crack", "机臂有裂纹、松动或变形吗？", "捏住机臂轻轻用力，看有没有异响和缝隙"),
    ],
    "body": [
        ("body_crack", "机身外壳有裂纹或破洞吗？", "重点看上盖、机臂根部与螺丝孔周围"),
        ("gear_deform", "起落架有变形、歪斜或松动吗？", "平放在桌面上看四个脚是否同时着地"),
        ("water_stain", "机身有进水痕迹或明显污渍吗？", "看接缝、电池仓与接口附近有没有水渍"),
    ],
    "motor": [
        ("lens_scratch", "镜头有划痕或擦不掉的污渍吗？", "先气吹再擦，确认是否仍在"),
        ("motor_debris", "电机转动有阻力、异响或异物吗？", "手动转一圈，感受是否顺滑"),
    ],
    "battery": [
        ("battery_bulge", "电池有鼓包吗？", "平放在桌面，看是否能晃动、上下盖是否鼓起"),
        ("battery_damage", "外壳有破损、裂口或漏液吗？", "看边角与接口附近有没有渗液"),
        ("battery_burn", "接口有发黑、烧蚀吗？", "看金属触点是否发黑、变形"),
    ],
}


def analyze(image_bytes: bytes, part: str) -> dict:
    """单张照片的本地自动初筛：只看清晰度和两类最有把握的迹象（裂纹、锈蚀）。"""
    part = part if part in PARTS else "blade"
    img = _open(image_bytes)
    w0, h0 = img.size
    vec, m = extract_features(img, part)
    findings = []

    for code, conf, detail in _quality_findings(img, m):
        findings.append(dict(code=code, part="any", severity=_FAULT_LIB[code]["severity"],
                             confidence=round(conf, 2), detail=detail,
                             title=_FAULT_LIB[code]["title"]))

    model = _model()
    probs = {}
    if model is not None:
        try:
            proba = model.predict_proba(vec.reshape(1, -1))[0]
            probs = {str(c): float(p) for c, p in zip(model.classes_, proba)}
        except Exception:
            probs = {}

    cues = _cue_scores(part, m)
    p_crack = probs.get("crack", 0.0)
    p_rust = probs.get("rust", 0.0)

    # 裂纹：模型倾向 + 黑帽长线同时成立，或黑帽长线非常明显
    if (p_crack > 0.5 and cues["crack"] > 0.25) or cues["crack"] > 0.85:
        code = {"blade": "arm_crack", "body": "body_crack", "battery": "battery_crack"}.get(part)
        if part == "blade" and m["blackhat_long"] < 0.004 and m["sym"] > 0.8:
            code = "blade_crack"
        if code:
            conf = min(0.85, max(p_crack, cues["crack"] * 0.9))
            findings.append(dict(code=code, part=part, severity=_FAULT_LIB[code]["severity"],
                                 confidence=round(conf, 2),
                                 detail=f"检测到细长暗线（最长连通占画面 {m['blackhat_long']:.2%}）。",
                                 title=_FAULT_LIB[code]["title"]))

    # 锈蚀：只在电机/云台区域判断
    if part == "motor" and (p_rust > 0.55 or cues["rust"] > 0.7):
        conf = min(0.85, max(p_rust, cues["rust"]))
        findings.append(dict(code="motor_rust", part=part, severity="high", confidence=round(conf, 2),
                             detail=f"检测到锈色区域（占比 {m['rust']:.1%}）。",
                             title=_FAULT_LIB["motor_rust"]["title"]))

    uniq = {}
    for f in findings:
        old = uniq.get(f["code"])
        if not old or f["confidence"] > old["confidence"]:
            uniq[f["code"]] = f
    findings = sorted(uniq.values(), key=lambda f: (SEVERITY_ORDER.get(f["severity"], 0), f["confidence"]), reverse=True)

    worst = findings[0]["severity"] if findings else "low"
    level = LEVEL_BY_SEVERITY.get(worst, "可用")
    if worst == "info":
        level = "重拍"
    score = 0
    if findings:
        weight = {"critical": 95, "high": 78, "medium": 55, "low": 30, "info": 20}
        score = max(int(weight.get(f["severity"], 40) * (0.6 + 0.4 * f["confidence"])) for f in findings)

    real = [f for f in findings if f["severity"] != "info"]
    if real:
        top_f = real[0]
        summary = f"自动初筛提示：{top_f['title']}（置信度 {top_f['confidence']:.0%}），建议按下面的问题再确认一遍。"
    elif findings:
        summary = "照片质量不足，先按提示重拍，再做判断。"
    else:
        summary = "自动初筛没有发现明显异常；再用下面的问题快速确认一遍。"

    return dict(part=part, part_name=PARTS[part], level=level, score=score,
                summary=summary, findings=findings, metrics=m,
                quality="ok" if not any(f["severity"] == "info" for f in findings) else "retake",
                engine="local", probs=probs, size=[w0, h0])


def confirmed_findings(part: str, answers: dict) -> list:
    """把用户的「有/没有/看不清」确认转成 findings（置信度按用户陈述计）。"""
    out = []
    for code, _q, _hint in CONFIRM_ITEMS.get(part, []):
        if answers.get(code) == "有":
            lib = _FAULT_LIB.get(code)
            if not lib:
                continue
            out.append(dict(code=code, part=part, severity=lib["severity"], confidence=1.0,
                            detail="你在确认项里选了「有」。", title=lib["title"], source="user"))
    return out


def merge_findings(auto: dict, confirmed: list) -> dict:
    findings = list(auto.get("findings", [])) + confirmed
    uniq = {}
    for f in findings:
        old = uniq.get(f["code"])
        if not old or f.get("confidence", 0) > old.get("confidence", 0):
            uniq[f["code"]] = f
    findings = sorted(uniq.values(), key=lambda f: (SEVERITY_ORDER.get(f["severity"], 0), f.get("confidence", 0)), reverse=True)
    auto["findings"] = findings
    if findings:
        worst = findings[0]["severity"]
        auto["level"] = LEVEL_BY_SEVERITY.get(worst, "可用")
        weight = {"critical": 95, "high": 78, "medium": 55, "low": 30, "info": 20}
        auto["score"] = max(auto.get("score", 0),
                            int(max(weight.get(f["severity"], 40) * (0.6 + 0.4 * f.get("confidence", 0)) for f in findings)))
        real = [f for f in findings if f["severity"] != "info"]
        if real:
            top = real[0]
            if top.get("source") == "user":
                auto["summary"] = f"最需要处理：{top['title']}（你已确认）。"
            elif top.get("source") == "cloud":
                auto["summary"] = f"最需要处理：{top['title']}（云端复核置信度 {top.get('confidence', 0):.0%}）。"
            else:
                auto["summary"] = f"最需要处理：{top['title']}（初筛置信度 {top.get('confidence', 0):.0%}）。"
    return auto


def combine(results: list) -> dict:
    """把同一部位多张照片的初筛结果合成一个：取最差等级，发现去重取高置信度。"""
    results = [r for r in results if r]
    if not results:
        raise ValueError("没有可合并的结果")
    base = dict(results[0])
    findings, probs = [], {}
    for r in results:
        findings.extend(r.get("findings", []))
        for k, v in (r.get("probs") or {}).items():
            probs[k] = max(probs.get(k, 0.0), float(v))
    uniq = {}
    for f in findings:
        old = uniq.get(f["code"])
        if not old or f.get("confidence", 0) > old.get("confidence", 0):
            uniq[f["code"]] = f
    findings = sorted(uniq.values(),
                      key=lambda f: (SEVERITY_ORDER.get(f["severity"], 0), f.get("confidence", 0)),
                      reverse=True)
    weight = {"critical": 95, "high": 78, "medium": 55, "low": 30, "info": 20}
    base["findings"] = findings
    base["probs"] = probs
    real = [f for f in findings if f["severity"] != "info"]
    base["quality"] = "ok" if real or not findings else "retake"
    if real:
        base["level"] = LEVEL_BY_SEVERITY.get(real[0]["severity"], "可用")
        base["score"] = int(max(weight.get(f["severity"], 40) * (0.6 + 0.4 * f.get("confidence", 0))
                               for f in findings))
        base["summary"] = f"自动初筛提示：{real[0]['title']}（置信度 {real[0]['confidence']:.0%}），建议按下面的问题再确认一遍。"
    elif findings:
        base["level"] = "重拍"
        base["score"] = int(max(weight.get(f["severity"], 40) * 0.8 for f in findings))
        base["summary"] = "照片质量不足，先按提示重拍，再做判断。"
    else:
        base["level"] = "可用"
        base["score"] = 0
        base["summary"] = "自动初筛没有发现明显异常；再用下面的问题快速确认一遍。"
    base["count"] = len(results)
    return base


def advice_for(findings: list) -> list:
    """把 findings 映射成处置卡；同类只保留一次。"""
    seen, out = set(), []
    for f in findings:
        if f["code"] in seen:
            continue
        seen.add(f["code"])
        lib = _FAULT_LIB.get(f["code"])
        if not lib:
            continue
        out.append(dict(code=f["code"], title=lib["title"], why=lib["why"],
                        steps=lib["steps"], cost=lib["cost"], fly=lib["fly"],
                        severity=lib["severity"], confidence=f.get("confidence", 0)))
    return out


def report_text(result: dict, profile_name: str = "") -> str:
    lines = []
    lines.append("翼巡 AeroX · 拍照诊断报告")
    lines.append(f"档案：{profile_name or '—'}")
    lines.append(f"部位：{result.get('part_name', '')}")
    lines.append(f"引擎：{'本地初筛' if result.get('engine') == 'local' else 'DeepSeek 云端增强'}")
    lines.append(f"结论：{result.get('level', '')}｜风险分 {result.get('score', 0)}")
    lines.append(f"摘要：{result.get('summary', '')}")
    lines.append("")
    lines.append("发现：")
    if result.get("findings"):
        for f in result["findings"]:
            lines.append(f"- [{f['severity']}] {f['title']}（{f['confidence']:.0%}）：{f.get('detail', '')}")
    else:
        lines.append("- 未发现明显异常")
    lines.append("")
    lines.append("处置建议：")
    for a in advice_for(result.get("findings", [])):
        lines.append(f"■ {a['title']}（{a['fly']}，参考费用 {a['cost']}）")
        lines.append(f"  原因：{a['why']}")
        for i, s in enumerate(a["steps"], 1):
            lines.append(f"  {i}. {s}")
    lines.append("")
    lines.append("说明：本地初筛只针对照片中可见的表面问题，不替代厂家检测。")
    return "\n".join(lines)


def save_photos(images: list, part: str, out_dir) -> list:
    """把证据照片压到 1280px 存盘，返回文件名列表（相对 out_dir）。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    names = []
    for i, data in enumerate(images):
        fn = f"{stamp}_{part}_{i + 1}.jpg"
        (out_dir / fn).write_bytes(thumbnail(data, 1280))
        names.append(fn)
    return names


def b64_data_url(data: bytes, max_side: int = 1200) -> str:
    img = _resize(_open(data), max_side)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def thumbnail(data: bytes, max_side: int = 420) -> bytes:
    img = _resize(_open(data), max_side)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return buf.getvalue()
