from __future__ import annotations

import csv
import io
import json
import random
from pathlib import Path
import pyarrow.parquet as pq

DATA_DIR = Path("work/open_data")
ZH_PATH = Path("work/zh_corpus/clean_zh_sentences.json")
MM_IMG_DIR = Path("work/mm_images")

LEAK_BANS = [
    "conan", "edogawa", "mouri", "kogoro", "saeki", "shinichi", "haibara", "agasa", "megure",
    "柯南", "毛利", "小五郎", "小兰", "佐伯", "午夜怀表", "钟表馆", "名侦探", "真相只有",
    "真相永远", "麻醉", "蝴蝶结", "脚力增强", "沉睡的小五郎", "冰块密室", "延时机关",
    "pocket watch", "locked study", "stun watch", "voice-changer", "bowtie", "bow tie",
]


def is_clean(text: str, min_len: int = 16, max_len: int = 900) -> bool:
    if not text or len(text) < min_len or len(text) > max_len:
        return False
    low = text.lower()
    if any(b in low for b in LEAK_BANS):
        return False
    if "http://" in low or "https://" in low or "&quot;" in low or "<person>" in low:
        return False
    return True


def build_v2_open_vocab_audiovisual(
    zh_sents: list[str],
    n_t2va_zh: int = 5200,
    n_ref_zh: int = 1000,
    n_pure_speech: int = 1800,
    seed: int = 20261226,
) -> list[str]:
    rng = random.Random(seed)
    zh_pool = list(zh_sents)
    rng.shuffle(zh_pool)
    zi = 0

    def next_zh() -> str:
        nonlocal zi
        s = zh_pool[zi % len(zh_pool)]
        zi += 1
        return s

    styles = [
        "2D-animated, classic late-1990s Japanese TV anime style with crisp dark ink outlines and vivid cel-shading",
        "2D-animated, dramatic Japanese mystery anime style with bold lighting contrast and expressive eyes",
        "2D-animated, hand-drawn studio anime aesthetic with clean linework and warm cinematic skies",
        "2D-animated, dynamic action anime style with speed lines and sharp low-angle framing",
        "Live-action, cinematic 35mm film aesthetic with naturalistic lighting and shallow depth of field",
        "3D CG animated feature style with rich volumetric lighting and crisp details",
    ]
    settings = [
        "a rain-slick neon Tokyo crosswalk at twilight",
        "a quiet sunlit railway platform in rural Kyoto",
        "a dimly lit antique wooden library during a midnight storm",
        "a high-altitude glass observatory overlooking snow peaks",
        "a cozy steaming ramen counter on a winter evening",
        "a windy school rooftop under golden sunset clouds",
        "a shadowy subterranean subway corridor with flickering lights",
        "a bustling coastal harbor pier lined with swaying lanterns",
        "a sunlit conservatory filled with glass displays and brass instruments",
        "a rainy stone temple staircase bordered by cedar trees",
        "a sleek futuristic starship bridge illuminated by cyan consoles",
        "a warm wooden atelier filled with mechanical gears and drafting tables",
    ]
    chars = [
        ("a sharp-eyed elementary-school boy in a dark navy blazer and round glasses", "a bright, sharp, energetic young boyish voice", "his"),
        ("a determined teenage girl with long dark hair and a cream knitted cardigan", "a clear, warm, expressive teenage female voice", "her"),
        ("a gruff middle-aged investigator in a rumpled grey suit with a neat mustache", "a boisterous, slightly gruff middle-aged male voice", "his"),
        ("a composed older gentleman in a formal black coat and wire-frame glasses", "a polite, measured, calm older male voice", "his"),
        ("a lively young courier in a crimson jacket carrying a canvas satchel", "an energetic, cheerful young female voice", "her"),
        ("a calm silver-haired professor in a tweed jacket holding a leather notebook", "a steady, resonant older female voice", "her"),
        ("an intense young swordsman in a slate cloak standing near a window", "a crisp, focused young male voice", "his"),
        ("a thoughtful clock-repair apprentice in a vest rolling up sleeves", "a warm, clear young male voice", "his"),
    ]
    cameras = [
        "The camera pushes in with small amplitude at slow speed",
        "The camera arcs smoothly around the speaker",
        "The camera holds a steady medium close-up",
        "The camera tracks fast alongside the action",
        "The camera cuts to a dramatic close-up",
        "The camera pulls back gradually to frame the whole room",
    ]
    soundscapes = [
        "Heavy rain taps steadily on glass, antique gears tick quietly, and footsteps echo on hardwood.",
        "Brisk evening wind, rustling fabric, distant city traffic, and crisp ambient room tone.",
        "Low thunder rolls outside, floorboards creak softly, and water droplets echo lightly.",
        "Warm daytime breeze, distant birdsong, turning paper pages, and soft footsteps.",
        "Sharp metallic clicks, crackling electrical hum, urgent running footsteps, and muffled storm wind.",
    ]
    musics = [
        "Upbeat detective jazz with brisk walking bass, brushed snare drums, and punchy alto saxophone.",
        "Slow suspenseful mystery piano arpeggios layered over sustained low cello notes.",
        "Driving electric guitar rock theme with crisp percussion and soaring brass hits.",
        "Warm nostalgic acoustic guitar and gentle piano ballad.",
        "Sparse nocturnal vibraphone pulses with muted upright bass.",
        "N/A",
    ]

    prompts: list[str] = []

    # 1. T2VA rich audiovisual with 2 UNIQUE open-vocab Chinese lines per prompt!
    for i in range(n_t2va_zh):
        st = rng.choice(styles)
        loc = rng.choice(settings)
        (c1, v1, p1), (c2, v2, p2) = rng.sample(chars, 2)
        cam1, cam2 = rng.choice(cameras), rng.choice(cameras)
        l1, l2 = next_zh(), next_zh()
        snd, mus = rng.choice(soundscapes), rng.choice(musics)
        cut_t = f"00:0{rng.randint(2,5)}.{rng.choice([200,400,500,600,800])}"
        pick = i % 3
        if pick == 0:
            p = (
                f"integrated_multimodal_description: [Shot 1] {st}, a medium-wide shot inside {loc}. "
                f"{cam1} as {c1} looks forward and speaks in {v1} (S1): <d>[Chinese] {l1}</d> "
                f"[Shot 2] At {cut_t}, the camera cuts to a close-up of {c2}; {cam2} as they react and reply in {v2} (S2): "
                f"<d>[Chinese] {l2}</d>\n\noverall_soundscape: {snd}\n\nnon_diegetic_music: {mus}"
            )
        elif pick == 1:
            p = (
                f"integrated_multimodal_description: [Shot 1] {st}, a close shot inside {loc}. "
                f"{c1} examines an important clue carefully. [Shot 2] At {cut_t}, the camera cuts to a tight close-up of {p1} eyes "
                f"flashing with insight; the character (S1) says in an off-screen voiceover: <d>[Chinese] {l1}{l2}</d> "
                f"while {p1} lips remain completely closed.\n\noverall_soundscape: {snd}\n\nnon_diegetic_music: {mus}"
            )
        else:
            p = (
                f"integrated_multimodal_description: [Shot 1] {st}, a medium close-up set in {loc}. "
                f"{cam1} as {c1} gestures expressively and says clearly in {v1} (S1): <d>[Chinese] {l1}</d>\n\n"
                f"overall_soundscape: {snd}\n\nnon_diegetic_music: {mus}"
            )
        prompts.append(p)

    # 2. Ref2VA structured prompts with open-vocab Chinese dialogue!
    for i in range(n_ref_zh):
        st = rng.choice(styles)
        loc = rng.choice(settings)
        (c1, v1, _), (c2, v2, _) = rng.sample(chars, 2)
        l1, l2 = next_zh(), next_zh()
        snd, mus = rng.choice(soundscapes), rng.choice(musics)
        p = (
            f"subject_definitions:\n"
            f"<Subject 1> is {c1} in <Picture 1>, preserving face, hair, outfit, and colors.\n"
            f"<Subject 2> is {c2} in <Picture 2>, preserving clothing and proportions.\n\n"
            f"summary:\n[reference generation] Inside {loc}, <Subject 1> and <Subject 2> converse naturally.\n\n"
            f"retention_analysis:\n<Subject 1> (appears throughout): fully_preserved.\n<Subject 2> (appears throughout): fully_preserved.\n\n"
            f"detailed_description:\n{st}.\n\n"
            f"[Shot 1, 00:00.000-00:05.000] Inside {loc}, <Subject 1> speaks in {v1} (S1): <d>[Chinese] {l1}</d>\n\n"
            f"[Shot 2, 00:05.000-00:10.000] <Subject 2> answers sharply in {v2} (S2): <d>[Chinese] {l2}</d>\n\n"
            f"overall_soundscape:\n{snd}\n\nnon_diegetic_music:\n{mus}"
        )
        prompts.append(p)

    # 3. High-density Chinese speech prompts (maximizes phonetic character density per step!)
    for i in range(n_pure_speech):
        (c1, v1, _) = rng.choice(chars)
        l1, l2, l3 = next_zh(), next_zh(), next_zh()
        p = (
            f"integrated_multimodal_description: [Shot 1] 2D-animated Japanese anime close-up. "
            f"{c1} speaks clearly in {v1} (S1): <d>[Chinese] {l1}{l2}{l3}</d>\n\n"
            f"overall_soundscape: Quiet room ambience.\n\nnon_diegetic_music: N/A"
        )
        prompts.append(p)

    rng.shuffle(prompts)
    return prompts


def load_l019_v2_corpus(seed: int = 20261226) -> tuple[list[str], list[dict]]:
    rng = random.Random(seed)
    zh_sents = json.loads(ZH_PATH.read_text(encoding="utf-8"))

    # Open-vocab visual captions (OpenVidHD + CC + VidProM)
    openvid: list[str] = []
    ov_path = DATA_DIR / "openvid_70m.csv"
    if ov_path.exists():
        txt = ov_path.read_text(encoding="utf-8", errors="ignore")
        txt = txt[: txt.rfind("\n")]
        seen = set()
        for row in csv.DictReader(io.StringIO(txt)):
            cap = " ".join((row.get("caption") or "").split())
            if is_clean(cap, 30, 600) and 12 <= len(cap.split()) <= 110 and cap not in seen:
                seen.add(cap)
                openvid.append(cap)
    rng.shuffle(openvid)

    cc_caps: list[str] = []
    cc_path = DATA_DIR / "cc_unlabeled_0.parquet"
    if cc_path.exists():
        pf = pq.ParquetFile(cc_path)
        seen = set()
        for batch in pf.iter_batches(batch_size=4096, columns=["caption"]):
            for cap in batch.column(0).to_pylist():
                if not cap:
                    continue
                cap = " ".join(str(cap).split())
                if is_clean(cap, 18, 250) and 5 <= len(cap.split()) <= 45 and cap not in seen:
                    seen.add(cap)
                    cc_caps.append(cap)
                if len(cc_caps) >= 15000:
                    break
            if len(cc_caps) >= 15000:
                break
    rng.shuffle(cc_caps)

    vidprom: list[str] = []
    vp_path = DATA_DIR / "vidprom_20m.csv"
    if vp_path.exists():
        txt = vp_path.read_text(encoding="utf-8", errors="ignore")
        txt = txt[: txt.rfind("\n")]
        seen = set()
        for row in csv.DictReader(io.StringIO(txt)):
            try:
                if float(row.get("toxicity") or 0) > 0.1 or float(row.get("sexual_explicit") or 0) > 0.05:
                    continue
            except ValueError:
                continue
            p = " ".join((row.get("prompt") or "").split())
            if is_clean(p, 18, 420) and 5 <= len(p.split()) <= 80 and p not in seen:
                seen.add(p)
                vidprom.append(p)
    rng.shuffle(vidprom)

    h3_zh = build_v2_open_vocab_audiovisual(zh_sents, n_t2va_zh=5200, n_ref_zh=1000, n_pure_speech=1800, seed=seed)
    text_prompts = openvid[:2200] + cc_caps[:1200] + vidprom[:600] + h3_zh
    rng.shuffle(text_prompts)

    # Multimodal 192 anime/cartoon image+text pairs WITH diverse open-vocab Chinese speech!
    mm_items: list[dict] = []
    meta_path = MM_IMG_DIR / "meta.json"
    if meta_path.exists():
        raw_mm = json.loads(meta_path.read_text(encoding="utf-8"))
        rng.shuffle(raw_mm)
        for i in range(min(192, len(raw_mm))):
            item = raw_mm[i]
            cap = item["caption"]
            zh_line = zh_sents[(i * 13) % len(zh_sents)]
            if i % 2 == 0:
                prompt = (
                    "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
                    f"integrated_multimodal_description: [Shot 1] 2D-animated, crisp cel-shaded anime style. "
                    f"Starting directly from {cap}, the camera pushes in smoothly as the character speaks clearly (S1): "
                    f"<d>[Chinese] {zh_line}</d>\n\n"
                    "overall_soundscape: Subtle wind breeze and quiet indoor ambience.\n\n"
                    "non_diegetic_music: Light anime piano and walking bass."
                )
                mm_items.append({"images": [item["path"]], "prompt": prompt, "kind": "fl2va"})
            else:
                item2 = raw_mm[(i + 7) % len(raw_mm)]
                zh_line2 = zh_sents[(i * 17 + 5) % len(zh_sents)]
                prompt = (
                    "subject_definitions:\n"
                    f"<Subject 1> is the character in <Picture 1> ({cap}), preserving face, hair, and colors.\n"
                    f"<Subject 2> is the character in <Picture 2> ({item2['caption']}), preserving silhouette and outfit.\n\n"
                    "summary:\n[reference generation] <Subject 1> and <Subject 2> converse in a crisp 2D anime two-shot.\n\n"
                    "retention_analysis:\n<Subject 1> (appears throughout): fully_preserved.\n<Subject 2> (appears throughout): fully_preserved.\n\n"
                    "detailed_description:\n2D-animated Japanese anime style, clean cel-shading.\n"
                    f"[Shot 1, 00:00.000-00:05.000] <Subject 1> turns to <Subject 2> and says clearly (S1): <d>[Chinese] {zh_line}</d> "
                    f"<Subject 2> replies (S2): <d>[Chinese] {zh_line2}</d>\n\n"
                    "overall_soundscape:\nQuiet ambient breeze and soft footsteps.\n\n"
                    "non_diegetic_music:\nSoft investigative anime jazz piano."
                )
                mm_items.append({"images": [item["path"], item2["path"]], "prompt": prompt, "kind": "ref2va"})

    return text_prompts, mm_items
