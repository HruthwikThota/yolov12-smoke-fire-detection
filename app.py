"""
Smoke & Fire Video Detector
YOLOv12 + Streamlit

Folder layout
    app.py
    best.pt                      <- your trained model
    requirements.txt
    packages.txt
    assets/                      <- optional meme files (see MEME FILES below)
        fire_reaction.mp4        <- shown when FIRE is confirmed (.mp4 .webm .gif .png .jpg)
        all_clear.mp4            <- shown when nothing is found (optional)

If fire_reaction.* is missing, a built-in animated fire-extinguisher foam
effect is used instead, so the app always works.
"""

import base64
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="Fire & Smoke Video Detector",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
ASSETS_DIR = BASE_DIR / "assets"

VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm"]
FIRE_BGR = (31, 90, 255)       # orange-red boxes (OpenCV uses BGR)
SMOKE_BGR = (184, 163, 143)    # blue-grey boxes

MIME = {
    ".mp4": "video/mp4", ".webm": "video/webm", ".gif": "image/gif",
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


# ----------------------------------------------------------------------------
# MODEL + HELPERS
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    return YOLO(str(MODEL_PATH))


def find_asset(stem):
    """Return assets/<stem>.<ext> if one exists, else None."""
    if ASSETS_DIR.is_dir():
        for ext in (".mp4", ".webm", ".gif", ".png", ".jpg", ".jpeg", ".webp"):
            p = ASSETS_DIR / f"{stem}{ext}"
            if p.exists():
                return p
    return None


@st.cache_data(show_spinner=False)
def _b64(path_str):
    return base64.b64encode(Path(path_str).read_bytes()).decode()


def media_html(path, sound, nonce):
    """Autoplaying, looping meme (video or image) embedded as base64."""
    ext = path.suffix.lower()
    data = _b64(str(path))
    if ext in (".mp4", ".webm"):
        muted = "" if sound else "muted"
        return (
            f'<div class="media"><video id="meme-{nonce}" autoplay loop playsinline '
            f'controls {muted} src="data:{MIME[ext]};base64,{data}"></video></div>'
        )
    return f'<div class="media"><img src="data:{MIME[ext]};base64,{data}"/></div>'


def foam_overlay_html():
    """Full-screen fire-extinguisher foam that blows across the page once."""
    targets = [(35, 25, 1.8), (55, 40, 2.2), (75, 30, 2.0), (90, 55, 2.4),
               (45, 65, 2.0), (65, 80, 2.3), (85, 85, 2.1), (25, 50, 1.7)]
    variants = "".join(
        f".puff.p{i}{{animation-name:blow{i};}}"
        f"@keyframes blow{i}{{0%{{opacity:0;transform:translate(0,0) scale(.2);}}"
        f"15%{{opacity:.95;}}70%{{opacity:.9;}}"
        f"100%{{opacity:0;transform:translate({tx}vw,-{ty}vh) scale({sc});}}}}"
        for i, (tx, ty, sc) in enumerate(targets)
    )
    puffs = "".join(
        f'<span class="puff p{i % 8}" style="width:{220 + (i * 47) % 260}px;'
        f'height:{220 + (i * 47) % 260}px;animation-delay:{(i % 10) * 0.14:.2f}s"></span>'
        for i in range(24)
    )
    css = """
<style>
.foam-layer{position:fixed;inset:0;pointer-events:none;z-index:99999;overflow:hidden;
  animation:layerFade 4.8s ease forwards;}
@keyframes layerFade{0%,80%{opacity:1;}100%{opacity:0;visibility:hidden;}}
.puff{position:absolute;left:-6vw;bottom:-8vh;border-radius:50%;opacity:0;
  background:radial-gradient(circle,rgba(255,255,255,.96) 0%,rgba(228,240,255,.8) 42%,rgba(255,255,255,0) 70%);
  animation-duration:3.4s;animation-timing-function:ease-out;animation-fill-mode:forwards;}
.ext{position:absolute;left:18px;bottom:18px;font-size:96px;transform-origin:bottom left;
  animation:shake .25s linear 0s 12,extOut .6s ease 3.2s forwards;}
@keyframes shake{0%,100%{transform:rotate(-8deg);}50%{transform:rotate(8deg);}}
@keyframes extOut{to{opacity:0;transform:translateY(40px);}}
.foam-toast{position:absolute;top:14%;left:50%;transform:translateX(-50%);color:#fff;
  font:800 clamp(22px,4vw,44px) 'Space Grotesk',sans-serif;white-space:nowrap;
  background:rgba(255,90,31,.9);padding:10px 26px;border-radius:999px;
  text-shadow:0 4px 24px rgba(0,0,0,.5);animation:toast 3.8s ease forwards;}
@keyframes toast{0%{opacity:0;transform:translateX(-50%) scale(.6);}
  12%{opacity:1;transform:translateX(-50%) scale(1);}80%{opacity:1;}100%{opacity:0;}}
__VARIANTS__
</style>
<div class="foam-layer">__PUFFS__<div class="ext">🧯</div>
<div class="foam-toast">🧯 Extinguisher deployed!</div></div>
"""
    return css.replace("__VARIANTS__", variants).replace("__PUFFS__", puffs)


def detect(model, frame, conf):
    """Run YOLO on one BGR frame -> list of (name, conf, x1, y1, x2, y2)."""
    r = model.predict(frame, conf=conf, imgsz=640, verbose=False)[0]
    out = []
    if r.boxes is not None:
        for b in r.boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            name = str(model.names[int(b.cls[0])]).lower()
            out.append((name, float(b.conf[0]), x1, y1, x2, y2))
    return out


def draw_dets(frame, dets):
    for name, conf, x1, y1, x2, y2 in dets:
        color = FIRE_BGR if name == "fire" else SMOKE_BGR
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        label = f"{name.upper()} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        top = max(y1 - th - 10, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 10, top + th + 10), color, -1)
        cv2.putText(frame, label, (x1 + 5, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def to_h264(src, dst):
    """Re-encode to H.264 so every browser can play the result."""
    exe = ffmpeg_exe()
    if not exe:
        return False
    cmd = [exe, "-y", "-loglevel", "error", "-i", src, "-vcodec", "libx264",
           "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-an", dst]
    try:
        subprocess.run(cmd, check=True, timeout=300)
        return os.path.exists(dst) and os.path.getsize(dst) > 0
    except Exception:
        return False


def process_video(src_path, model, conf, every_n, max_seconds, max_width,
                  on_progress=None, on_preview=None):
    """Detect smoke/fire in a video. Returns the annotated video + statistics."""
    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        raise ValueError("Could not open this video file.")

    raw_path = final_path = None
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or fps < 1:
            fps = 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        limit = int(max_seconds * fps)
        planned = min(total, limit) if total > 0 else limit

        raw = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        raw.close()
        raw_path = raw.name

        idx, analysed, last = 0, 0, []
        rows = []
        hits = {"fire": 0, "smoke": 0}
        peak = {"fire": 0.0, "smoke": 0.0}
        first_fire = None
        t0 = time.time()

        while idx < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None:  # size comes from the real first frame
                h, w = frame.shape[:2]
                scale = min(1.0, max_width / max(w, 1))
                ow, oh = max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2)
                writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
            frame = cv2.resize(frame, (ow, oh))

            if idx % every_n == 0:
                last = detect(model, frame, conf)
                analysed += 1
                f_conf = max([d[1] for d in last if d[0] == "fire"], default=0.0)
                s_conf = max([d[1] for d in last if d[0] == "smoke"], default=0.0)
                rows.append({"Time (s)": round(idx / fps, 2), "Fire": f_conf, "Smoke": s_conf})
                if f_conf > 0:
                    hits["fire"] += 1
                    peak["fire"] = max(peak["fire"], f_conf)
                    if first_fire is None:
                        first_fire = idx / fps
                if s_conf > 0:
                    hits["smoke"] += 1
                    peak["smoke"] = max(peak["smoke"], s_conf)

            draw_dets(frame, last)
            writer.write(frame)

            if on_preview and idx % every_n == 0 and analysed % 4 == 1:
                on_preview(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            idx += 1
            if on_progress and planned:
                on_progress(min(idx / planned, 1.0))

        if writer is None or idx == 0:
            raise ValueError("No frames could be read from this video.")
        writer.release()
        writer = None

        final = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        final.close()
        final_path = final.name
        playable = to_h264(raw_path, final_path)
        with open(final_path if playable else raw_path, "rb") as fh:
            video_bytes = fh.read()

        timeline = pd.DataFrame(rows).set_index("Time (s)") if rows else pd.DataFrame()
        return {
            "video_bytes": video_bytes,
            "playable": playable,
            "timeline": timeline,
            "analysed": analysed,
            "fire_hits": hits["fire"],
            "smoke_hits": hits["smoke"],
            "peak_fire": peak["fire"],
            "peak_smoke": peak["smoke"],
            "first_fire": first_fire,
            "seconds": idx / fps,
            "truncated": total > limit > 0,
            "limit_s": max_seconds,
            "elapsed": time.time() - t0,
        }
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        for p in (raw_path, final_path):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def get_verdict(res, min_hits):
    if res["fire_hits"] >= min_hits:
        return "fire"
    if res["smoke_hits"] >= min_hits:
        return "smoke"
    return "clear"


# ===== UI =====
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');
:root{--fire:#ff5a1f;--ember:#ffb020;--smoke:#8fa3b8;--ok:#3ddc84;--card:rgba(255,255,255,.06);--line:rgba(255,255,255,.13);--muted:#c9bdb8;}
.stApp{background:radial-gradient(circle at 8% 10%,rgba(255,90,31,.2),transparent 32%),
 radial-gradient(circle at 92% 16%,rgba(255,176,32,.13),transparent 30%),
 linear-gradient(135deg,#0e0b0a,#1c1210,#0e0b0a);color:white;font-family:'DM Sans',sans-serif;}
[data-testid="stHeader"],#MainMenu,footer{display:none !important;}
.block-container{max-width:1500px;padding-top:1.2rem;padding-bottom:1rem;}

.topbar{display:flex;align-items:center;justify-content:space-between;gap:20px;padding:16px 26px;
 border-radius:20px;background:linear-gradient(120deg,rgba(255,90,31,.3),rgba(255,176,32,.1));
 border:1px solid rgba(255,255,255,.15);animation:fadeUp .8s ease;}
.brand{display:flex;align-items:center;gap:16px;}
.logo{font-size:46px;animation:flicker 2.4s ease-in-out infinite;}
.eyebrow{color:var(--ember);letter-spacing:3px;font-weight:800;font-size:11px;}
.brand h1{font-family:'Space Grotesk',sans-serif;font-size:32px;line-height:1.15;margin:2px 0 0;padding:0;color:white;}
.brand h1 span{color:var(--fire);}
.chips{display:flex;gap:12px;flex-wrap:wrap;}
.chip{background:rgba(0,0,0,.3);border:1px solid var(--line);border-radius:14px;padding:8px 16px;text-align:center;min-width:96px;}
.chip b{display:block;color:var(--ember);font-family:'Space Grotesk',sans-serif;font-size:21px;}
.chip span{color:var(--muted);font-size:12px;}

.pane-title{font-family:'Space Grotesk',sans-serif;font-size:22px;font-weight:700;margin:4px 0 8px;}
.panel{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:20px;animation:fadeUp .8s ease;}
.empty{min-height:420px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;border-style:dashed;}
.ghost{font-size:64px;opacity:.3;}
.empty p{color:var(--muted);margin-top:10px;font-size:16px;}
.hint{color:var(--muted);font-size:13px;margin:4px 0 10px;}

.verdict{padding:16px 22px;border-radius:18px;margin-bottom:14px;animation:popIn .5s ease;}
.verdict h2{margin:0;font-family:'Space Grotesk',sans-serif;font-size:34px;}
.verdict p{margin:4px 0 0;color:#ece4e1;font-size:14.5px;}
.verdict.fire{background:rgba(255,90,31,.16);border:2px solid var(--fire);animation:popIn .5s ease,pulse 1.6s ease-in-out infinite;}
.verdict.fire h2{color:var(--fire);}
.verdict.smoke{background:rgba(143,163,184,.16);border:2px solid var(--smoke);}
.verdict.smoke h2{color:#c4d3e2;}
.verdict.clear{background:rgba(61,220,132,.13);border:2px solid var(--ok);}
.verdict.clear h2{color:var(--ok);}

.stats{display:flex;gap:10px;flex-wrap:wrap;margin-top:12px;}
.stat{flex:1;min-width:110px;background:rgba(0,0,0,.28);border:1px solid var(--line);border-radius:14px;padding:10px 14px;}
.stat b{display:block;font-family:'Space Grotesk',sans-serif;font-size:22px;color:var(--ember);}
.stat span{color:var(--muted);font-size:12px;}

.media{display:flex;justify-content:center;}
.media video,.media img{max-width:100%;max-height:380px;border-radius:14px;border:2px solid var(--line);}
.stApp video{max-height:380px;border-radius:14px;}
.react-card{text-align:center;padding:26px 14px;border-radius:16px;background:rgba(255,90,31,.12);border:1px dashed var(--fire);}
.react-card .big{font-size:76px;display:inline-block;animation:wiggle .5s ease-in-out infinite;}
.react-card p{margin:6px 0 0;color:#ece4e1;}

.stFileUploader section{background:rgba(255,255,255,.05) !important;border:1.5px dashed rgba(255,176,32,.5) !important;border-radius:16px !important;}
.stButton button{width:100%;background:linear-gradient(90deg,#ff5a1f,#ff8a1f) !important;color:white !important;
 border:none !important;border-radius:12px !important;font-weight:800 !important;transition:.25s ease !important;}
.stButton button:hover{transform:translateY(-3px);box-shadow:0 8px 25px rgba(255,90,31,.45);}
.stButton button:disabled{opacity:.45;}
.stDownloadButton button{background:rgba(255,255,255,.08) !important;border:1px solid var(--line) !important;color:white !important;border-radius:12px !important;}
.footer{text-align:center;color:#948a86;padding:20px 0 4px;font-size:13px;}

@keyframes fadeUp{from{opacity:0;transform:translateY(16px);}to{opacity:1;transform:translateY(0);}}
@keyframes popIn{from{opacity:0;transform:scale(.94);}to{opacity:1;transform:scale(1);}}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(255,90,31,.45);}50%{box-shadow:0 0 28px 6px rgba(255,90,31,.45);}}
@keyframes flicker{0%,100%{transform:scale(1) rotate(-2deg);}50%{transform:scale(1.12) rotate(3deg);}}
@keyframes wiggle{0%,100%{transform:rotate(-10deg);}50%{transform:rotate(10deg);}}
@media (max-width:900px){.topbar{flex-direction:column;align-items:flex-start;}}
</style>
<div class="topbar">
  <div class="brand"><div class="logo">🔥</div>
    <div><div class="eyebrow">YOLOV12 · VIDEO DETECTION</div>
    <h1>Fire &amp; Smoke <span>Video Detector</span></h1></div></div>
  <div class="chips">
    <div class="chip"><b>2</b><span>Classes: fire, smoke</span></div>
    <div class="chip"><b>YOLOv12n</b><span>Lightweight model</span></div>
    <div class="chip"><b>H.264</b><span>Browser-ready output</span></div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)
st.write("")

if not MODEL_PATH.exists():
    st.error("Model file not found. Put your trained best.pt next to app.py.")
    st.stop()

ss = st.session_state
ss.setdefault("result", None)
ss.setdefault("file_key", None)
ss.setdefault("effect_done", None)

left, right = st.columns(2, gap="large")

# ------------------------------- LEFT: input ---------------------------------
with left:
    st.markdown('<div class="pane-title">📤 1 · Upload a video</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload a video", type=VIDEO_TYPES, label_visibility="collapsed")
    st.markdown(
        '<div class="hint">Works with YouTube Shorts and normal videos you have downloaded. '
        "Clips under 30 seconds process fastest. Use only videos you own or have permission to use.</div>",
        unsafe_allow_html=True,
    )

    if uploaded is not None:
        key = f"{uploaded.name}-{uploaded.size}"
        if ss["file_key"] != key:          # a new file: forget the old result
            ss["file_key"] = key
            ss["result"] = None
            ss["effect_done"] = None
        st.video(uploaded)
    else:
        ss["file_key"] = None
        ss["result"] = None

    with st.expander("⚙️ Detection settings"):
        conf = st.slider("Confidence threshold", 0.10, 0.90, 0.35, 0.05,
                         help="Higher = fewer false alarms, but more missed detections.")
        every_n = st.slider("Analyze every N-th frame", 1, 10, 3,
                            help="Higher = faster processing, boxes update less often.")
        max_seconds = st.slider("Analyze the first … seconds", 5, 60, 30)
        max_width = st.select_slider("Output width (pixels)", options=[640, 960, 1280], value=960)
        min_hits = st.slider("Detections needed to confirm", 1, 10, 3,
                             help="How many analyzed frames must contain fire (or smoke) before the verdict says so.")
        st.markdown("**Reactions**")
        sound = st.toggle("🔊 Play meme sound", value=True)
        foam = st.toggle("🧯 Foam blast effect on fire", value=True)
        react_smoke = st.toggle("💨 React to smoke-only videos too", value=False)

    run = st.button("🔥 Detect fire & smoke", disabled=uploaded is None, width="stretch")

# ------------------------------- PROCESS -------------------------------------
if run and uploaded is not None:
    with right:
        st.markdown('<div class="pane-title">🎯 2 · Analyzing…</div>', unsafe_allow_html=True)
        bar = st.progress(0.0)
        status = st.empty()
        live = st.empty()
        in_path = None
        try:
            with st.spinner("Loading model…"):
                model = load_model()
            suffix = Path(uploaded.name).suffix or ".mp4"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(uploaded.getbuffer())
            tmp.close()
            in_path = tmp.name

            status.info("Scanning frames… the live preview below updates as it goes.")
            res = process_video(
                in_path, model, conf, every_n, max_seconds, max_width,
                on_progress=lambda f: bar.progress(f),
                on_preview=lambda rgb: live.image(rgb, width="stretch", caption="Live preview"),
            )
            res["id"] = time.time_ns()
            ss["result"] = res
            ss["effect_done"] = None
        except Exception as error:
            ss["result"] = None
            st.error(f"Could not process this video: {error}")
        finally:
            if in_path and os.path.exists(in_path):
                os.remove(in_path)
    if ss["result"] is not None:
        st.rerun()

# ------------------------------- RIGHT: result -------------------------------
with right:
    res = ss["result"]
    if res is None:
        if not run:
            st.markdown('<div class="pane-title">🎯 2 · Result</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="panel empty"><div class="ghost">🎞️</div>'
                "<p>Upload a video on the left and press <b>Detect</b>.<br>"
                "The verdict, the annotated video and a reaction appear here.</p></div>",
                unsafe_allow_html=True,
            )
    else:
        verdict = get_verdict(res, min_hits)
        n = max(res["analysed"], 1)
        fire_pct = res["fire_hits"] / n
        smoke_pct = res["smoke_hits"] / n

        st.markdown('<div class="pane-title">🎯 2 · Result</div>', unsafe_allow_html=True)

        if verdict == "fire":
            first = f" First seen at {res['first_fire']:.1f} s." if res["first_fire"] is not None else ""
            title, sub = "🔥 FIRE DETECTED", (
                f"Fire appears in {res['fire_hits']} of {res['analysed']} analyzed frames "
                f"({fire_pct:.0%}).{first}")
        elif verdict == "smoke":
            title, sub = "💨 SMOKE DETECTED", (
                f"No confirmed fire, but smoke appears in {res['smoke_hits']} of "
                f"{res['analysed']} analyzed frames ({smoke_pct:.0%}).")
        else:
            title, sub = "✅ ALL CLEAR", (
                "No confirmed smoke or fire. This is not a guarantee: the model can miss "
                "thin smoke or fire in poor lighting.")
        st.markdown(f'<div class="verdict {verdict}"><h2>{title}</h2><p>{sub}</p></div>',
                    unsafe_allow_html=True)

        react = verdict == "fire" or (verdict == "smoke" and react_smoke)
        meme = find_asset("fire_reaction") if react else (find_asset("all_clear") if verdict == "clear" else None)

        if meme is not None or react:
            v_col, m_col = st.columns([1.1, 0.9], gap="medium")
        else:
            v_col, m_col = st.container(), None

        with v_col:
            st.video(res["video_bytes"])
        if m_col is not None:
            with m_col:
                if meme is not None:
                    st.markdown(media_html(meme, sound, res["id"]), unsafe_allow_html=True)
                else:
                    st.markdown(
                        '<div class="react-card"><div class="big">🧯</div>'
                        "<p><b>Extinguisher on the way!</b></p></div>",
                        unsafe_allow_html=True)
                    st.caption("Add assets/fire_reaction.mp4 to show your own meme here.")

        if not res["playable"]:
            st.warning("This browser could not preview the result. Use the download button instead.")

        peak = max(res["peak_fire"], res["peak_smoke"])
        stats = [
            (res["analysed"], "Frames analyzed"),
            (res["fire_hits"], "Frames with fire"),
            (res["smoke_hits"], "Frames with smoke"),
            (f"{peak:.0%}", "Peak confidence"),
        ]
        st.markdown(
            '<div class="stats">' + "".join(f'<div class="stat"><b>{v}</b><span>{k}</span></div>'
                                           for v, k in stats) + "</div>",
            unsafe_allow_html=True)
        if res["truncated"]:
            st.caption(f"Only the first {res['limit_s']} s were analyzed. Processing took {res['elapsed']:.0f} s.")
        else:
            st.caption(f"Analyzed {res['seconds']:.0f} s of video in {res['elapsed']:.0f} s.")

        st.download_button("⬇️ Download annotated video", data=res["video_bytes"],
                           file_name="fire_smoke_detection.mp4", mime="video/mp4")

        if not res["timeline"].empty:
            with st.expander("📈 Detection timeline (confidence over time)"):
                st.line_chart(res["timeline"][["Fire", "Smoke"]], color=["#ff5a1f", "#8fa3b8"], height=220)

        # the foam blast plays once per result, not on every rerun
        effect_key = f"{res['id']}-{verdict}"
        if verdict == "fire" and foam and ss["effect_done"] != effect_key:
            st.markdown(foam_overlay_html(), unsafe_allow_html=True)
            ss["effect_done"] = effect_key

st.markdown(
    '<div class="footer">Educational computer-vision demo built with YOLOv12, OpenCV and Streamlit. '
    "It is not a certified fire alarm or safety system: never rely on it to detect a real fire.</div>",
    unsafe_allow_html=True,
)
