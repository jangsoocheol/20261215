"""
미니 통합 관제 센터 - 데이터 분석 (Streamlit)

GAS 웹앱의 버튼과 연결된다.
  카드의 [데이터 분석]   -> 주소?device=PICO1  : 피코별 분석
  위쪽 [전체 비교 분석]  -> 주소                : 4대 전체 비교

설정 (Streamlit Community Cloud > 앱 Settings > Secrets)
  SHEET_ID = "구글 시트 주소의 /d/ 와 /edit 사이 값"
  시트는 "링크가 있는 모든 사용자: 뷰어"로 공유해야 한다.
"""
import hmac
from datetime import datetime, time, timedelta
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from matplotlib import font_manager

DEVICES = ["PICO1", "PICO2", "PICO3", "PICO4"]
VARS = ["온도", "습도", "기압"]
UNITS = {"온도": "°C", "습도": "%", "기압": "hPa"}
COLORS = {"PICO1": "#2f9bff", "PICO2": "#ff8a3d", "PICO3": "#22b573", "PICO4": "#ff4f9a"}
LINE = {"온도": "#ef4444", "습도": "#2f9bff", "기압": "#16a34a"}
PAIRS = [("온도", "습도"), ("온도", "기압"), ("습도", "기압")]
KST = ZoneInfo("Asia/Seoul")
MAX_POINTS = 1500                 # 산점도는 점이 많으면 느려서 이 수만큼만 뽑아 그린다
MIN_ROWS = 10                     # 이보다 적으면 상관 분석을 하지 않는다
GAP = pd.Timedelta(minutes=5)     # 이보다 오래 끊기면 그래프 선을 잇지 않는다

st.set_page_config(page_title="미니 통합 관제 센터 · 데이터 분석", page_icon="📊", layout="wide")


# ---------- 한글 글꼴 (matplotlib 히트맵) ----------
def setup_font():
    for path in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf",   # packages.txt의 fonts-nanum
                 "C:/Windows/Fonts/malgun.ttf",
                 "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


HAS_FONT = setup_font()


def label(var):
    if HAS_FONT:
        return f"{var}({UNITS[var]})"
    return {"온도": "Temp", "습도": "Humidity", "기압": "Pressure"}[var] + f" ({UNITS[var]})"


def unit(v):
    return f"{v}({UNITS[v]})"


# ---------- 데이터 ----------
def sheet_id():
    try:
        return str(st.secrets.get("SHEET_ID", "")).strip()
    except Exception:
        return ""


@st.cache_data(ttl=60, show_spinner="시트에서 데이터를 불러오는 중...")
def load_sheet(sid):
    frames, errors = [], []
    for name in DEVICES:
        url = (f"https://docs.google.com/spreadsheets/d/{sid}/gviz/tq"
               f"?tqx=out:csv&headers=1&sheet={quote(name)}")
        try:
            raw = pd.read_csv(url)
        except Exception as e:
            errors.append(f"{name}: {e}")
            continue
        if raw.shape[1] < 4 or raw.empty:
            continue
        df = raw.iloc[:, :4].copy()
        df.columns = ["시각"] + VARS        # 열 이름이 아니라 순서로 읽는다
        df["장치"] = name
        frames.append(df)
    return frames, errors


def parse_time(col):
    """'2026-12-08 10:00:01' 형식과, 시트가 날짜로 바꾼 '2026. 12. 8 오후 3:33:41' 형식을 모두 읽는다"""
    text = col.astype(str).str.strip()
    out = pd.to_datetime(text, errors="coerce", format="%Y-%m-%d %H:%M:%S")
    ko = text.str.extract(r"(\d{4})\.\s*(\d{1,2})\.\s*(\d{1,2})\.?\s*(오전|오후)\s*(\d{1,2}):(\d{2}):(\d{2})")
    has = ko[0].notna() & out.isna()
    if has.any():
        k = ko[has].astype({0: int, 1: int, 2: int, 4: int, 5: int, 6: int})
        hour = k[4] % 12 + (k[3] == "오후") * 12
        out[has] = pd.to_datetime(dict(year=k[0], month=k[1], day=k[2], hour=hour, minute=k[5], second=k[6]))
    rest = out.isna()
    if rest.any():
        out[rest] = pd.to_datetime(text[rest], errors="coerce", format="mixed")
    return out


def clean(frames):
    if not frames:
        return pd.DataFrame(columns=["시각"] + VARS + ["장치"])
    df = pd.concat(frames, ignore_index=True)
    df["시각"] = parse_time(df["시각"])
    for v in VARS:
        df[v] = pd.to_numeric(df[v], errors="coerce")
    return df.dropna(subset=["시각"] + VARS).sort_values("시각").reset_index(drop=True)


def smooth(df, window):
    """장치별 이동 평균. window가 None이면 원본 그대로"""
    if not window or df.empty:
        return df
    parts = []
    for name, g in df.groupby("장치", sort=False):
        g = g.sort_values("시각").set_index("시각")
        s = g[VARS].rolling(window, center=True, min_periods=1).mean()
        s["장치"] = name
        parts.append(s.reset_index())
    return pd.concat(parts, ignore_index=True)


def with_gaps(df):
    """측정이 5분 넘게 끊긴 곳에 빈 줄을 넣어, 그래프 선이 그 사이를 잇지 않게 한다"""
    parts = []
    for name, g in df.groupby("장치", sort=False):
        g = g.sort_values("시각")
        cut = g["시각"].diff() > GAP
        if cut.any():
            blank = g.loc[cut, ["시각"]].copy()
            blank["시각"] -= pd.Timedelta(seconds=1)
            blank["장치"] = name
            g = pd.concat([g, blank]).sort_values("시각")
        parts.append(g)
    return pd.concat(parts, ignore_index=True) if parts else df


def sample(df):
    return df.sample(MAX_POINTS, random_state=0).sort_values("시각") if len(df) > MAX_POINTS else df


# ---------- 그래프 ----------
def band_axis(series, slot, minimum):
    """세 값을 한 그래프에서 위·가운데·아래 띠로 나눠 그리기 위한 세로축 범위"""
    lo, hi = float(series.min()), float(series.max())
    span = max(hi - lo, minimum)
    mid = (lo + hi) / 2
    lo, hi = mid - span / 2, mid + span / 2
    pad = {"top": (2.4, .3), "mid": (1.35, 1.35), "bottom": (.3, 2.4)}[slot]
    return [lo - pad[0] * span, hi + pad[1] * span]


def combined_chart(df):
    """온도(위)·습도(가운데)·기압(아래)을 한 그래프에. 축이 겹치지 않게 띠로 나눈다"""
    df = with_gaps(df)
    fig = go.Figure()
    axes = {"온도": "y", "습도": "y2", "기압": "y3"}
    for v in VARS:
        fig.add_trace(go.Scatter(x=df["시각"], y=df[v], name=unit(v), yaxis=axes[v], mode="lines",
                                 line=dict(color=LINE[v], width=2),
                                 hovertemplate="%{y:.2f} " + UNITS[v]))
    data = df.dropna(subset=VARS)

    def axis(v, slot, minimum, fmt, **kw):
        return dict(title=dict(text=unit(v), font=dict(color=LINE[v])), tickfont=dict(color=LINE[v]),
                    range=band_axis(data[v], slot, minimum), showgrid=False, zeroline=False,
                    tickformat=fmt, nticks=4, **kw)

    fig.update_layout(
        height=520, hovermode="x unified", margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(domain=[0, .86], showgrid=True, gridcolor="#f1f5f9"),
        yaxis=axis("온도", "top", .6, ".1f"),
        yaxis2=axis("습도", "mid", 3, ".0f", overlaying="y", side="right", anchor="x"),
        yaxis3=axis("기압", "bottom", .4, ".1f", overlaying="y", side="right", anchor="free", position=.95),
        legend=dict(orientation="h", y=1.08, x=0), plot_bgcolor="white")
    return fig


def pair_scatter(df, x, y, colorbar):
    """두 값의 산점도 + 추세선. 점 색은 측정 순서"""
    d = sample(df).copy()
    d["경과(분)"] = (d["시각"] - df["시각"].min()).dt.total_seconds() / 60
    fig = px.scatter(d, x=x, y=y, color="경과(분)", color_continuous_scale="Viridis",
                     labels={x: unit(x), y: unit(y)}, hover_data={"시각": "|%H:%M:%S", "경과(분)": False})
    fig.update_traces(marker=dict(size=6, opacity=.7))
    if df[x].nunique() > 1:
        a, b = np.polyfit(df[x], df[y], 1)
        xs = np.linspace(df[x].min(), df[x].max(), 2)
        fig.add_trace(go.Scatter(x=xs, y=a * xs + b, mode="lines", showlegend=False, hoverinfo="skip",
                                 line=dict(color="#111827", width=2, dash="dash")))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      title=dict(text=f"{x} – {y}", x=0),
                      coloraxis_showscale=colorbar, coloraxis_colorbar=dict(title="경과(분)"))
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
    return fig


# 히트맵 색: 밝은 파랑(-1) - 흰색(0) - 밝은 빨강(+1)
BRIGHT = matplotlib.colors.LinearSegmentedColormap.from_list(
    "bright", ["#60a5fa", "#bfdbfe", "#ffffff", "#fecaca", "#f87171"])


def heatmap(df, title):
    corr = df[VARS].corr().rename(index=label, columns=label)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    sns.heatmap(corr, annot=True, fmt=".2f", vmin=-1, vmax=1, cmap=BRIGHT, square=True, linewidths=2, linecolor="white",
                annot_kws=dict(color="#1f2937", fontsize=12),
                cbar_kws=dict(shrink=.8), ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def strength(r):
    if np.isnan(r):
        return "계산할 수 없음"
    word = "강한" if abs(r) >= .7 else "뚜렷한" if abs(r) >= .4 else "약한"
    return f"{word} {'양(+)의' if r > 0 else '음(-)의'} 상관"


def corr_note(df):
    c = df[VARS].corr()
    return "\n".join(f"- **{a}–{b}**: r = {c.loc[a, b]:.2f}, {strength(c.loc[a, b])}"
                     for a, b in PAIRS if not np.isnan(c.loc[a, b]))


# ---------- 화면: 머리말 ----------
st.markdown("<style>@import url('https://fonts.googleapis.com/css2?family=Gaegu:wght@700&display=swap');"
            ".block-container{padding-top:3rem!important}"   # 제목 위 여백 줄이기
            ".st-key-chat{background:#fffbe0;border:1px solid #f6e27a!important;border-radius:12px}"   # AI 분석 칸: 연노랑
            ".st-key-chat_box{background:#fff;border-radius:10px}"   # 대화창 안쪽: 흰색
            "</style>",
            unsafe_allow_html=True)
GAS_URL = "여기에_GAS_웹앱_주소"   # 관제 센터 웹앱 주소 (…/exec). Secrets에 GAS_URL을 넣으면 그 값을 써요
try:
    GAS_URL = str(st.secrets.get("GAS_URL", GAS_URL)).strip()
except Exception:
    pass

back_col, title_col, _ = st.columns([2, 6, 2], vertical_alignment="center")
if GAS_URL.startswith("http"):
    back_col.markdown(
        f"<a href='{GAS_URL}' target='_top' style='display:inline-block;padding:6px 12px;border-radius:10px;"
        "background:#e8f0ff;color:#1e3a8a;font-weight:700;text-decoration:none;white-space:nowrap;"
        "box-shadow:3px 3px 0 #86a3dc'>← 관제 센터</a>",
        unsafe_allow_html=True)
title_box = title_col.empty()   # 제목은 보기 선택이 정해진 뒤에 채워요


def show_title(text):
    title_box.markdown(
        "<div style=\"text-align:center;font-family:'Gaegu',cursive;font-size:2.6rem;font-weight:700;line-height:1.4;margin:0 0 8px\">"
        "<span style='background:linear-gradient(90deg,#ef4444,#f97316,#eab308,#22c55e,#3b82f6,#6366f1,#a855f7);"
        f"-webkit-background-clip:text;background-clip:text;color:transparent;display:inline-block;padding:.15em .1em'>{text}</span></div>",
        unsafe_allow_html=True)


show_title("데이터 분석")

sid = sheet_id()
if not sid:
    st.error("구글 시트가 아직 연결되지 않았어요.")
    st.markdown(
        "1. Streamlit Community Cloud에서 이 앱의 **⋮ → Settings → Secrets**를 여세요.\n"
        "2. `SHEET_ID = \"시트 ID\"` 한 줄을 넣고 저장하세요. 시트 ID는 시트 주소의 "
        "`/d/`와 `/edit` 사이 값이에요.\n"
        "3. 시트 공유가 **링크가 있는 모든 사용자: 뷰어**인지 확인하세요.\n"
        "4. 1분쯤 뒤에 이 페이지를 새로 고침하세요.")
    st.stop()

frames, errors = load_sheet(sid)
if errors:
    st.warning("일부 탭을 읽지 못했어요. 시트 공유(링크가 있는 모든 사용자: 뷰어)와 탭 이름을 확인하세요.\n\n"
               + "\n".join(errors))
data = clean(frames)
if data.empty:
    st.info("시트에 아직 데이터가 없어요. 피코가 측정을 시작하면 여기에 나타나요.")
    st.stop()

param = st.query_params.get("device", "")
ALL = "전체 비교"
choice = st.segmented_control("보기", DEVICES + [ALL], default=param if param in DEVICES else ALL,
                              required=True, label_visibility="collapsed", width="stretch", key="view")
device = choice if choice in DEVICES else None
mode = "피코별 분석" if device else "전체 비교 분석"
show_title(f"{device} 데이터 분석" if device else "전체 비교 분석")

if device:
    st.query_params["device"] = device
elif "device" in st.query_params:
    del st.query_params["device"]


# ---------- 기간 선택 (GAS 웹앱의 CSV 다운로드와 같은 방식) ----------
def period_picker(key):
    own = data[data["장치"] == device] if device else data
    base = own["시각"].max().date() if not own.empty else datetime.now(KST).date()
    with st.container(border=True):
        c = st.columns([4, 4, 2, 3], vertical_alignment="bottom")
        first = c[0].datetime_input("시작", datetime.combine(base, time(0, 0)),
                                    step=timedelta(minutes=1), format="YYYY-MM-DD", key=f"s_{key}")
        live = c[2].toggle("현재까지", value=True, key=f"live_{key}",
                           help="켜 두면 끝 시각과 관계없이 가장 최근 기록까지 보여 줘요.")
        last = c[1].datetime_input("끝", datetime.combine(base, time(23, 59)),
                                   step=timedelta(minutes=1), format="YYYY-MM-DD", key=f"e_{key}",
                                   disabled=live)
        smooth_label = c[3].radio("그래프 선", ["원본", "1분 평균"], index=1,
                                  horizontal=True, key=f"m_{key}",
                                  help="이동 평균으로 잔떨림을 줄여요. 분석 값(통계, 상관)은 원본으로 계산해요.")
    first = first or datetime.min
    last = datetime.max if live or last is None else last + timedelta(seconds=59)
    if last < first:
        st.error("끝 시각이 시작 시각보다 앞서요. 기간을 다시 골라 주세요.")
        st.stop()
    window = {"원본": None, "1분 평균": "60s"}[smooth_label]
    return first, last, window


def period_text(df):
    return f"{df['시각'].min():%m-%d %H:%M} ~ {df['시각'].max():%m-%d %H:%M}"


def no_data():
    st.warning("선택한 기간에 데이터가 없어요. 시작 날짜를 바꿔 보세요.")
    st.stop()


# =====================================================================
# Gemini 대화 분석 (전체 비교 화면 오른쪽, 강사 전용)
# =====================================================================
MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]   # 빠른 모델 먼저. 한도에 걸리면 다음 모델
MAX_TRIES = 5                                             # 암호를 이만큼 틀리면 이 접속에서는 잠근다

st.markdown("""<style>
  /* 대화창이 스크롤을 따라 오른쪽에 붙어 있게 */
  div[data-testid="stColumn"]:has(.st-key-chat) { align-self: stretch; }
  div[data-testid="stColumn"] > div > div:has(> .st-key-chat),
  div[data-testid="stColumn"] > div > .st-key-chat { position: sticky; top: 3.5rem; z-index: 2; }
</style>""", unsafe_allow_html=True)


def secret(key):
    try:
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


def data_context(view, present):
    """AI에게 넘길 데이터: 장치별 요약, 상관계수, 시간 평균값 표"""
    span = (view["시각"].max() - view["시각"].min()).total_seconds() / 60
    step = max(1, int(np.ceil(span / 240)))            # 장치당 최대 약 240줄
    lines = [f"기간: {period_text(view)} (측정 간격 약 10초, 아래 표는 {step}분 평균)", "",
             "[장치별 요약] 장치,항목,평균,최솟값,최댓값,표준편차"]
    for name in present:
        own = view[view["장치"] == name]
        for v in VARS:
            x = own[v]
            lines.append(f"{name},{unit(v)},{x.mean():.2f},{x.min():.2f},{x.max():.2f},{x.std():.2f}")
    lines += ["", "[장치별 상관계수] 장치,온도-습도,온도-기압,습도-기압"]
    for name in present:
        c = view[view["장치"] == name][VARS].corr()
        lines.append(f"{name}," + ",".join(f"{c.loc[a, b]:.2f}" for a, b in PAIRS))
    table = (view.set_index("시각").groupby("장치")[VARS].resample(f"{step}min").mean()
             .dropna().round(2).reset_index())
    lines += ["", f"[{step}분 평균 데이터] 장치,시각,온도(°C),습도(%),기압(hPa)"]
    lines += [f"{r.장치},{r.시각:%m-%d %H:%M},{r.온도},{r.습도},{r.기압}" for r in table.itertuples()]
    return "\n".join(lines)


SYSTEM = """너는 교사 연수에서 센서 데이터를 함께 해석하는 데이터 분석 도우미야.
피코 2 W 4대(PICO1~PICO4)가 BME280 센서로 온도, 습도, 기압을 약 10초마다 측정해 구글 시트에 저장했어.
장치마다 놓인 장소가 다르지만, 장소 정보는 데이터에 없어.

규칙:
- 한국어로, 교사가 이해하기 쉽게 간결하게 답해. 필요하면 짧은 목록이나 표를 써.
- 아래 데이터에 있는 값과 시각을 근거로 들어. 데이터에 없는 사실은 지어내지 마.
- 원인을 짐작할 때는 '추정'이라고 밝혀. 상관관계를 원인으로 단정하지 마.
- 같은 건물 안이라면 실제 기압은 거의 같으므로, 장치 간 기압 차이는 대부분 센서 편차일 수 있어.
- 데이터 밖의 질문이면 짧게 답하고 데이터 분석으로 돌아와.

[데이터]
"""


def ask_gemini(history, context):
    """대화 기록을 보내고 답을 조각조각 돌려준다. 첫 모델이 한도에 걸리면 다음 모델로"""
    from google import genai
    from google.genai import errors, types
    client = genai.Client(api_key=secret("GEMINI_API_KEY"))
    contents = [types.Content(role="user" if m["role"] == "user" else "model",
                              parts=[types.Part.from_text(text=m["content"])]) for m in history]
    config = types.GenerateContentConfig(system_instruction=SYSTEM + context, max_output_tokens=1500,
                                         thinking_config=types.ThinkingConfig(thinking_level="low"))   # 생각을 줄여 빨리 답하게
    models = [secret("GEMINI_MODEL")] if secret("GEMINI_MODEL") else MODELS
    for i, model in enumerate(models):
        try:
            for chunk in client.models.generate_content_stream(model=model, contents=contents, config=config):
                if chunk.text:
                    yield chunk.text
            return
        except errors.APIError as e:
            if e.code in (404, 429, 500, 503) and i + 1 < len(models):
                continue      # 다음 모델로 다시 시도
            raise


def error_text(e):
    code = getattr(e, "code", None)
    if code in (400, 401, 403):
        return "API 키를 확인해 주세요. Secrets의 GEMINI_API_KEY가 맞는지 보세요."
    if code == 429:
        return "Gemini 사용 한도에 걸렸어요. 1분쯤 뒤에 다시 물어보세요."
    if code == 404:
        return "모델 이름을 찾지 못했어요. Secrets에 GEMINI_MODEL을 넣어 다른 모델을 지정해 보세요."
    return f"답을 받지 못했어요. 잠시 뒤에 다시 시도해 주세요. ({type(e).__name__})"


def chat_panel(view, present):
    with st.container(border=True, key="chat"):
        st.markdown("#### 🤖 AI와 함께하는 분석")
        if not secret("GEMINI_API_KEY") or not secret("CHAT_PASSWORD"):
            st.caption("강사용 기능이에요. Secrets에 GEMINI_API_KEY와 CHAT_PASSWORD를 넣으면 켜져요.")
            return
        ss = st.session_state
        ss.setdefault("chat_ok", False)
        ss.setdefault("chat_fails", 0)
        ss.setdefault("messages", [])

        if not ss.chat_ok:
            if ss.chat_fails >= MAX_TRIES:
                st.error("암호를 여러 번 틀렸어요. 페이지를 새로 고침한 뒤 다시 시도하세요.")
                return
            with st.form("chat_login", border=False):
                code = st.text_input("암호", type="password", placeholder="암호를 입력하세요",
                                     label_visibility="collapsed")
                if st.form_submit_button("대화 시작", use_container_width=True):
                    if hmac.compare_digest(code, secret("CHAT_PASSWORD")):
                        ss.chat_ok = True
                        st.rerun()
                    ss.chat_fails += 1
                    st.error("암호가 맞지 않아요.")
            return

        box = st.container(height=280, key="chat_box")
        with box:
            for m in ss.messages:
                with st.chat_message(m["role"], avatar="🧑‍🏫" if m["role"] == "user" else "🤖"):
                    st.markdown(m["content"])

        prompt = st.chat_input("데이터에 대해 물어보세요")

        if st.button("대화 지우기", use_container_width=True):
            ss.messages = []
            st.rerun()

        if prompt:
            ss.messages.append({"role": "user", "content": prompt})
            with box:
                with st.chat_message("user", avatar="🧑‍🏫"):
                    st.markdown(prompt)
                with st.chat_message("assistant", avatar="🤖"):
                    try:
                        answer = st.write_stream(ask_gemini(ss.messages[-12:], data_context(view, present)))
                    except Exception as e:
                        answer = None
                        st.error(error_text(e))
            if answer:
                ss.messages.append({"role": "assistant", "content": answer})
                st.rerun()
            else:
                ss.messages.pop()      # 실패한 질문은 기록에서 빼고, 오류 안내는 화면에 남긴다


# =====================================================================
# 피코별 분석
# =====================================================================
if mode == "피코별 분석":
    start, end, window = period_picker(device)
    view = data[(data["장치"] == device) & (data["시각"] >= start) & (data["시각"] <= end)]
    if view.empty:
        no_data()
    st.caption(f"{period_text(view)} · {len(view):,}개 측정")

    last = view.iloc[-1]
    cols = st.columns(3)
    for col, v in zip(cols, VARS):
        diff = last[v] - view[v].mean()
        col.metric(f"최근 {v}", f"{last[v]:.1f} {UNITS[v]}", f"평균보다 {diff:+.1f}",
                   delta_color="off", delta_arrow="off")

    st.markdown("#### 📈 시간에 따른 변화")
    st.plotly_chart(combined_chart(smooth(view, window)), use_container_width=True)
    st.caption("온도는 위, 습도는 가운데, 기압은 아래에 그렸어요. 범례를 누르면 선을 숨기거나 다시 보여 줘요.")

    st.divider()
    st.markdown("#### 🔍 Pair Plot")
    if len(view) < MIN_ROWS:
        st.info(f"데이터가 {MIN_ROWS}개 이상일 때 산점도와 히트맵을 보여 줘요. 기간을 넓혀 보세요.")
    else:
        st.caption("점 하나가 측정 한 번이에요. 점 색은 측정 순서로, 어두울수록 처음이에요. 점선은 추세선이에요.")
        cols = st.columns(3)
        for i, (col, (x, y)) in enumerate(zip(cols, PAIRS)):
            col.plotly_chart(pair_scatter(view, x, y, colorbar=(i == 2)), use_container_width=True)
        if len(view) > MAX_POINTS:
            st.caption(f"점이 많아서 {MAX_POINTS:,}개를 무작위로 뽑아 그렸어요. 추세선은 전체 데이터로 계산했어요.")

        st.divider()
        st.markdown("#### 🟥 상관 히트맵")
        st.caption("1에 가까우면 함께 오르고, -1에 가까우면 반대로 움직여요.")
        c1, c2 = st.columns([2, 3])
        with c1:
            st.pyplot(heatmap(view, device), use_container_width=True)
        with c2:
            st.markdown("**읽는 법**")
            st.markdown(corr_note(view))

    st.divider()
    st.markdown("#### 📋 요약 통계")
    stats = view[VARS].describe().T[["mean", "std", "min", "50%", "max"]]
    stats.columns = ["평균", "표준편차", "최솟값", "중앙값", "최댓값"]
    stats.index = [unit(v) for v in VARS]
    st.dataframe(stats.style.format("{:.2f}"), use_container_width=True)

# =====================================================================
# 전체 비교 분석
# =====================================================================
else:
    main_col, chat_col = st.columns([7, 3], gap="medium")
    with main_col:
        start, end, window = period_picker("ALL")
        view = data[(data["시각"] >= start) & (data["시각"] <= end)]
        if view.empty:
            no_data()
        counts = view["장치"].value_counts().reindex(DEVICES, fill_value=0)
        st.caption(f"{period_text(view)} · " + " · ".join(f"{n} {c:,}개" for n, c in counts.items()))
        present = [n for n in DEVICES if counts[n]]
        # 한눈에 보기: 장치별 요약 표
        st.markdown("#### 🧭 한눈에 보기")
        summary = pd.DataFrame({
            "평균 온도(°C)": view.groupby("장치")["온도"].mean(),
            "최저~최고 온도(°C)": view.groupby("장치")["온도"].agg(lambda x: f"{x.min():.1f} ~ {x.max():.1f}"),
            "평균 습도(%)": view.groupby("장치")["습도"].mean(),
            "평균 기압(hPa)": view.groupby("장치")["기압"].mean(),
            "측정 개수": view.groupby("장치").size(),
        }).reindex(present)
        styled = (summary.rename_axis("장치").reset_index().style.hide(axis="index")
                  .format({"평균 온도(°C)": "{:.1f}", "평균 습도(%)": "{:.0f}", "평균 기압(hPa)": "{:.1f}",
                           "측정 개수": "{:,}"})
                  .highlight_max(subset=["평균 온도(°C)", "평균 습도(%)"], color="#ffe4cc")
                  .highlight_min(subset=["평균 온도(°C)", "평균 습도(%)"], color="#dbeafe")
                  .set_table_attributes('class="summary-table"'))
        st.markdown("""<style>
          .summary-table { width: 100%; border-collapse: collapse; font-size: 15px; }
          .summary-table th, .summary-table td { text-align: center !important; padding: 8px 6px;
            border: 1px solid #e5e7eb; }
          .summary-table th { background: #f8fafc; font-weight: 600; }
        </style>""" + styled.to_html(), unsafe_allow_html=True)
        st.caption("주황색은 가장 높은 값, 파란색은 가장 낮은 값이에요. 기압 차이는 대부분 센서마다 다른 편차예요.")

        # ③ 시간 변화 비교: 항목마다 따로 그린다
        g = with_gaps(smooth(view, window))
        for v in VARS:
            with st.container(border=True):
                st.markdown(f"#### {dict(온도='🌡️', 습도='💧', 기압='🧭')[v]} {unit(v)}")
                fig = go.Figure()
                for name in present:
                    own = g[g["장치"] == name]
                    fig.add_trace(go.Scatter(x=own["시각"], y=own[v], name=name, mode="lines",
                                             line=dict(color=COLORS[name], width=2),
                                             hovertemplate=f"{name} %{{y:.2f}} {UNITS[v]}<extra></extra>"))
                fig.update_layout(height=330, hovermode="x unified", plot_bgcolor="white",
                                  margin=dict(l=10, r=10, t=10, b=10),
                                  yaxis=dict(title=unit(v), tickformat=".1f" if v != "습도" else ".0f"),
                                  legend=dict(orientation="h", y=1.12, x=0))
                fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
                fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
                st.plotly_chart(fig, use_container_width=True, key=f"all_{v}")
        st.caption("범례의 장치 이름을 누르면 그 장치를 숨기거나 다시 보여 줘요. 두 번 누르면 그 장치만 보여요.")

    with chat_col:
        chat_panel(view, present)
