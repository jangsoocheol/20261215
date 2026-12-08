"""
미니 통합 관제 센터 - 데이터 분석 (Streamlit)

GAS 웹앱의 버튼과 연결된다.
  카드의 [데이터 분석]   -> 주소?device=PICO1  : 피코별 분석
  위쪽 [전체 비교 분석]  -> 주소                : 4대 전체 비교

설정 (Streamlit Community Cloud > 앱 Settings > Secrets)
  SHEET_ID = "구글 시트 주소의 /d/ 와 /edit 사이 값"
  시트는 "링크가 있는 모든 사용자: 뷰어"로 공유해야 한다.
"""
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
from plotly.subplots import make_subplots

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
JUMP = {"온도": 0.8, "습도": 5.0}  # 1분 사이에 이만큼 변하면 '급변'으로 본다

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


def find_events(df):
    """1분 사이에 온도나 습도가 크게 변한 순간을 찾는다"""
    rows = []
    for name, g in df.groupby("장치"):
        g = g.sort_values("시각")[["시각"] + VARS]
        before = g.copy()
        before["시각"] = before["시각"] + pd.Timedelta(seconds=60)
        m = pd.merge_asof(g, before, on="시각", direction="backward",
                          tolerance=pd.Timedelta(seconds=20), suffixes=("", "_전"))
        for v, limit in JUMP.items():
            d = m[v] - m[v + "_전"]
            hit = m[d.abs() >= limit].assign(변화=d[d.abs() >= limit])
            if hit.empty:
                continue
            group = (hit["시각"].diff() > pd.Timedelta(minutes=3)).cumsum()
            for _, e in hit.groupby(group):
                change = e.loc[e["변화"].abs().idxmax(), "변화"]
                up = change > 0
                guess = {("습도", True): "입김, 가습, 사람이 가까이 옴?",
                         ("습도", False): "환기, 건조한 바람?",
                         ("온도", True): "햇빛, 난방, 손으로 만짐?",
                         ("온도", False): "창문·문 열림, 환기?"}[(v, up)]
                rows.append({"시각": e["시각"].iloc[0] - pd.Timedelta(seconds=60), "장치": name,
                             "변화": f"{v} {'급상승 ▲' if up else '급하강 ▼'}",
                             "1분 사이 변화": f"{change:+.1f} {UNITS[v]}", "짐작되는 원인": guess})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("시각").reset_index(drop=True)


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
    r = df[[x, y]].corr().iloc[0, 1]
    fig = px.scatter(d, x=x, y=y, color="경과(분)", color_continuous_scale="Viridis",
                     labels={x: unit(x), y: unit(y)}, hover_data={"시각": "|%H:%M:%S", "경과(분)": False})
    fig.update_traces(marker=dict(size=6, opacity=.7))
    if df[x].nunique() > 1:
        a, b = np.polyfit(df[x], df[y], 1)
        xs = np.linspace(df[x].min(), df[x].max(), 2)
        fig.add_trace(go.Scatter(x=xs, y=a * xs + b, mode="lines", showlegend=False, hoverinfo="skip",
                                 line=dict(color="#111827", width=2, dash="dash")))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="white",
                      title=dict(text=f"{x} – {y}<br><sup>상관계수 r = {r:.2f} · {strength(r)}</sup>", x=0),
                      coloraxis_showscale=colorbar, coloraxis_colorbar=dict(title="경과(분)"))
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
    return fig


def heatmap(df, title):
    corr = df[VARS].corr().rename(index=label, columns=label)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    sns.heatmap(corr, annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="RdBu_r", square=True,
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


CAUTION = ("💡 **해석할 때 주의할 점**  \n"
           "상관관계가 원인을 뜻하지는 않아요. 같은 시간에 함께 변했을 수도 있어요. "
           "측정 시간이 짧거나 값이 거의 변하지 않으면 상관계수가 커도 의미가 적어요.")


# ---------- 화면: 머리말 ----------
st.markdown(
    "<h1 style='text-align:center;margin:0'>📊 데이터 분석</h1>"
    "<p style='text-align:center;color:#6b7280;margin:0 0 8px'>미니 통합 관제 센터</p>",
    unsafe_allow_html=True)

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
modes = ["피코별 분석", "전체 비교 분석"]
with st.sidebar:
    st.header("설정")
    mode = st.radio("분석 종류", modes, index=0 if param in DEVICES else 1)
    device = None
    if mode == "피코별 분석":
        device = st.selectbox("장치", DEVICES, index=DEVICES.index(param) if param in DEVICES else 0)
    st.divider()
    if st.button("🔄 최신 데이터 불러오기", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption("시트는 1분마다 새로 읽어요. 바로 보려면 위 버튼을 누르세요.")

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
        smooth_label = c[3].radio("그래프 선", ["원본", "1분 평균", "5분 평균"], index=1,
                                  horizontal=True, key=f"m_{key}",
                                  help="이동 평균으로 잔떨림을 줄여요. 분석 값(통계, 상관)은 원본으로 계산해요.")
    first = first or datetime.min
    last = datetime.max if live or last is None else last + timedelta(seconds=59)
    if last < first:
        st.error("끝 시각이 시작 시각보다 앞서요. 기간을 다시 골라 주세요.")
        st.stop()
    window = {"원본": None, "1분 평균": "60s", "5분 평균": "300s"}[smooth_label]
    return first, last, window


def period_text(df):
    return f"{df['시각'].min():%m-%d %H:%M} ~ {df['시각'].max():%m-%d %H:%M}"


def no_data():
    st.warning("선택한 기간에 데이터가 없어요. 시작 날짜를 바꿔 보세요.")
    st.stop()


# =====================================================================
# 피코별 분석
# =====================================================================
if mode == "피코별 분석":
    st.subheader(f"{device} 데이터 분석")
    start, end, window = period_picker(device)
    view = data[(data["장치"] == device) & (data["시각"] >= start) & (data["시각"] <= end)]
    if view.empty:
        no_data()
    st.caption(f"{period_text(view)} · {len(view):,}개 측정")

    last = view.iloc[-1]
    cols = st.columns(4)
    for col, v in zip(cols, VARS):
        diff = last[v] - view[v].mean()
        col.metric(f"최근 {v}", f"{last[v]:.1f} {UNITS[v]}", f"평균보다 {diff:+.1f}",
                   delta_color="off", delta_arrow="off")
    cols[3].metric("측정 개수", f"{len(view):,}개", f"마지막 {last['시각']:%H:%M:%S}",
                   delta_color="off", delta_arrow="off")

    st.markdown("#### 📈 시간에 따른 변화")
    st.plotly_chart(combined_chart(smooth(view, window)), use_container_width=True)
    st.caption("온도는 위, 습도는 가운데, 기압은 아래에 그렸어요. 범례를 누르면 선을 숨기거나 다시 보여 줘요.")

    st.divider()
    st.markdown("#### 🔍 산점도")
    if len(view) < MIN_ROWS:
        st.info(f"데이터가 {MIN_ROWS}개 이상일 때 산점도와 히트맵을 보여 줘요. 기간을 넓혀 보세요.")
    else:
        st.caption("점 하나가 측정 한 번이에요. 점 색은 측정 순서로, 어두울수록 처음이에요. 점선은 추세선이에요.")
        cols = st.columns(3)
        for i, (col, (x, y)) in enumerate(zip(cols, PAIRS)):
            col.plotly_chart(pair_scatter(view, x, y, colorbar=(i == 2)), use_container_width=True)
        if len(view) > MAX_POINTS:
            st.caption(f"점이 많아서 {MAX_POINTS:,}개를 무작위로 뽑아 그렸어요. 상관계수는 전체 데이터로 계산했어요.")

        st.divider()
        st.markdown("#### 🟥 상관 히트맵")
        st.caption("1에 가까우면 함께 오르고, -1에 가까우면 반대로 움직여요.")
        c1, c2 = st.columns([2, 3])
        with c1:
            st.pyplot(heatmap(view, device), use_container_width=True)
        with c2:
            st.markdown("**읽는 법**")
            st.markdown(corr_note(view))
            st.info(CAUTION)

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
    st.subheader("4대 전체 비교 분석")
    start, end, window = period_picker("ALL")
    view = data[(data["시각"] >= start) & (data["시각"] <= end)]
    if view.empty:
        no_data()
    counts = view["장치"].value_counts().reindex(DEVICES, fill_value=0)
    st.caption(f"{period_text(view)} · " + " · ".join(f"{n} {c:,}개" for n, c in counts.items()))
    present = [n for n in DEVICES if counts[n]]
    smooth_view = smooth(view, window or "60s")

    # ① 지금 상태: 장치별 최근 값 + 온도 추이 미니 그래프
    st.markdown("#### 🌡️ 장치별 최근 상태")
    cols = st.columns(4)
    for col, name in zip(cols, DEVICES):
        own = view[view["장치"] == name]
        if own.empty:
            col.metric(name, "데이터 없음", border=True)
            continue
        r = own.iloc[-1]
        trend = smooth_view[smooth_view["장치"] == name]["온도"]
        trend = trend.iloc[:: max(1, len(trend) // 60)].round(2).tolist()
        col.metric(name, f"{r['온도']:.1f} °C", f"습도 {r['습도']:.0f}% · {r['기압']:.1f} hPa",
                   delta_color="off", delta_arrow="off", chart_data=trend, chart_type="area",
                   border=True, help=f"마지막 기록 {r['시각']:%m-%d %H:%M:%S}. 그래프는 기간 동안의 온도 변화")

    # ② 한눈에 요약
    means = view.groupby("장치")[VARS].mean().reindex(present)
    spread = view.groupby("장치")["온도"].agg(lambda s: s.max() - s.min()).reindex(present)
    events = find_events(view)
    st.markdown("#### 🧭 한눈에 보기")
    lines = [
        f"🔥 **가장 따뜻한 곳**: {means['온도'].idxmax()} (평균 {means['온도'].max():.1f}°C)  ·  "
        f"❄️ **가장 서늘한 곳**: {means['온도'].idxmin()} (평균 {means['온도'].min():.1f}°C)",
        f"💧 **가장 습한 곳**: {means['습도'].idxmax()} (평균 {means['습도'].max():.0f}%)  ·  "
        f"🌵 **가장 건조한 곳**: {means['습도'].idxmin()} (평균 {means['습도'].min():.0f}%)",
        f"🎢 **온도 변화가 가장 컸던 곳**: {spread.idxmax()} (최고–최저 {spread.max():.1f}°C)",
        f"⚡ **급변 순간**: {len(events)}번 (아래 '급변 순간 찾기' 참고)",
    ]
    if len(present) > 1:
        gap = means["기압"].max() - means["기압"].min()
        lines.append(f"🧪 **기압 평균 차이**: {gap:.2f} hPa. 같은 건물 안이라면 실제 기압은 거의 같아서, "
                     "이 차이는 대부분 **센서마다 다른 편차**예요.")
    st.info("\n\n".join(lines))

    # ③ 시간 변화 비교
    st.markdown("#### 📈 시간에 따른 변화 비교")
    g = with_gaps(smooth(view, window))
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=.05,
                        subplot_titles=[unit(v) for v in VARS])
    for name in present:
        own = g[g["장치"] == name]
        for i, v in enumerate(VARS):
            fig.add_trace(go.Scatter(x=own["시각"], y=own[v], name=name, legendgroup=name,
                                     showlegend=(i == 0), mode="lines",
                                     line=dict(color=COLORS[name], width=2),
                                     hovertemplate=f"{name} %{{y:.2f}} {UNITS[v]}<extra></extra>"),
                          row=i + 1, col=1)
    fig.update_layout(height=720, hovermode="x unified", plot_bgcolor="white",
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.06, x=0))
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("범례의 장치 이름을 누르면 그 장치를 숨기거나 다시 보여 줘요. 두 번 누르면 그 장치만 보여요.")

    # ④ 시간대별 지도
    st.divider()
    st.markdown("#### 🗺️ 시간대별 지도")
    hours = (view["시각"].max() - view["시각"].min()).total_seconds() / 3600
    step = next((m for m in [5, 10, 15, 30, 60, 120, 240] if hours * 60 / m <= 30), 360)
    var = st.radio("항목", VARS, horizontal=True, key="map_var")
    grid = (view.assign(구간=view["시각"].dt.floor(f"{step}min"))
            .pivot_table(index="장치", columns="구간", values=var, aggfunc="mean").reindex(present))
    fig = px.imshow(grid, aspect="auto", text_auto=".1f" if var != "습도" else ".0f",
                    color_continuous_scale={"온도": "RdYlBu_r", "습도": "Blues", "기압": "Greens"}[var],
                    labels=dict(color=unit(var), x="", y=""))
    fig.update_xaxes(tickformat="%H:%M")
    fig.update_layout(height=120 + 60 * len(present), margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"{step}분 단위 평균이에요. 색이 진할수록 값이 커요. 같은 시각에 장치끼리 어떻게 달랐는지 비교해 보세요.")

    # ⑤ 급변 순간
    st.divider()
    st.markdown("#### ⚡ 급변 순간 찾기")
    st.caption(f"1분 사이에 온도가 {JUMP['온도']}°C 이상, 또는 습도가 {JUMP['습도']:.0f}%p 이상 변한 순간이에요.")
    if events.empty:
        st.write("선택한 기간에는 급하게 변한 순간이 없어요.")
    else:
        st.dataframe(events.assign(시각=events["시각"].dt.strftime("%m-%d %H:%M")),
                     hide_index=True, use_container_width=True)
        st.caption("원인은 데이터만 보고 짐작한 것이에요. 실제로 무슨 일이 있었는지 함께 기록해 두면 좋아요.")

    # ⑥ 장치별 평균과 범위
    st.divider()
    st.markdown("#### 📊 장치별 평균과 범위")
    cols = st.columns(3)
    for col, v in zip(cols, VARS):
        s = view.groupby("장치")[v].agg(["mean", "min", "max"]).reindex(present)
        fig = go.Figure()
        for name in present:
            fig.add_trace(go.Scatter(
                x=[s.loc[name, "min"], s.loc[name, "max"]], y=[name, name], mode="lines",
                line=dict(color=COLORS[name], width=8), opacity=.35, showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(
                x=[s.loc[name, "mean"]], y=[name], mode="markers+text", text=[f"{s.loc[name, 'mean']:.1f}"],
                textposition="top center", marker=dict(color=COLORS[name], size=14), showlegend=False,
                hovertemplate=f"{name}<br>평균 %{{x:.2f}}<br>범위 {s.loc[name, 'min']:.1f}~"
                              f"{s.loc[name, 'max']:.1f} {UNITS[v]}<extra></extra>"))
        fig.update_layout(title=unit(v), height=300, margin=dict(l=10, r=10, t=40, b=10),
                          plot_bgcolor="white", yaxis=dict(autorange="reversed"))
        fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
        col.plotly_chart(fig, use_container_width=True)
    st.caption("큰 점은 평균, 옅은 막대는 최솟값부터 최댓값까지의 범위예요. "
               "장치 사이의 차이에는 장소의 차이와 센서 편차가 함께 들어 있어요.")
