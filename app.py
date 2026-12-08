"""
미니 통합 관제 센터 - 데이터 분석 (Streamlit)

GAS 웹앱의 버튼과 연결된다.
  카드의 [데이터 분석]   -> 주소?device=PICO1  : 피코별 분석
  위쪽 [전체 비교 분석]  -> 주소                : 4대 전체 비교

설정 (Streamlit Community Cloud > App settings > Secrets)
  SHEET_ID = "구글 시트 주소의 /d/ 와 /edit 사이 값"
  시트는 "링크가 있는 모든 사용자: 뷰어"로 공유해야 한다.
  SHEET_ID가 없으면 가상 데이터로 화면을 보여 준다.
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

DEVICES = ["PICO1", "PICO2", "PICO3", "PICO4"]
VARS = ["온도", "습도", "기압"]
UNITS = {"온도": "°C", "습도": "%", "기압": "hPa"}
COLORS = {"PICO1": "#2f9bff", "PICO2": "#ff8a3d", "PICO3": "#22b573", "PICO4": "#ff4f9a"}
KST = ZoneInfo("Asia/Seoul")
MAX_POINTS = 1500   # pair plot은 점이 많으면 느려서 이 수만큼만 뽑아 그린다
MIN_ROWS = 10       # 이보다 적으면 상관 분석을 하지 않는다

st.set_page_config(page_title="미니 통합 관제 센터 · 데이터 분석", page_icon="📊", layout="wide")


# ---------- 한글 글꼴 (matplotlib) ----------
def setup_font():
    candidates = [
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",    # packages.txt의 fonts-nanum
        "C:/Windows/Fonts/malgun.ttf",                          # 윈도우에서 실행할 때
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",           # 맥에서 실행할 때
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


HAS_FONT = setup_font()


def label(var):
    """글꼴이 없으면 그림 안의 글자를 영어로 쓴다."""
    if HAS_FONT:
        return f"{var}({UNITS[var]})"
    return {"온도": "Temp", "습도": "Humidity", "기압": "Pressure"}[var] + f" ({UNITS[var]})"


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


@st.cache_data
def demo_data():
    """시트 연결 전 화면 확인용 가상 데이터 (최근 3시간, 10초 간격)"""
    rng = np.random.default_rng(7)
    n = 6 * 60 * 3   # 지금까지 3시간
    start = datetime.now(KST).replace(tzinfo=None, microsecond=0) - timedelta(seconds=10 * n)
    t = pd.date_range(start, periods=n, freq="10s")
    x = np.linspace(0, 1, n)
    frames = []
    for i, name in enumerate(DEVICES):
        temp = 20 + i * 0.6 + 2.5 * x + 0.4 * np.sin(x * 12 + i) + rng.normal(0, 0.12, n)
        hum = 52 - 1.8 * (temp - 20) + i * 2 + rng.normal(0, 0.6, n)
        pres = 1011.5 - 0.6 * x + i * 0.15 + rng.normal(0, 0.05, n)
        if i == 1:   # 입김을 분 것처럼 잠깐 습도와 온도가 오른다
            k = slice(n // 2, n // 2 + 12)
            hum[k] += 15
            temp[k] += 1.2
        frames.append(pd.DataFrame({"시각": t, "온도": temp, "습도": hum, "기압": pres, "장치": name}))
    return frames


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


# ---------- 화면: 머리말과 설정 ----------
st.markdown(
    "<h1 style='text-align:center;margin:0'>📊 데이터 분석</h1>"
    "<p style='text-align:center;color:#6b7280;margin:0 0 8px'>미니 통합 관제 센터</p>",
    unsafe_allow_html=True)

sid = sheet_id()
if sid:
    frames, errors = load_sheet(sid)
    if errors:
        st.warning("일부 탭을 읽지 못했어요. 시트 공유(링크가 있는 사용자: 뷰어)와 탭 이름을 확인하세요.\n\n"
                   + "\n".join(errors))
else:
    frames = demo_data()
    st.info("가상 데이터로 보여 주고 있어요. Secrets에 SHEET_ID를 넣으면 실제 시트를 읽어요.")
data = clean(frames)

# 주소의 ?device= 값으로 시작 화면을 정한다
param = st.query_params.get("device", "")
modes = ["피코별 분석", "전체 비교 분석"]

with st.sidebar:
    st.header("설정")
    mode = st.radio("분석 종류", modes, index=0 if param in DEVICES else 1)
    device = None
    if mode == "피코별 분석":
        device = st.selectbox("장치", DEVICES, index=DEVICES.index(param) if param in DEVICES else 0)

    now = datetime.now(KST).replace(tzinfo=None)   # 시트 시각은 한국 시간
    if mode == "전체 비교 분석":
        st.subheader("기간")
        quick = st.radio("범위", ["최근 10분", "최근 1시간", "오늘", "전체", "직접 선택"], index=2)
        if quick == "최근 10분":
            start, end = now - timedelta(minutes=10), now
        elif quick == "최근 1시간":
            start, end = now - timedelta(hours=1), now
        elif quick == "오늘":
            start, end = datetime.combine(now.date(), time.min), datetime.combine(now.date(), time.max)
        elif quick == "전체":
            start, end = datetime.min, datetime.max
        else:
            c1, c2 = st.columns(2)
            d1 = c1.date_input("시작 날짜", now.date())
            t1 = c2.time_input("시작 시각", time(0, 0), step=600)
            d2 = c1.date_input("끝 날짜", now.date())
            t2 = c2.time_input("끝 시각", time(23, 50), step=600)
            start = datetime.combine(d1, t1)
            end = datetime.combine(d2, t2) + timedelta(seconds=599)

    st.divider()
    if st.button("🔄 최신 데이터 불러오기", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption("시트는 1분마다 새로 읽어요. 바로 보려면 위 버튼을 누르세요.")

def period_picker(name):
    """피코별 분석의 기간 선택. 기본값: 마지막 기록이 있는 날 00:00부터 현재까지"""
    own = data[data["장치"] == name]
    base = own["시각"].max().date() if not own.empty else now.date()
    with st.container(border=True):
        st.markdown("**📅 기간 선택**")
        c = st.columns([3, 2, 3, 2, 2], vertical_alignment="bottom")
        d1 = c[0].date_input("시작 날짜", base, key=f"d1_{name}")
        t1 = c[1].time_input("시작 시각", time(0, 0), step=60, key=f"t1_{name}")
        live = c[4].toggle("현재까지", value=True, key=f"live_{name}",
                           help="켜 두면 끝 시각 없이 가장 최근 기록까지 보여 줘요.")
        d2 = c[2].date_input("끝 날짜", base, key=f"d2_{name}", disabled=live)
        t2 = c[3].time_input("끝 시각", time(23, 59), step=60, key=f"t2_{name}", disabled=live)
    first = datetime.combine(d1, t1)
    last = datetime.max if live else datetime.combine(d2, t2) + timedelta(seconds=59)
    if last < first:
        st.error("끝 시각이 시작 시각보다 앞서요. 기간을 다시 골라 주세요.")
        st.stop()
    return first, last


if device:
    start, end = period_picker(device)

# 선택을 주소에 반영해서, 주소를 공유하면 같은 화면이 열리게 한다
if device:
    st.query_params["device"] = device
elif "device" in st.query_params:
    del st.query_params["device"]

view = data[(data["시각"] >= start) & (data["시각"] <= end)]
if device:
    view = view[view["장치"] == device]


def period_text(df):
    return f"{df['시각'].min():%m-%d %H:%M} ~ {df['시각'].max():%m-%d %H:%M}"


def no_data():
    st.warning("선택한 기간에 데이터가 없어요. 왼쪽에서 기간을 **전체**로 바꿔 보세요.")
    st.stop()


GAP = pd.Timedelta(minutes=5)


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
    return pd.concat(parts) if parts else df


def time_chart(df, var, by_device):
    df = with_gaps(df)
    fig = px.line(df, x="시각", y=var, color="장치" if by_device else None,
                  color_discrete_map=COLORS, category_orders={"장치": DEVICES},
                  labels={var: f"{var}({UNITS[var]})", "시각": ""})
    if not by_device:
        fig.update_traces(line_color=COLORS.get(device, "#2f9bff"))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                      title=f"{var}({UNITS[var]})", legend_title_text="")
    return fig


LINE = {"온도": "#ef4444", "습도": "#2f9bff", "기압": "#16a34a"}


def combined_chart(df):
    """온도·습도·기압을 한 그래프에. 단위가 달라서 세로축을 3개 쓴다"""
    df = with_gaps(df)
    fig = go.Figure()
    axes = {"온도": "y", "습도": "y2", "기압": "y3"}
    for v in VARS:
        fig.add_trace(go.Scatter(x=df["시각"], y=df[v], name=f"{v}({UNITS[v]})", yaxis=axes[v],
                                 mode="lines", line=dict(color=LINE[v], width=1.6),
                                 hovertemplate="%{y:.2f} " + UNITS[v]))
    def axis(v, **kw):
        return dict(title=dict(text=f"{v}({UNITS[v]})", font=dict(color=LINE[v])),
                    tickfont=dict(color=LINE[v]), showgrid=(v == "온도"), **kw)
    fig.update_layout(
        height=480, hovermode="x unified", margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(domain=[0, .86]),
        yaxis=axis("온도"),
        yaxis2=axis("습도", overlaying="y", side="right", anchor="x", tickformat=".0f"),
        yaxis3=axis("기압", overlaying="y", side="right", anchor="free", position=.95,
                    tickformat=".1f"),
        legend=dict(orientation="h", y=1.1, x=0),
    )
    return fig


def sample(df):
    return df.sample(MAX_POINTS, random_state=0).sort_values("시각") if len(df) > MAX_POINTS else df


def pair_plot(df, hue):
    d = sample(df).rename(columns={v: label(v) for v in VARS})
    cols = [label(v) for v in VARS]
    kw = dict(plot_kws=dict(s=10, alpha=.5, edgecolor="none"), height=2.4)
    g = sns.pairplot(d[cols + [hue]], hue=hue, hue_order=[n for n in DEVICES if n in set(d[hue])],
                     palette=COLORS, corner=True, **kw)
    g._legend.set_title("")
    return g.figure


def scatter_matrix(df):
    """모든 칸을 산점도로 그린 pair plot. 점 색은 측정 시간 순서(어두움→밝음)"""
    d = sample(df).copy()
    d["경과(분)"] = (d["시각"] - d["시각"].min()).dt.total_seconds() / 60
    names = {v: f"{v}({UNITS[v]})" for v in VARS}
    fig = px.scatter_matrix(d.rename(columns=names), dimensions=list(names.values()),
                            color="경과(분)", color_continuous_scale="Viridis",
                            hover_data={"시각": "|%H:%M:%S"})
    fig.update_traces(diagonal_visible=False,
                      marker=dict(size=5, opacity=.7))
    fig.update_layout(height=620, margin=dict(l=10, r=10, t=10, b=10),
                      coloraxis_colorbar=dict(title="경과(분)"))
    return fig


def heatmap(df, title):
    corr = df[VARS].corr().rename(index=label, columns=label)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    sns.heatmap(corr, annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="RdBu_r", square=True,
                cbar_kws=dict(shrink=.8), ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def corr_note(df):
    """연수에서 짚어 줄 해석 포인트를 자동으로 문장으로 만든다"""
    c = df[VARS].corr()
    lines = []
    for a, b in [("온도", "습도"), ("온도", "기압"), ("습도", "기압")]:
        r = c.loc[a, b]
        if np.isnan(r):
            continue
        strength = "강한" if abs(r) >= .7 else "뚜렷한" if abs(r) >= .4 else "약한"
        direction = "양(+)의" if r > 0 else "음(-)의"
        lines.append(f"- **{a}–{b}**: r = {r:.2f}, {strength} {direction} 상관")
    return "\n".join(lines)


CAUTION = ("💡 **해석할 때 주의할 점**  \n"
           "상관관계가 원인을 뜻하지는 않아요. 같은 시간에 함께 변했을 수도 있어요. "
           "측정 시간이 짧거나 값이 거의 변하지 않으면 상관계수가 커도 의미가 적어요.")


# ---------- 피코별 분석 ----------
if mode == "피코별 분석":
    st.subheader(f"{device} 데이터 분석")
    if view.empty:
        no_data()
    st.caption(f"{period_text(view)} · {len(view):,}개 측정")

    last = view.iloc[-1]
    cols = st.columns(4)
    for col, v in zip(cols, VARS):
        diff = last[v] - view[v].mean()
        col.metric(f"최근 {v}", f"{last[v]:.1f} {UNITS[v]}", f"평균보다 {diff:+.1f}", delta_color="off", delta_arrow="off")
    cols[3].metric("측정 개수", f"{len(view):,}개", f"마지막 {last['시각']:%H:%M:%S}", delta_color="off", delta_arrow="off")

    # 탭 없이 위에서 아래로: 시간 변화 → 산점도(pair plot) → 히트맵 → 요약 통계
    st.markdown("#### 📈 시간에 따른 변화")
    st.plotly_chart(combined_chart(view), use_container_width=True)
    st.caption("범례의 항목을 누르면 그 선을 숨기거나 다시 보여 줘요. 마우스로 구간을 끌면 확대돼요.")

    st.divider()
    st.markdown("#### 🔍 산점도 (Pair plot)")
    if len(view) < MIN_ROWS:
        st.info(f"데이터가 {MIN_ROWS}개 이상일 때 산점도와 히트맵을 보여 줘요. 기간을 넓혀 보세요.")
    else:
        st.caption("두 값씩 짝지은 산점도예요. 점 색은 측정 순서로, 어두울수록 처음이에요.")
        st.plotly_chart(scatter_matrix(view), use_container_width=True)
        if len(view) > MAX_POINTS:
            st.caption(f"점이 많아서 {MAX_POINTS:,}개를 무작위로 뽑아 그렸어요.")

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
    stats.index = [label(v) for v in VARS]
    st.dataframe(stats.style.format("{:.2f}"), use_container_width=True)

# ---------- 전체 비교 분석 ----------
else:
    st.subheader("4대 전체 비교 분석")
    if view.empty:
        no_data()
    counts = view["장치"].value_counts().reindex(DEVICES, fill_value=0)
    st.caption(f"{period_text(view)} · " + " · ".join(f"{n} {c:,}개" for n, c in counts.items()))

    means = view.groupby("장치")[VARS].mean().reindex(DEVICES)
    cols = st.columns(4)
    for col, name in zip(cols, DEVICES):
        if counts[name]:
            m = means.loc[name]
            col.metric(name, f"{m['온도']:.1f} °C", f"습도 {m['습도']:.0f}% · {m['기압']:.1f} hPa",
                       delta_color="off", delta_arrow="off")
        else:
            col.metric(name, "데이터 없음")

    tab1, tab3, tab4 = st.tabs(["📈 시간 변화 비교", "🔍 Pair plot · 히트맵", "📋 장치별 통계"])
    with tab1:
        for v in VARS:
            st.plotly_chart(time_chart(view, v, True), use_container_width=True)
    with tab3:
        if len(view) < MIN_ROWS:
            st.info(f"데이터가 {MIN_ROWS}개 이상일 때 보여 줘요. 기간을 넓혀 보세요.")
        else:
            c1, c2 = st.columns([3, 2])
            with c1:
                st.markdown("**Pair plot**: 장치별 색으로 구분")
                st.pyplot(pair_plot(view, hue="장치"), use_container_width=True)
            with c2:
                st.markdown("**전체 상관 히트맵**")
                st.pyplot(heatmap(view, "4대 전체"), use_container_width=True)
                st.markdown(corr_note(view))
                st.caption("장치마다 놓인 곳이 달라서, 전체 상관에는 장치 사이의 차이도 섞여 있어요.")
            st.info(CAUTION)
    with tab4:
        rows = []
        for v in VARS:
            g = view.groupby("장치")[v]
            rows.append(pd.DataFrame({"평균": g.mean(), "최솟값": g.min(), "최댓값": g.max(),
                                      "전체 평균과 차이": g.mean() - view[v].mean()})
                        .reindex(DEVICES).assign(항목=f"{v}({UNITS[v]})"))
        table = pd.concat(rows).reset_index().set_index(["항목", "장치"])
        st.dataframe(table.style.format("{:+.2f}", subset=["전체 평균과 차이"])
                     .format("{:.2f}", subset=["평균", "최솟값", "최댓값"], na_rep="–"),
                     use_container_width=True)
        st.caption("장치 사이의 차이에는 장소의 차이와 센서 자체의 편차가 함께 들어 있어요. "
                   "4대를 나란히 두고 잰 데이터와 비교하면 센서 편차를 가늠할 수 있어요.")
