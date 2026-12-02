"""
app.py ─ AI PT Trainer 통합 웹 UI
실행: python app.py [--port 7860] [--share]

구성:
  Tab 1 ─ 🏋️ 운동        : 실시간 웹캠 자세 분석(VisionEngine) + 데모 모드 + 음성 코칭(TTS) + 세트 타이머 통합
  Tab 2 ─ 📅 운동 달력   : 월간 달력에서 오늘 운동 완료 여부 체크 및 기록 확인
"""
from __future__ import annotations

import argparse
import calendar
from datetime import date
import time

import gradio as gr

from vision import VisionEngine

# ══════════════════════════════════════════════
#  공통 CSS
# ══════════════════════════════════════════════
APP_CSS = """
.gradio-container {
    width: 100% !important;
    max-width: 100% !important;
    min-height: 100vh;
    box-sizing: border-box;
    padding: 18px clamp(16px, 2.5vw, 40px) !important;
    background: #f4f6f8;
}
#app-title { text-align: center; margin-bottom: 8px; }
#app-title h1 {
    color: #0f172a !important;
    font-weight: 800 !important;
    text-shadow: 2px 2px 6px rgba(15, 23, 42, 0.35), 0 0 2px rgba(0, 0, 0, 0.25) !important;
}
#app-title h3 {
    color: #334155 !important;
    text-shadow: 1px 1px 4px rgba(15, 23, 42, 0.22) !important;
}
#camera-stack { position: relative; min-height: min(68vh, 720px); }
#camera-panel {
    height: min(68vh, 720px) !important;
    min-height: min(68vh, 720px);
    border-radius: 18px;
    overflow: hidden;
}
#camera-overlay {
    position: absolute !important;
    top: 0 !important;
    left: 0 !important;
    right: 0 !important;
    bottom: 0 !important;
    width: 100% !important;
    height: 100% !important;
    z-index: 50 !important;
    pointer-events: none !important;
    border-radius: 18px;
    overflow: hidden;
    background: transparent !important;
}
#camera-overlay img {
    width: 100% !important;
    height: 100% !important;
    object-fit: contain !important;
}
#workout-layout { align-items: stretch; }
#workout-side-panel { min-width: 300px; }
#camera-controls {
    align-items: center;
    margin-top: 12px;
    padding: 16px;
    border-radius: 14px;
    background: #ffffff;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}
#camera-rep-progress {
    align-items: center;
    margin-top: 12px;
    padding: 10px 18px;
    border: 1px solid #cbd5e1;
    border-radius: 14px;
    background: #ffffff;
}
#live-rep-count h2 {
    margin: 0;
    color: #0f172a !important;
    font-size: clamp(30px, 3vw, 42px);
    font-weight: 800;
}
#live-rep-bar, #live-rep-bar p {
    color: #0f172a !important;
    font-size: 1.15rem;
    font-weight: 700;
}
#workout-control-heading h3, #set-timer-heading h3 {
    margin: 0;
    color: #0f172a !important;
    font-size: 1.2rem;
    font-weight: 800;
}
#set-progress, #set-visual, #set-progress p, #set-visual p {
    color: #0f172a !important;
    font-size: 1rem;
    font-weight: 700;
}
#camera-controls button {
    min-height: 46px;
    font-size: 1rem !important;
    font-weight: 700 !important;
}
#history-charts .plot-container { min-height: 300px; }
#metric-card { background: #fff; border-radius: 14px; padding: 14px; text-align: center; }
#timer-display {
    font-size: 1.5rem;
    font-weight: 700;
    text-align: center;
    color: #1d4ed8;
    background: #eff6ff;
    border-radius: 12px;
    padding: 12px;
}
.cal-wrap { background: #fff; border-radius: 16px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.05); }
.cal-header { text-align: center; font-size: 1.4rem; font-weight: 700; margin-bottom: 12px; color: #1e293b; }
.cal-table { width: 100%; border-collapse: collapse; table-layout: fixed; }
.cal-table th { padding: 10px 4px; text-align: center; color: #64748b; font-size: 0.9rem; border-bottom: 2px solid #e2e8f0; }
.cal-table td { height: 74px; vertical-align: top; padding: 6px; border: 1px solid #f1f5f9; border-radius: 6px; }
.cal-day-num { font-weight: 600; font-size: 0.9rem; color: #334155; }
.cal-today { background: #eff6ff; border: 2px solid #3b82f6 !important; }
.cal-done { background: #ecfdf5; }
.cal-badge { display: inline-block; margin-top: 6px; padding: 2px 6px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
.cal-badge-done { background: #10b981; color: #fff; }
.cal-badge-today { background: #3b82f6; color: #fff; }
"""

# 브라우저 Web Speech API를 이용해 한국어 음성을 출력하는 JavaScript 함수
SPEAK_JS = """
(payload, voiceEnabled) => {
    if (!voiceEnabled || !payload) return;
    const sep = payload.indexOf("|");
    const text = sep >= 0 ? payload.slice(sep + 1) : payload;
    if (!text.trim() || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = "ko-KR";
    utter.rate = 1.05;
    window.speechSynthesis.speak(utter);
}
"""

VOICE_COOLDOWN_SEC = 2.5


def _next_tts(state: dict, text: str) -> str:
    """매번 다른 접두사(seq|)를 붙여 같은 문장도 다시 읽히도록 만듭니다."""
    seq = state.get("tts_seq", 0) + 1
    state["tts_seq"] = seq
    state["last_tts_at"] = time.monotonic()
    return f"{seq}|{text}"


def _rep_progress_md(reps: int, goal: int) -> str:
    """횟수 진행률 막대 마크다운을 생성합니다."""
    goal_int = max(1, int(goal))
    pct = min(100, int((reps / goal_int) * 100))
    filled = pct // 10
    bar = "█" * filled + "░" * (10 - filled)
    return f"`{bar}` **{pct}%** ({reps} / {goal_int} 회)"


def _default_workout_state() -> dict:
    return {
        "started": None,
        "reps": 0,
        "rows": [],
        "is_demo": True,
        "goal": 12,
        "exercise": "스쿼트",
        "engine": None,
        "tts_seq": 0,
        "last_tts_at": 0.0,
        "last_spoken_feedback": "",
        "goal_announced": False,
    }


def _default_calendar_state() -> dict:
    today = date.today()
    return {
        "year": today.year,
        "month": today.month,
        "last_rendered_date": today.isoformat(),
        "checked_dates": {},  # {"YYYY-MM-DD": ["스쿼트 12회", ...]}
    }


# ══════════════════════════════════════════════
#  달력 렌더링 헬퍼
# ══════════════════════════════════════════════
def render_calendar_html(cal_state: dict) -> tuple[str, str]:
    """선택된 연/월의 달력 HTML과 오늘 운동 여부 요약 문구를 반환합니다."""
    year = cal_state["year"]
    month = cal_state["month"]
    checked = cal_state.get("checked_dates", {})
    today = date.today()
    today_key = today.isoformat()

    cal = calendar.Calendar(firstweekday=6)  # 일요일 시작
    weeks = cal.monthdayscalendar(year, month)

    rows_html = []
    for week in weeks:
        cells = []
        for day_num in week:
            if day_num == 0:
                cells.append("<td></td>")
                continue
            d_key = f"{year:04d}-{month:02d}-{day_num:02d}"
            is_today = d_key == today_key
            logs = checked.get(d_key, [])
            is_done = len(logs) > 0

            cls_list = []
            if is_today:
                cls_list.append("cal-today")
            if is_done:
                cls_list.append("cal-done")
            cls_attr = f' class="{" ".join(cls_list)}"' if cls_list else ""

            badge = ""
            if is_done:
                badge = f'<div class="cal-badge cal-badge-done">✅ 완료 ({len(logs)})</div>'
            elif is_today:
                badge = '<div class="cal-badge cal-badge-today">오늘</div>'

            cells.append(
                f'<td{cls_attr}><div class="cal-day-num">{day_num}</div>{badge}</td>'
            )
        rows_html.append("<tr>" + "".join(cells) + "</tr>")

    html = (
        '<div class="cal-wrap">'
        f'<div class="cal-header">📅 {year}년 {month}월 운동 달력</div>'
        '<table class="cal-table">'
        "<thead><tr><th>일</th><th>월</th><th>화</th><th>수</th><th>목</th><th>금</th><th>토</th></tr></thead>"
        f'<tbody>{"".join(rows_html)}</tbody>'
        "</table></div>"
    )

    today_logs = checked.get(today_key, [])
    if today_logs:
        summary = f"### ✅ 오늘({today_key}) 운동 완료!\n기록: " + ", ".join(today_logs)
    else:
        summary = f"### ⬜ 오늘({today_key}) 아직 운동 기록이 없습니다.\n운동을 완료하거나 아래 버튼으로 직접 체크해 보세요."

    return html, summary


# ══════════════════════════════════════════════
#  운동 탭 콜백
# ══════════════════════════════════════════════
def begin_workout(selected: str, goal: int, is_demo: bool, voice_on: bool, current: dict):
    """운동 시작 버튼 클릭 시 상태를 초기화하고 음성 안내를 준비합니다."""
    goal_int = max(1, int(goal))
    rows = current.get("rows", [])
    tts_seq = current.get("tts_seq", 0)
    engine = current.get("engine")

    if not is_demo:
        if engine is None:
            engine = VisionEngine()
        engine.reset(exercise=selected, target_reps=goal_int)

    new_state = {
        "started": time.time(),
        "reps": 0,
        "rows": rows,
        "is_demo": is_demo,
        "goal": goal_int,
        "exercise": selected,
        "engine": engine,
        "tts_seq": tts_seq,
        "last_tts_at": 0.0,
        "last_spoken_feedback": "",
        "goal_announced": False,
    }

    tts_msg = _next_tts(new_state, f"{selected} 운동을 시작합니다.") if voice_on else ""
    bar_md = _rep_progress_md(0, goal_int)
    if is_demo:
        return (
            new_state,
            "**데모 모드 실행 중** · 웹캠 없이 1초마다 막대와 횟수가 올라갑니다.",
            "**운동 중**",
            f"## 0 / {goal_int} 회",
            bar_md,
            "데모 모드로 진행 중입니다.",
            0,
            0,
            "00:00",
            "—",
            tts_msg,
        )
    return (
        new_state,
        "**웹캠 연결 대기 중** · 웹캠 입력 화면의 카메라 아이콘을 눌러 카메라를 켜주세요.",
        "**자세 정렬 중**",
        f"## 0 / {goal_int} 회",
        bar_md,
        "카메라 정면에 전신이 보이도록 서 주세요.",
        0,
        0,
        "00:00",
        "—",
        tts_msg,
    )


def finish_workout(selected: str, goal: int, voice_on: bool, current: dict, cal_state: dict):
    """운동 종료 버튼 클릭 시 세션 기록과 오늘 달력 완료 표시를 갱신합니다."""
    goal_int = max(1, int(goal))
    rows = list(current.get("rows", []))
    engine = current.get("engine")

    if not current.get("is_demo") and engine is not None and current.get("started"):
        summary = engine.get_summary()
        n = summary["success_reps"]
        acc = summary["accuracy"]
        sec = summary["duration_sec"]
        acc_txt = f"{acc}%"
    else:
        n = current.get("reps", 0)
        acc = round(100 * n / goal_int) if current.get("started") else 0
        sec = int(time.time() - current["started"]) if current.get("started") else 0
        acc_txt = "—" if current.get("is_demo") else f"{acc}%"

    if current.get("started"):
        rows.append([selected, goal_int, n, acc_txt])
        if n > 0:
            today_key = date.today().isoformat()
            checked = dict(cal_state.get("checked_dates", {}))
            day_logs = list(checked.get(today_key, []))
            day_logs.append(f"{selected} {n}회")
            checked[today_key] = day_logs
            cal_state = {**cal_state, "checked_dates": checked}

    new_state = {
        **current,
        "started": None,
        "reps": n,
        "rows": rows,
        "goal_announced": False,
    }
    tts_msg = _next_tts(new_state, f"운동을 종료했습니다. 총 {n}회 완료했습니다.") if voice_on else ""
    cal_html, cal_summary = render_calendar_html(cal_state)

    return (
        new_state,
        "**대기 중** · 세션이 종료되었습니다.",
        "**종료됨**",
        f"## {n} / {goal_int} 회",
        _rep_progress_md(n, goal_int),
        "수고하셨습니다! 아래 기록과 운동 달력을 확인해 보세요.",
        n,
        acc,
        f"{sec // 60:02}:{sec % 60:02}",
        "—",
        rows,
        tts_msg,
        cal_state,
        cal_html,
        cal_summary,
        gr.update(value=None, visible=False),
    )


def demo_tick(is_demo: bool, goal: int, voice_on: bool, current: dict):
    """데모 모드일 때 1초마다 진행 막대·횟수·음성 코칭을 갱신합니다."""
    if not current.get("started") or not is_demo:
        return (
            current,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
        )

    goal_int = max(1, int(goal))
    prev_n = current.get("reps", 0)
    n = min(goal_int, prev_n + 1)
    current["reps"] = n
    seconds = int(time.time() - current["started"])

    tts_msg = gr.skip()
    if voice_on and n > prev_n:
        if n >= goal_int and not current.get("goal_announced"):
            current["goal_announced"] = True
            tts_msg = _next_tts(current, f"{n}회! 목표 횟수를 달성했습니다.")
        else:
            tts_msg = _next_tts(current, f"{n}회")

    return (
        current,
        "**데모 모드 실행 중** · 막대가 올라갈 때마다 음성으로 횟수를 안내합니다.",
        f"**{'목표 달성' if n >= goal_int else '운동 중'}**",
        f"## {n} / {goal_int} 회",
        _rep_progress_md(n, goal_int),
        n,
        round(100 * n / goal_int),
        f"{seconds // 60:02}:{seconds % 60:02}",
        gr.skip(),
        tts_msg,
    )


def stream_pose(frame_rgb, is_demo: bool, voice_on: bool, selected: str, goal: int, current: dict):
    """실제 웹캠 스트리밍 프레임을 VisionEngine으로 분석하고 막대·음성 코칭을 갱신합니다."""
    if frame_rgb is None or is_demo:
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            current,
        )

    goal_int = max(1, int(goal))
    engine = current.get("engine")
    if engine is None:
        engine = VisionEngine()
        engine.reset(exercise=selected, target_reps=goal_int)
        current = {**current, "engine": engine, "is_demo": False}
    if not current.get("started"):
        current = {**current, "started": time.time(), "is_demo": False}

    out_rgb, res = engine.process_rgb_frame(frame_rgb)
    goal_int = max(1, int(res.target_reps))
    seconds = int(time.time() - current["started"])
    prev_reps = current.get("reps", 0)
    current["reps"] = res.reps

    phase_map = {
        "align": "**자세 정렬 중**",
        "countdown": f"**시작 카운트다운 ({res.countdown_left}초)**",
        "exercise": "**목표 달성**" if res.is_target_reached else "**운동 중**",
    }
    phase_txt = phase_map.get(res.phase, "**운동 중**")

    # 음성 코칭 우선순위: 목표 달성 > 횟수 증가(막대 상승) > 자세 교정 피드백
    tts_msg = gr.skip()
    now_mono = time.monotonic()
    if voice_on:
        if res.is_target_reached and not current.get("goal_announced"):
            current["goal_announced"] = True
            tts_msg = _next_tts(current, f"{res.reps}회! 목표 횟수를 달성했습니다.")
        elif res.rep_completed or res.reps > prev_reps:
            tts_msg = _next_tts(current, f"{res.reps}회")
        elif res.is_correction and res.feedback:
            cooldown_ok = (now_mono - current.get("last_tts_at", 0.0)) >= VOICE_COOLDOWN_SEC
            if cooldown_ok and res.feedback != current.get("last_spoken_feedback"):
                current["last_spoken_feedback"] = res.feedback
                tts_msg = _next_tts(current, res.feedback)

    feedback_text = res.feedback
    if res.angle is not None:
        feedback_text += f"\n\n**관절 각도: {res.angle:.1f}°**"
        if res.left_angle > 0 and res.right_angle > 0:
            feedback_text += (
                f" (좌 {res.left_angle:.1f}° · 우 {res.right_angle:.1f}°)"
            )

    return (
        gr.update(value=out_rgb, visible=True),
        f"## {res.reps} / {goal_int} 회",
        _rep_progress_md(res.reps, goal_int),
        phase_txt,
        feedback_text,
        res.accuracy,
        res.reps,
        f"{seconds // 60:02}:{seconds % 60:02}",
        gr.skip(),
        tts_msg,
        current,
    )


# ══════════════════════════════════════════════
#  통합 세트 타이머 콜백
# ══════════════════════════════════════════════
def set_timer_tick(voice_on: bool, state: dict):
    """세트 간 휴식 타이머 콜백 (1초마다 실행)."""
    if not state.get("resting"):
        return state, gr.skip(), gr.skip(), gr.skip()

    elapsed = time.time() - state["rest_start"]
    rest_total = state.get("rest_sec", 45)
    remaining = max(0, rest_total - elapsed)

    mm = int(remaining) // 60
    ss = int(remaining) % 60
    timer_txt = f"{mm:02d}:{ss:02d}"

    cur_set = state.get("current_set", 1)
    total_sets = state.get("total_sets", 3)
    progress_txt = f"세트 {cur_set} / {total_sets} 완료 — 다음 세트 준비 중"

    if remaining <= 0:
        state["resting"] = False
        state["current_set"] = cur_set + 1
        tts_msg = _next_tts(state, "휴식이 끝났습니다. 다음 세트를 시작하세요.") if voice_on else gr.skip()
        return state, "🟢 **쉬었으면 다음 세트를 시작하세요!**", progress_txt, tts_msg

    pct = int((elapsed / max(rest_total, 1)) * 100)
    bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
    return state, f"⏱ **{timer_txt}** · `{bar}` {pct}%", progress_txt, gr.skip()


def complete_set(sets_val: int, rest_val: int, voice_on: bool, state: dict):
    """세트 완료 버튼 콜백."""
    total = max(1, int(sets_val))
    rest = max(5, int(rest_val))
    cur = state.get("current_set", 1)
    state["total_sets"] = total
    state["rest_sec"] = rest

    if cur >= total:
        new_state = {**state, "resting": False, "current_set": total}
        visual = "✅ " * total
        tts_msg = _next_tts(new_state, "모든 세트를 완료했습니다! 수고하셨습니다.") if voice_on else ""
        return new_state, "🎉 **모든 세트 완료!**", f"총 {total}세트 완료", visual.strip(), tts_msg

    state["resting"] = True
    state["rest_start"] = time.time()
    visual = "✅ " * cur + "⬜ " * max(0, total - cur)
    tts_msg = _next_tts(state, f"{cur}세트 완료! {rest}초간 휴식하세요.") if voice_on else ""
    return (
        state,
        f"⏱ **{rest // 60:02d}:{rest % 60:02d}**",
        f"세트 {cur} / {total} 완료 — 휴식 중",
        visual.strip(),
        tts_msg,
    )


def reset_set_timer(sets_val: int, rest_val: int, state: dict):
    """세트 수와 휴식 시간을 초기화합니다."""
    total = max(1, int(sets_val))
    state.update({
        "resting": False,
        "current_set": 1,
        "total_sets": total,
        "rest_sec": int(rest_val),
    })
    visual = "⬜ " * total
    return state, "준비 완료 · 세트 완료 시 휴식 타이머 시작", f"세트 0 / {total}", visual.strip()


# ══════════════════════════════════════════════
#  달력 탭 콜백
# ══════════════════════════════════════════════
def shift_month(delta: int, cal_state: dict):
    year = cal_state["year"]
    month = cal_state["month"] + delta
    if month < 1:
        year -= 1
        month = 12
    elif month > 12:
        year += 1
        month = 1
    new_cal = {**cal_state, "year": year, "month": month}
    html, summary = render_calendar_html(new_cal)
    return new_cal, html, summary


def reset_to_today_month(cal_state: dict):
    today = date.today()
    new_cal = {**cal_state, "year": today.year, "month": today.month}
    html, summary = render_calendar_html(new_cal)
    return new_cal, html, summary


def refresh_calendar_date(cal_state: dict):
    """날짜가 바뀌면 달력의 오늘 표시와 현재 월을 갱신합니다."""
    today = date.today()
    last_rendered_date = date.fromisoformat(
        cal_state.get("last_rendered_date", today.isoformat())
    )
    if today == last_rendered_date:
        return gr.skip(), gr.skip(), gr.skip()

    showing_previous_current_month = (
        cal_state["year"],
        cal_state["month"],
    ) == (last_rendered_date.year, last_rendered_date.month)
    new_cal = {
        **cal_state,
        "year": today.year if showing_previous_current_month else cal_state["year"],
        "month": today.month if showing_previous_current_month else cal_state["month"],
        "last_rendered_date": today.isoformat(),
    }
    html, summary = render_calendar_html(new_cal)
    return new_cal, html, summary


def toggle_today_check(cal_state: dict):
    """오늘 날짜의 운동 완료 여부를 직접 체크/해제합니다."""
    today_key = date.today().isoformat()
    checked = dict(cal_state.get("checked_dates", {}))
    if checked.get(today_key):
        checked.pop(today_key, None)
    else:
        checked[today_key] = ["수동 체크 완료"]
    new_cal = {**cal_state, "checked_dates": checked}
    html, summary = render_calendar_html(new_cal)
    return new_cal, html, summary


# ══════════════════════════════════════════════
#  메인 UI 구성
# ══════════════════════════════════════════════
def make_app():
    initial_cal = _default_calendar_state()
    init_cal_html, init_cal_summary = render_calendar_html(initial_cal)

    with gr.Blocks(title="AI PT Trainer") as demo:
        gr.Markdown("# 🏋️ AI PT TRAINER\n### 실시간 자세 코칭 · 세트 타이머 · 운동 달력", elem_id="app-title")

        # 브라우저 음성 코칭(Web Speech API) 트리거용 숨김 텍스트박스
        tts_box = gr.Textbox(visible=False)

        cal_state = gr.State(initial_cal)
        workout_state = gr.State(_default_workout_state())
        set_state = gr.State({
            "resting": False,
            "current_set": 1,
            "total_sets": 3,
            "rest_sec": 45,
            "tts_seq": 0,
        })

        with gr.Tabs():
            # ── Tab 1: 운동 + 세트 타이머 통합 ──────────────────────
            with gr.Tab("🏋️ 운동"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=180):
                        exercise = gr.Dropdown(
                            ["스쿼트", "팔굽혀펴기", "윗몸일으키기"],
                            value="스쿼트",
                            label="운동 종목",
                        )
                    with gr.Column(scale=1, min_width=120):
                        reps_goal = gr.Number(value=12, precision=0, label="목표 횟수", minimum=1)
                    with gr.Column(scale=1, min_width=110):
                        sets_goal = gr.Number(value=3, precision=0, label="목표 세트", minimum=1, maximum=10)
                    with gr.Column(scale=1, min_width=140):
                        rest_slider = gr.Slider(15, 120, value=45, step=5, label="휴식 시간 (초)")
                    with gr.Column(scale=1, min_width=140):
                        voice = gr.Checkbox(value=True, label="음성 코칭")
                        voice_test_btn = gr.Button("🔊 음성 테스트", size="sm")
                    with gr.Column(scale=1, min_width=150):
                        demo_mode = gr.Checkbox(value=False, label="데모 모드 (카메라 없이)")

                with gr.Row(elem_id="workout-layout"):
                    with gr.Column(scale=3, min_width=0):
                        with gr.Column(elem_id="camera-stack"):
                            webcam_in = gr.Image(
                                value=None,
                                label="단일 웹캠 · 실시간 관절 분석",
                                sources=["webcam"],
                                streaming=True,
                                type="numpy",
                                height=620,
                                elem_id="camera-panel",
                            )
                            webcam_out = gr.Image(
                                value=None,
                                label="실시간 AI 자세 분석 화면",
                                type="numpy",
                                height=620,
                                visible=False,
                                show_label=False,
                                elem_id="camera-overlay",
                            )
                        status = gr.Markdown(
                            "**대기 중** · 데모 모드에서는 카메라 없이도 시작 버튼으로 막대/음성 코칭을 테스트할 수 있어요."
                        )
                        with gr.Row(elem_id="camera-rep-progress"):
                            count = gr.Markdown("## 0 / 12 회", elem_id="live-rep-count")
                            rep_bar = gr.Markdown(
                                _rep_progress_md(0, 12),
                                elem_id="live-rep-bar",
                            )
                        with gr.Row(elem_id="camera-controls"):
                            with gr.Column(scale=1):
                                gr.Markdown("### 운동 제어", elem_id="workout-control-heading")
                                with gr.Row():
                                    start_btn = gr.Button("운동 시작", variant="primary")
                                    stop_btn = gr.Button("운동 종료")
                            with gr.Column(scale=2):
                                gr.Markdown(
                                    "### ⏱️ 세트 & 휴식 타이머",
                                    elem_id="set-timer-heading",
                                )
                                with gr.Row():
                                    st_timer_disp = gr.Markdown(
                                        "준비 완료 · 세트 완료 시 휴식 타이머 시작",
                                        elem_id="timer-display",
                                    )
                                    st_progress = gr.Markdown(
                                        "세트 0 / 3",
                                        elem_id="set-progress",
                                    )
                                with gr.Row():
                                    st_set_visual = gr.Markdown(
                                        "⬜ ⬜ ⬜",
                                        elem_id="set-visual",
                                    )
                                    st_complete_btn = gr.Button("✅ 세트 완료", variant="secondary")
                                    st_reset_btn = gr.Button("🔄 세트 초기화")

                    with gr.Column(scale=1, min_width=300, elem_id="workout-side-panel"):
                        gr.Markdown("### 운동 지표")
                        with gr.Row():
                            total = gr.Number(value=0, label="총 반복 횟수", interactive=False)
                            accuracy = gr.Number(value=0, label="자세 정확도 (%)", interactive=False)
                        with gr.Row():
                            elapsed = gr.Textbox(value="00:00", label="운동 시간", interactive=False)
                            streak = gr.Textbox(value="—", label="연속 성공", interactive=False)
                        gr.Markdown("---\n### 오늘의 운동")
                        phase = gr.Markdown("**준비 완료**")
                        feedback = gr.Markdown("카메라를 정면에 두고 전신이 보이게 서 주세요.")

                gr.Markdown("## 📈 운동 통계 시각화")
                gr.Markdown("통계 그래프와 누적 기록을 표시할 UI 영역입니다.")
                with gr.Row(elem_id="history-charts"):
                    reps_plot = gr.Plot(label="날짜별 성공 반복 횟수")
                    accuracy_plot = gr.Plot(label="날짜별 자세 정확도")
                history = gr.Dataframe(
                    headers=["운동", "목표", "완료", "정확도"],
                    value=[],
                    label="이번 세션 기록",
                    interactive=False,
                )

            # ── Tab 2: 운동 달력 ─────────────────────────
            with gr.Tab("📅 운동 달력"):
                with gr.Row():
                    prev_month_btn = gr.Button("◀ 이전 달", scale=0)
                    today_month_btn = gr.Button("오늘", scale=0)
                    next_month_btn = gr.Button("다음 달 ▶", scale=0)
                    toggle_today_btn = gr.Button("✅ 오늘 운동 체크 / 해제", variant="primary", scale=1)

                cal_summary_md = gr.Markdown(init_cal_summary)
                cal_html_view = gr.HTML(init_cal_html)
                calendar_timer = gr.Timer(60)
                calendar_timer.tick(
                    refresh_calendar_date,
                    inputs=[cal_state],
                    outputs=[cal_state, cal_html_view, cal_summary_md],
                )

        # ── 이벤트 바인딩 ─────────────────────────
        start_btn.click(
            begin_workout,
            inputs=[exercise, reps_goal, demo_mode, voice, workout_state],
            outputs=[
                workout_state,
                status,
                phase,
                count,
                rep_bar,
                feedback,
                total,
                accuracy,
                elapsed,
                streak,
                tts_box,
            ],
        )
        stop_btn.click(
            finish_workout,
            inputs=[exercise, reps_goal, voice, workout_state, cal_state],
            outputs=[
                workout_state,
                status,
                phase,
                count,
                rep_bar,
                feedback,
                total,
                accuracy,
                elapsed,
                streak,
                history,
                tts_box,
                cal_state,
                cal_html_view,
                cal_summary_md,
                webcam_out,
            ],
        )
        voice_test_btn.click(
            lambda v, s: _next_tts(s, "음성 코칭이 정상적으로 작동하고 있습니다.") if v else "",
            inputs=[voice, workout_state],
            outputs=[tts_box],
        )

        demo_timer = gr.Timer(1)
        demo_timer.tick(
            demo_tick,
            inputs=[demo_mode, reps_goal, voice, workout_state],
            outputs=[
                workout_state,
                status,
                phase,
                count,
                rep_bar,
                total,
                accuracy,
                elapsed,
                streak,
                tts_box,
            ],
        )

        webcam_in.stream(
            stream_pose,
            inputs=[webcam_in, demo_mode, voice, exercise, reps_goal, workout_state],
            outputs=[
                webcam_out,
                count,
                rep_bar,
                phase,
                feedback,
                accuracy,
                total,
                elapsed,
                streak,
                tts_box,
                workout_state,
            ],
            stream_every=0.15,
            show_progress="hidden",
        )

        set_timer_obj = gr.Timer(1)
        set_timer_obj.tick(
            set_timer_tick,
            inputs=[voice, set_state],
            outputs=[set_state, st_timer_disp, st_progress, tts_box],
        )
        st_complete_btn.click(
            complete_set,
            inputs=[sets_goal, rest_slider, voice, set_state],
            outputs=[set_state, st_timer_disp, st_progress, st_set_visual, tts_box],
        )
        st_reset_btn.click(
            reset_set_timer,
            inputs=[sets_goal, rest_slider, set_state],
            outputs=[set_state, st_timer_disp, st_progress, st_set_visual],
        )

        prev_month_btn.click(
            lambda c: shift_month(-1, c),
            inputs=[cal_state],
            outputs=[cal_state, cal_html_view, cal_summary_md],
        )
        next_month_btn.click(
            lambda c: shift_month(1, c),
            inputs=[cal_state],
            outputs=[cal_state, cal_html_view, cal_summary_md],
        )
        today_month_btn.click(
            reset_to_today_month,
            inputs=[cal_state],
            outputs=[cal_state, cal_html_view, cal_summary_md],
        )
        toggle_today_btn.click(
            toggle_today_check,
            inputs=[cal_state],
            outputs=[cal_state, cal_html_view, cal_summary_md],
        )

        # tts_box 값이 바뀔 때마다 브라우저 음성 출력 실행
        tts_box.change(fn=None, inputs=[tts_box, voice], outputs=None, js=SPEAK_JS)

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI PT Trainer Web UI")
    parser.add_argument("--port", type=int, default=7860, help="포트 번호 (기본값: 7860)")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    print("=" * 55)
    print("  AI PT Trainer Web UI (app.py)")
    print(f"  http://127.0.0.1:{args.port}")
    print("=" * 55)

    make_app().launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=args.share,
        css=APP_CSS,
        theme=gr.themes.Soft(),
    )
