import sys
from pathlib import Path

# 현재 파일(test/app_test.py)의 부모의 부모 폴더(ai_pt)를 파이썬 검색 경로에 추가
sys.path.append(str(Path(__file__).resolve().parent.parent))

import gradio as gr
from vision import VisionEngine


def on_start(exercise, target_reps, engine):
    if engine is None:
        engine = VisionEngine()
    engine.reset(exercise=exercise, target_reps=int(target_reps))
    return engine, f"0 / {int(target_reps)} 회", "카메라 앞에 자세를 잡아주세요."


def on_stream(frame_rgb, engine):
    if frame_rgb is None:
        return None, "0 회", "왼쪽 웹캠 화면의 카메라 아이콘을 눌러 웹캠을 켜주세요.", engine

    if engine is None:
        return frame_rgb, "0 회", "웹캠 연결 완료! 상단의 '운동 시작' 버튼을 눌러주세요.", engine

    out_rgb, res = engine.process_rgb_frame(frame_rgb)
    count_text = f"{res.reps} / {res.target_reps} 회 (정확도: {res.accuracy}%)"
    return out_rgb, count_text, res.feedback, engine


with gr.Blocks() as demo:
    engine_state = gr.State(None)

    with gr.Row():
        exercise_input = gr.Dropdown(
            choices=[("스쿼트", "squat"), ("팔굽혀펴기", "pushup"), ("윗몸일으키기", "situp")],
            value="squat",
            label="운동 선택",
        )
        target_reps_input = gr.Number(value=10, label="목표 횟수", precision=0)
        start_btn = gr.Button("운동 시작", variant="primary")

    with gr.Row():
        webcam_in = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="웹캠 입력")
        webcam_out = gr.Image(type="numpy", label="AI 자세 분석 화면")

    count_box = gr.Textbox(label="횟수", interactive=False)
    feedback_box = gr.Textbox(label="피드백", interactive=False)

    start_btn.click(
        fn=on_start,
        inputs=[exercise_input, target_reps_input, engine_state],
        outputs=[engine_state, count_box, feedback_box],
    )

    webcam_in.stream(
        fn=on_stream,
        inputs=[webcam_in, engine_state],
        outputs=[webcam_out, count_box, feedback_box, engine_state],
        stream_every=0.15,        # 프레임 처리 속도 균형 (약 6~7 FPS)
        show_progress="hidden",   # 로딩 오버레이가 영상을 가리는 현상 방지
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)