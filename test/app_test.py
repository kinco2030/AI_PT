import gradio as gr
from vision import VisionEngine


def on_start(exercise, target_reps):
    engine = VisionEngine()
    engine.reset(exercise=exercise, target_reps=int(target_reps))
    return engine, "0 회", "카메라 앞에 자세를 잡아주세요."


# Gradio가 webcam_in에서 캡처한 프레임을 첫 번째 매개변수(frame_rgb)로 자동 전달합니다.
def on_stream(frame_rgb, engine):
    if engine is None:
        return frame_rgb, "0 회", "시작 버튼을 먼저 눌러주세요.", engine

    out_rgb, res = engine.process_rgb_frame(frame_rgb)
    count_text = f"{res.reps} / {res.target_reps} 회 (정확도: {res.accuracy}%)"
    return out_rgb, count_text, res.feedback, engine


with gr.Blocks() as demo:
    engine_state = gr.State(None)

    # 1. on_start 함수를 실행하기 위한 입력/버튼 UI 추가
    with gr.Row():
        exercise_input = gr.Dropdown(
            choices=["squat", "pushup", "lunge"],  # VisionEngine에서 지원하는 운동 이름으로 변경하세요
            value="squat",
            label="운동 선택",
        )
        target_reps_input = gr.Number(value=10, label="목표 횟수", precision=0)
        start_btn = gr.Button("운동 시작")

    # 2. 웹캠 및 결과 출력 UI
    with gr.Row():
        webcam_in = gr.Image(sources=["webcam"], streaming=True, type="numpy")
        webcam_out = gr.Image()

    count_box = gr.Textbox(label="횟수")
    feedback_box = gr.Textbox(label="피드백")

    # 시작 버튼 클릭 시 on_start 연결
    start_btn.click(
        fn=on_start,
        inputs=[exercise_input, target_reps_input],
        outputs=[engine_state, count_box, feedback_box],
    )

    # 웹캠 스트리밍 프레임 처리
    webcam_in.stream(
        fn=on_stream,
        inputs=[webcam_in, engine_state],
        outputs=[webcam_out, count_box, feedback_box, engine_state],
        stream_every=0.1,
    )


# 3. 서버 실행 진입점 추가 (이 부분이 있어야 웹 서버가 열립니다)
if __name__ == "__main__":
    demo.launch()