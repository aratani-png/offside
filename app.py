"""
J-SAOT: 半自動オフサイド判定テクノロジー
メインStreamlitアプリケーション
"""

import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import tempfile
import sys

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core.video import VideoProcessor
from core.homography import HomographyTransform
from core.team_classifier import TeamClassifier
from core.offside import OffsideJudge
from core.wall_renderer import WallRenderer
from core.segmentation import SegmentationEngine
from core.broadcast_mask import BroadcastMasker
from ui.timeline import render_timeline
from ui.color_picker import render_color_picker
from ui.offside_tab import render_offside_tab

st.set_page_config(
    page_title="J-SAOT: 半自動オフサイド判定",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 古いバージョンのsession stateキーをクリア
for _old_key in ['_range_start_val', '_range_end_val', '_w_range_start', '_w_range_end',
                 'range_start', 'range_end', 'range_start_input', 'range_end_input',
                 'apply_range_btn', 'reset_range_btn', 'timeline_total_frames',
                 'btn_back_1s', 'btn_fwd_1s', 'btn_back_1f', 'btn_fwd_1f',
                 'playback_speed_selector', 'btn_play', 'btn_stop']:
    st.session_state.pop(_old_key, None)

if 'video_processor' not in st.session_state:
    st.session_state['video_processor'] = None
if 'segmentation_engine' not in st.session_state:
    st.session_state['segmentation_engine'] = None
if 'homography' not in st.session_state:
    st.session_state['homography'] = HomographyTransform()
if 'offline_cache' not in st.session_state:
    st.session_state['offline_cache'] = {}
if 'current_judgment' not in st.session_state:
    st.session_state['current_judgment'] = None
if 'broadcast_masker' not in st.session_state:
    st.session_state['broadcast_masker'] = BroadcastMasker()


@st.cache_resource
def load_segmentation_engine():
    return SegmentationEngine()


def process_frame(frame, frame_num, team_a_color, team_b_color, attack_direction):
    if frame is None:
        return None, None

    try:
        # フレームごとに自動キャリブレーション
        homography = HomographyTransform()
        homography.auto_calibrate(frame)
        masker = st.session_state['broadcast_masker']

        if frame_num in st.session_state['offline_cache']:
            segments = st.session_state['offline_cache'][frame_num]
        else:
            # オフライン解析済みフレームのみ処理、未解析フレームはスキップ
            return frame, {'_debug': {'not_analyzed': True}}

        seg_count_before_mask = len(segments)
        segments = masker.apply_mask(segments, frame.shape)
        seg_count_after_mask = len(segments)

        classifier = TeamClassifier(team_a_color, team_b_color)
        segments = classifier.classify_segments(frame, segments)

        attacking = [s for s in segments if s.get('team') == 'A']
        defending = [s for s in segments if s.get('team') == 'B']
        unknown = [s for s in segments if s.get('team') == 'unknown']

        judgment = None
        vis_frame = frame.copy()

        if homography.is_calibrated and (attacking or defending):
            judge = OffsideJudge(homography)
            direction = 1 if attack_direction == "left-to-right" else -1
            judge.set_attack_direction(direction)
            judgment = judge.judge(attacking, defending)

            renderer = WallRenderer(homography)
            vis_frame = renderer.draw_offside_visualization(frame, judgment, segments)
        else:
            from core.segmentation import visualize_segments
            vis_frame = visualize_segments(frame, segments)

        # デバッグ情報を判定dictに含める
        if judgment is None:
            judgment = {}
        judgment['_debug'] = {
            'seg_raw': seg_count_before_mask,
            'seg_after_mask': seg_count_after_mask,
            'team_a': len(attacking),
            'team_b': len(defending),
            'unknown': len(unknown),
            'calibrated': homography.is_calibrated,
        }

        return vis_frame, judgment

    except Exception as e:
        # エラー時は元フレームとエラー情報を返す
        judgment = {'_debug': {'error': str(e)}}
        return frame, judgment


# メインアプリ
st.title("J-SAOT: 半自動オフサイド判定テクノロジー")
st.markdown("*Jリーグ向けオフサイド判定視覚化システム*")

# サイドバー
with st.sidebar:
    st.header("設定")

    st.subheader("1. 動画アップロード")
    uploaded_file = st.file_uploader(
        "試合動画をアップロード (MP4)",
        type=['mp4', 'avi', 'mov'],
        key='video_uploader'
    )

    if uploaded_file is not None:
        if st.session_state['video_processor'] is None or \
           getattr(st.session_state.get('video_processor'), 'video_path', None) != uploaded_file.name:
            with st.spinner("動画を読み込み中..."):
                temp_dir = tempfile.gettempdir()
                temp_path = Path(temp_dir) / uploaded_file.name
                with open(temp_path, 'wb') as f:
                    f.write(uploaded_file.getbuffer())
                st.session_state['video_processor'] = VideoProcessor(str(temp_path))
                st.session_state['offline_cache'] = {}
                st.success(f"動画読み込み完了: {uploaded_file.name}")
                vp = st.session_state['video_processor']
                st.info(f"フレーム数: {vp.total_frames} | FPS: {vp.fps:.2f} | {vp.width}x{vp.height}")

    st.divider()

    st.subheader("2. チームカラー設定")
    team_a_color, team_b_color, attack_direction = render_color_picker()

    st.divider()

    st.subheader("3. フィールドキャリブレーション")
    homography = st.session_state['homography']

    calib_method = st.radio(
        "キャリブレーション方法",
        options=["手動4点指定", "自動検出"],
        key='calib_method'
    )

    if calib_method == "手動4点指定":
        st.caption("画像座標 → ピッチ座標（メートル）")
        point_data = []
        for i, label in enumerate(["左上", "右上", "左下", "右下"]):
            defaults_px = [(100, 100), (1820, 100), (100, 980), (1820, 980)]
            defaults_pitch = [(0, 0), (105, 0), (0, 68), (105, 68)]
            with st.expander(label):
                c1, c2 = st.columns(2)
                with c1:
                    px = st.number_input("画像 X", value=defaults_px[i][0], key=f'px_{i}')
                    py = st.number_input("画像 Y", value=defaults_px[i][1], key=f'py_{i}')
                with c2:
                    rx = st.number_input("ピッチ X (m)", value=float(defaults_pitch[i][0]), key=f'rx_{i}')
                    ry = st.number_input("ピッチ Y (m)", value=float(defaults_pitch[i][1]), key=f'ry_{i}')
                point_data.append(((px, py), (rx, ry)))

        if st.button("キャリブレーション適用", key='apply_calib'):
            pixel_pts = np.array([p[0] for p in point_data], dtype=np.float32)
            pitch_pts = np.array([p[1] for p in point_data], dtype=np.float32)
            homography.set_manual_points(pixel_pts, pitch_pts)
            st.success("キャリブレーション適用完了!")

    else:
        if st.button("フィールドラインを自動検出", key='auto_detect_btn'):
            vp = st.session_state.get('video_processor')
            if vp is not None:
                frame = vp.get_frame(st.session_state.get('current_frame', 0))
                if frame is not None:
                    success = homography.auto_calibrate(frame)
                    if success:
                        st.success("自動キャリブレーション成功!")
                    else:
                        st.error("自動キャリブレーション失敗。手動モードをお使いください。")
            else:
                st.warning("先に動画をアップロードしてください")

    if homography.is_calibrated:
        st.success("キャリブレーション有効")
    else:
        st.info("キャリブレーション未設定")

    st.divider()

    st.subheader("4. オフライン解析")
    if st.session_state['video_processor'] is not None:
        vp = st.session_state['video_processor']
        fps = vp.fps

        r_start = st.session_state.get('range_start_sec', 0.0)
        r_end = st.session_state.get('range_end_sec', vp.duration_sec)
        frame_start = max(0, int(r_start * fps))
        frame_end = min(int(r_end * fps), vp.total_frames - 1)

        st.caption(f"解析範囲: {r_start}秒 ～ {r_end}秒（フレーム {frame_start}～{frame_end}）")

        if st.button("オフライン解析を実行", key='run_offline_btn'):
            seg_engine = load_segmentation_engine()
            st.session_state['segmentation_engine'] = seg_engine

            total_to_process = frame_end - frame_start + 1
            progress_bar = st.progress(0)
            status_text = st.empty()

            for idx, i in enumerate(range(frame_start, frame_end + 1)):
                frame = vp.get_frame(i)
                if frame is not None:
                    segments = seg_engine.segment_frame(frame)
                    st.session_state['offline_cache'][i] = segments
                progress_bar.progress((idx + 1) / total_to_process)
                status_text.text(f"フレーム処理中 {idx+1}/{total_to_process}（フレーム#{i}）")

            progress_bar.empty()
            status_text.empty()
            st.session_state['current_frame'] = frame_start
            st.session_state['analysis_done'] = True
            st.rerun()
    else:
        st.info("動画をアップロードするとオフライン解析が有効になります")

# メインコンテンツ
if st.session_state['video_processor'] is None:
    st.info("サイドバーから動画ファイルをアップロードしてください")
    st.markdown("""
    ### 使い方ガイド:
    1. **動画アップロード** - サイドバーからMP4ファイルを選択
    2. **チームカラー設定** - チームカラーを選択、またはJリーグプリセットを使用
    3. **キャリブレーション** - ホモグラフィ変換用のフィールド設定
    4. **フレーム操作** - タイムラインでフレームを移動
    5. **オフサイド確認** -「オフサイド詳細」タブで判定結果を確認
    """)
else:
    vp = st.session_state['video_processor']

    # 解析完了通知
    if st.session_state.pop('analysis_done', False):
        cached = len(st.session_state.get('offline_cache', {}))
        st.success(f"解析完了！ {cached}フレーム処理済み。映像ビューに解析結果が反映されています。")

    tab1, tab2 = st.tabs(["映像ビュー", "オフサイド詳細"])

    with tab1:
        current_frame = render_timeline(vp.total_frames, vp.fps, vp.duration_sec)

        # プレースホルダーで画像を更新（再生時に消えないようにする）
        image_placeholder = st.empty()
        judgment_placeholder = st.empty()

        def _show_frame(frame_num):
            frame = vp.get_frame(frame_num)
            if frame is None:
                image_placeholder.error(f"フレーム {frame_num} を読み込めませんでした")
                return
            vis_frame, judgment = process_frame(
                frame, frame_num, team_a_color, team_b_color, attack_direction
            )
            st.session_state['current_judgment'] = judgment
            display = vis_frame if vis_frame is not None else frame
            display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            image_placeholder.image(display_rgb, use_container_width=True)
            if judgment is not None:
                with judgment_placeholder.container():
                    debug = judgment.get('_debug', {})
                    if debug.get('not_analyzed'):
                        st.info("未解析フレーム — サイドバーの「オフライン解析を実行」で範囲を解析してください")
                    elif 'error' in debug:
                        st.error(f"処理エラー: {debug['error']}")
                    else:
                        st.caption(
                            f"検出: {debug.get('seg_raw', '?')}個 → マスク後: {debug.get('seg_after_mask', '?')}個 | "
                            f"攻撃: {debug.get('team_a', '?')} 守備: {debug.get('team_b', '?')} 不明: {debug.get('unknown', '?')} | "
                            f"キャリブ: {'成功' if debug.get('calibrated') else '失敗'}"
                        )
                    if judgment.get('is_offside') is not None:
                        jc1, jc2 = st.columns(2)
                        with jc1:
                            if judgment.get('is_offside', False):
                                st.error("オフサイド")
                            else:
                                st.success("オンサイド")
                        with jc2:
                            margin = judgment.get('margin_cm')
                            if margin is not None:
                                st.metric("マージン", f"{abs(margin):.1f} cm")

        # 再生モード
        if st.session_state.get('is_playing', False):
            import time
            fps = vp.fps
            speed = st.session_state.get('playback_speed', 1.0)
            delay = (1.0 / fps / speed) if fps > 0 and speed > 0 else 0.1
            frame_max = vp.total_frames - 1

            while st.session_state.get('is_playing', False):
                cf = st.session_state['current_frame']
                if cf >= frame_max:
                    st.session_state['is_playing'] = False
                    break
                _show_frame(cf)
                time.sleep(delay)
                st.session_state['current_frame'] = cf + 1

            # 再生終了後にrerunしてUIを同期
            st.rerun()
        else:
            _show_frame(current_frame)

    with tab2:
        render_offside_tab(st.session_state.get('current_judgment'))

st.divider()
st.caption("J-SAOT | SAM2 + OpenCV で構築")
