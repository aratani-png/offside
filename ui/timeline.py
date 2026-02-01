import streamlit as st


def _sec_to_timecode(sec: float, fps: float) -> str:
    minutes = int(sec // 60)
    seconds = int(sec % 60)
    frac = int((sec % 1) * fps) if fps > 0 else 0
    return f"{minutes:02d}:{seconds:02d}.{frac:02d}"


def render_timeline(total_frames: int, fps: float, duration_sec: float = 0.0):
    """タイムラインコントロールを描画する。"""

    if duration_sec <= 0:
        duration_sec = total_frames / fps if fps > 0 else 0.0
    total_seconds = round(duration_sec, 1)

    # --- 初期化 ---
    if 'current_frame' not in st.session_state:
        st.session_state['current_frame'] = 0
    if 'range_start_sec' not in st.session_state:
        st.session_state['range_start_sec'] = 0.0
    if 'range_end_sec' not in st.session_state:
        st.session_state['range_end_sec'] = total_seconds
    if 'is_playing' not in st.session_state:
        st.session_state['is_playing'] = False

    # 動画が変わったら範囲リセット
    if st.session_state.get('_tl_total') != total_frames:
        st.session_state['_tl_total'] = total_frames
        st.session_state['range_start_sec'] = 0.0
        st.session_state['range_end_sec'] = total_seconds
        st.session_state['is_playing'] = False

    now_sec = round(st.session_state['current_frame'] / fps, 1) if fps > 0 else 0.0
    r_start = st.session_state['range_start_sec']
    r_end = st.session_state['range_end_sec']

    # --- 範囲表示 + 設定ボタン ---
    st.markdown(f"**再生範囲:** `{r_start}秒` ～ `{r_end}秒`　（動画全体: {total_seconds}秒）")
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button(f"ここを開始地点にする（開始: {r_start}秒）", key='btn_set_start', use_container_width=True):
            st.session_state['range_start_sec'] = now_sec
            st.rerun()
    with b2:
        if st.button(f"ここを終了地点にする（終了: {r_end}秒）", key='btn_set_end', use_container_width=True):
            st.session_state['range_end_sec'] = now_sec
            st.rerun()
    with b3:
        if st.button("範囲リセット", key='btn_reset_range', use_container_width=True):
            st.session_state['range_start_sec'] = 0.0
            st.session_state['range_end_sec'] = total_seconds
            st.rerun()

    # 開始 < 終了を保証
    if r_start >= r_end:
        r_end = total_seconds
        st.session_state['range_end_sec'] = r_end

    # --- フレーム範囲算出 ---
    frame_min = max(0, int(r_start * fps))
    frame_max = min(int(r_end * fps), total_frames - 1)
    frame_max = max(frame_min, frame_max)

    cf = st.session_state['current_frame']
    cf = max(0, min(total_frames - 1, cf))
    st.session_state['current_frame'] = cf

    # --- スライダー（常に動画全体を表示） ---
    total_max_sec = round((total_frames - 1) / fps, 2) if fps > 0 else 0.0
    cur_sec = round(cf / fps, 2) if fps > 0 else 0.0

    if total_max_sec > 0:
        new_sec = st.slider(
            "時間（秒）",
            min_value=0.0, max_value=total_max_sec,
            value=max(0.0, min(total_max_sec, cur_sec)),
            step=round(1.0 / fps, 2) if fps > 0 else 0.04,
            format="%.2f秒",
            key='timeline_slider'
        )
        st.session_state['current_frame'] = max(0, min(total_frames - 1, int(new_sec * fps)))

    # 範囲が設定されている場合、バー表示
    # 範囲バー（範囲内=青、範囲外=グレー、現在位置マーカー）
    start_pct = (r_start / total_seconds * 100) if total_seconds > 0 else 0
    end_pct = (r_end / total_seconds * 100) if total_seconds > 0 else 100
    pos_pct = (cur_sec / total_max_sec * 100) if total_max_sec > 0 else 0
    in_range = frame_min <= st.session_state['current_frame'] <= frame_max
    pos_color = "#2196F3" if in_range else "#E53935"
    st.markdown(
        f"<div style='position:relative;height:16px;background:#bbb;border-radius:8px;margin:20px 0 8px 0;'>"
        # 青い範囲バー
        f"<div style='position:absolute;left:{start_pct}%;width:{end_pct - start_pct}%;height:100%;background:#2196F3;border-radius:8px;'></div>"
        # 開始の縦バー
        f"<div style='position:absolute;left:{start_pct}%;top:-8px;width:2px;height:32px;background:#1565C0;transform:translateX(-50%);'></div>"
        f"<div style='position:absolute;left:{start_pct}%;top:-22px;font-size:11px;color:#1565C0;transform:translateX(-50%);white-space:nowrap;font-weight:bold;'>{r_start}s</div>"
        # 終了の縦バー
        f"<div style='position:absolute;left:{end_pct}%;top:-8px;width:2px;height:32px;background:#1565C0;transform:translateX(-50%);'></div>"
        f"<div style='position:absolute;left:{end_pct}%;top:-22px;font-size:11px;color:#1565C0;transform:translateX(-50%);white-space:nowrap;font-weight:bold;'>{r_end}s</div>"
        # 現在位置マーカー
        f"<div style='position:absolute;left:{pos_pct}%;top:-3px;width:6px;height:22px;background:{pos_color};border-radius:3px;transform:translateX(-50%);box-shadow:0 1px 3px rgba(0,0,0,0.3);'></div>"
        f"</div>",
        unsafe_allow_html=True
    )

    # --- コントロールボタン ---
    step_1s = max(1, int(fps)) if fps > 0 else 10
    cols = st.columns([1, 1, 1, 1, 1, 1, 1])

    with cols[0]:
        if st.session_state['is_playing']:
            if st.button("\u23f8 停止", key='btn_stop', use_container_width=True):
                st.session_state['is_playing'] = False
                st.rerun()
        else:
            if st.button("\u25b6 再生", key='btn_play', use_container_width=True):
                st.session_state['is_playing'] = True
                # 範囲外なら開始位置にジャンプ
                if st.session_state['current_frame'] < frame_min or st.session_state['current_frame'] >= frame_max:
                    st.session_state['current_frame'] = frame_min
                st.rerun()

    with cols[1]:
        if st.button("\u23ee 最初", key='btn_first', use_container_width=True):
            st.session_state['is_playing'] = False
            st.session_state['current_frame'] = frame_min
            st.rerun()

    with cols[2]:
        if st.button("\u23ea 1秒戻", key='btn_back1s', use_container_width=True):
            st.session_state['is_playing'] = False
            st.session_state['current_frame'] = max(frame_min, cf - step_1s)
            st.rerun()

    with cols[3]:
        if st.button("\u25c0 1F戻", key='btn_back1f', use_container_width=True):
            st.session_state['is_playing'] = False
            st.session_state['current_frame'] = max(frame_min, cf - 1)
            st.rerun()

    with cols[4]:
        if st.button("1F進 \u25b6", key='btn_fwd1f', use_container_width=True):
            st.session_state['is_playing'] = False
            st.session_state['current_frame'] = min(frame_max, cf + 1)
            st.rerun()

    with cols[5]:
        if st.button("1秒進 \u23e9", key='btn_fwd1s', use_container_width=True):
            st.session_state['is_playing'] = False
            st.session_state['current_frame'] = min(frame_max, cf + step_1s)
            st.rerun()

    with cols[6]:
        if st.button("最後 \u23ed", key='btn_last', use_container_width=True):
            st.session_state['is_playing'] = False
            st.session_state['current_frame'] = frame_max
            st.rerun()

    # --- タイムコード＆速度 ---
    tc_col, spd_col = st.columns([3, 1])
    with tc_col:
        cur_s = st.session_state['current_frame'] / fps if fps > 0 else 0
        tc = _sec_to_timecode(cur_s, fps)
        st.markdown(f"**時間:** `{tc}` ({cur_s:.2f}秒) | **フレーム:** `{st.session_state['current_frame']}/{total_frames-1}`")
    with spd_col:
        if 'playback_speed' not in st.session_state:
            st.session_state['playback_speed'] = 1.0
        st.selectbox(
            "再生速度",
            options=[0.25, 0.5, 1.0],
            index=2,
            format_func=lambda x: f"{x}x",
            key='playback_speed'
        )

    return st.session_state['current_frame']
