import streamlit as st


def render_offside_tab(judgment: dict | None):
    """オフサイド判定詳細タブを描画する。"""
    if judgment is None:
        st.info("判定データがありません")
        st.markdown("""
        ### オフサイド判定の手順:
        1. 動画ファイルをアップロード
        2. チームカラーを設定
        3. フィールドキャリブレーションを実施
        4. 選手がいるフレームに移動
        5. システムが自動でオフサイドを判定します
        """)
        return

    is_offside = judgment.get('is_offside', False)
    margin_cm = judgment.get('margin_cm', 0.0)
    attacker_pos = judgment.get('attacker_position')
    defender_pos = judgment.get('second_last_defender_position')
    kick_frame = judgment.get('kick_point_frame')
    current_frame = judgment.get('current_frame')

    if is_offside:
        st.markdown(
            "<h1 style='text-align:center;color:#FF4B4B;background-color:#FFE5E5;padding:20px;border-radius:10px;'>オフサイド</h1>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            "<h1 style='text-align:center;color:#00CC66;background-color:#E5F9F0;padding:20px;border-radius:10px;'>オンサイド</h1>",
            unsafe_allow_html=True
        )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        status_text = "オフサイド" if is_offside else "オンサイド"
        st.metric("判定", status_text)

    with col2:
        margin_text = f"{abs(margin_cm):.1f} cm"
        direction = "前方" if margin_cm > 0 else "後方"
        st.metric("マージン", margin_text, delta=direction)

    with col3:
        if kick_frame is not None:
            st.metric("キックポイント", f"#{kick_frame}")
        else:
            st.metric("キックポイント", "N/A")

    st.divider()

    st.subheader("ポジション詳細")

    if attacker_pos and defender_pos:
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**攻撃側選手の位置**")
            if isinstance(attacker_pos, (list, tuple)) and len(attacker_pos) >= 2:
                st.write(f"X: {attacker_pos[0]:.2f} m")
                st.write(f"Y: {attacker_pos[1]:.2f} m")
            else:
                st.write("位置データなし")

        with col2:
            st.markdown("**最後から2番目の守備者の位置**")
            if isinstance(defender_pos, (list, tuple)) and len(defender_pos) >= 2:
                st.write(f"X: {defender_pos[0]:.2f} m")
                st.write(f"Y: {defender_pos[1]:.2f} m")
            else:
                st.write("位置データなし")

        st.divider()

        st.subheader("視覚的表示")

        if (isinstance(attacker_pos, (list, tuple)) and len(attacker_pos) >= 2 and
            isinstance(defender_pos, (list, tuple)) and len(defender_pos) >= 2):

            attacker_x = attacker_pos[0]
            defender_x = defender_pos[0]

            min_x = min(attacker_x, defender_x) - 5
            max_x = max(attacker_x, defender_x) + 5
            range_x = max_x - min_x if max_x != min_x else 1

            attacker_pct = int(((attacker_x - min_x) / range_x) * 100)
            defender_pct = int(((defender_x - min_x) / range_x) * 100)

            attacker_pct = max(0, min(100, attacker_pct))
            defender_pct = max(0, min(100, defender_pct))

            diagram_html = f"""
            <div style="position:relative;height:100px;background:linear-gradient(to right, #e8f5e9 0%, #a5d6a7 100%);border-radius:8px;margin:10px 0;">
                <div style="position:absolute;left:0;right:0;top:50%;height:2px;background:#000;"></div>
                <div style="position:absolute;left:{defender_pct}%;top:50%;transform:translate(-50%,-50%);width:40px;height:40px;background:#4CAF50;border-radius:50%;display:flex;align-items:center;justify-content:center;color:white;font-weight:bold;border:3px solid white;box-shadow:0 2px 4px rgba(0,0,0,0.2);">守</div>
                <div style="position:absolute;left:{attacker_pct}%;top:50%;transform:translate(-50%,-50%);width:40px;height:40px;background:{'#FF4B4B' if is_offside else '#2196F3'};border-radius:50%;display:flex;align-items:center;justify-content:center;color:white;font-weight:bold;border:3px solid white;box-shadow:0 2px 4px rgba(0,0,0,0.2);">攻</div>
                <div style="position:absolute;left:0;bottom:5px;font-size:12px;color:#666;">← ゴール</div>
                <div style="position:absolute;right:0;bottom:5px;font-size:12px;color:#666;">中盤 →</div>
            </div>
            <div style="text-align:center;margin-top:10px;font-size:14px;color:#666;">
                攻 = 攻撃側選手 ({attacker_x:.2f}m) | 守 = 最後から2番目の守備者 ({defender_x:.2f}m)
            </div>
            """
            st.markdown(diagram_html, unsafe_allow_html=True)

            if is_offside:
                st.warning(f"攻撃側選手が守備者より {abs(margin_cm):.1f} cm 前方に位置しています。")
            else:
                st.success(f"攻撃側選手は守備者より {abs(margin_cm):.1f} cm 後方です。プレーオン!")

    else:
        st.info("位置データが利用できません")

    if kick_frame is not None and current_frame is not None:
        st.divider()
        st.subheader("タイミング情報")
        frame_diff = current_frame - kick_frame
        st.write(f"**現在のフレーム:** {current_frame}")
        st.write(f"**キックポイントフレーム:** {kick_frame}")
        st.write(f"**フレーム差:** {frame_diff} フレーム")

        if frame_diff > 0:
            st.info(f"キックポイントから {frame_diff} フレーム後の位置を表示中")
        elif frame_diff < 0:
            st.warning(f"現在のフレームはキックポイントの {abs(frame_diff)} フレーム前です")
        else:
            st.success("現在キックポイントフレームを表示中")
