import streamlit as st


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """16進数カラーコードをRGBタプルに変換する。"""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def render_color_picker():
    """チームカラー設定パネルを描画する。"""
    # 2026/27シーズン J1リーグ 全20クラブ
    J_LEAGUE_PRESETS = {
        "カスタム": (None, None),
        "鹿島アントラーズ": ("#B8193F", "#FFFFFF"),
        "水戸ホーリーホック": ("#005CA2", "#FFFFFF"),
        "浦和レッズ": ("#E6002D", "#FFFFFF"),
        "ジェフユナイテッド千葉": ("#FFE100", "#00A73C"),
        "柏レイソル": ("#FFF100", "#000000"),
        "FC東京": ("#11216C", "#E6002D"),
        "東京ヴェルディ": ("#006D30", "#FFFFFF"),
        "FC町田ゼルビア": ("#0054A7", "#FFFFFF"),
        "川崎フロンターレ": ("#38A1DB", "#000000"),
        "横浜F・マリノス": ("#004098", "#E6002D"),
        "清水エスパルス": ("#F18900", "#FFFFFF"),
        "名古屋グランパス": ("#E6002D", "#FF8C00"),
        "京都サンガF.C.": ("#750069", "#FFFFFF"),
        "ガンバ大阪": ("#00458D", "#000000"),
        "セレッソ大阪": ("#DA005C", "#110070"),
        "ヴィッセル神戸": ("#A9002E", "#FFFFFF"),
        "ファジアーノ岡山": ("#B6003D", "#FFFFFF"),
        "サンフレッチェ広島": ("#51318F", "#FFFFFF"),
        "アビスパ福岡": ("#001B5B", "#FFFFFF"),
        "V・ファーレン長崎": ("#003894", "#EB5E00"),
    }

    if 'team_a_color' not in st.session_state:
        st.session_state['team_a_color'] = "#0032A0"
    if 'team_b_color' not in st.session_state:
        st.session_state['team_b_color'] = "#E60012"
    if 'attack_direction' not in st.session_state:
        st.session_state['attack_direction'] = "left-to-right"

    st.subheader("チームカラー設定")

    selected_preset = st.selectbox(
        "Jリーグ チームプリセット",
        options=list(J_LEAGUE_PRESETS.keys()),
        index=0,
        key='team_preset_selector'
    )

    if selected_preset != "カスタム" and J_LEAGUE_PRESETS[selected_preset][0] is not None:
        preset_colors = J_LEAGUE_PRESETS[selected_preset]
        if st.button("プリセットを適用", key='apply_preset_btn'):
            st.session_state['team_a_color'] = preset_colors[0]
            st.session_state['team_b_color'] = preset_colors[1]
            st.rerun()

    if selected_preset != "カスタム":
        preset_colors = J_LEAGUE_PRESETS[selected_preset]
        if preset_colors[0] is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(
                    f"**攻撃側:** <span style='background-color:{preset_colors[0]};color:white;padding:4px 8px;border-radius:4px'>{preset_colors[0]}</span>",
                    unsafe_allow_html=True
                )
            with col2:
                st.markdown(
                    f"**守備側:** <span style='background-color:{preset_colors[1]};color:white;padding:4px 8px;border-radius:4px'>{preset_colors[1]}</span>",
                    unsafe_allow_html=True
                )

    st.divider()

    # カスタム選択時のみカラーピッカーを表示
    if selected_preset == "カスタム":
        col1, col2 = st.columns(2)

        with col1:
            st.session_state['team_a_color'] = st.color_picker(
                "攻撃チームカラー",
                value=st.session_state['team_a_color'],
                key='team_a_color_picker'
            )
            st.markdown(
                f"<div style='background-color:{st.session_state['team_a_color']};height:30px;border-radius:4px;'></div>",
                unsafe_allow_html=True
            )

        with col2:
            st.session_state['team_b_color'] = st.color_picker(
                "守備チームカラー",
                value=st.session_state['team_b_color'],
                key='team_b_color_picker'
            )
            st.markdown(
                f"<div style='background-color:{st.session_state['team_b_color']};height:30px;border-radius:4px;'></div>",
                unsafe_allow_html=True
            )

    st.divider()

    st.session_state['attack_direction'] = st.radio(
        "攻撃方向",
        options=["left-to-right", "right-to-left"],
        index=0 if st.session_state['attack_direction'] == "left-to-right" else 1,
        format_func=lambda x: "左 → 右" if x == "left-to-right" else "右 → 左",
        key='attack_direction_radio',
        horizontal=True
    )

    if st.session_state['attack_direction'] == "left-to-right":
        st.markdown("**方向:** ← 守備側 | 攻撃側 →")
    else:
        st.markdown("**方向:** → 攻撃側 | 守備側 ←")

    team_a_rgb = hex_to_rgb(st.session_state['team_a_color'])
    team_b_rgb = hex_to_rgb(st.session_state['team_b_color'])

    return team_a_rgb, team_b_rgb, st.session_state['attack_direction']
