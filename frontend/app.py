"""
Streamlit Frontend — HMM TP Application
Run: streamlit run frontend/app.py
"""
import streamlit as st
import requests
import numpy as np
import pandas as pd
import json

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="HMM TP — Algorithmes de Markov Cachés",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-title { font-size:2.2rem; font-weight:700; color:#1a3c5e; margin-bottom:0.2rem; }
    .section-header { background:#1a3c5e; color:white; padding:0.5rem 1rem;
                      border-radius:6px; font-weight:600; font-size:1.1rem; }
    .result-box { background:#849bb5; border-left:4px solid #1a3c5e;
                  padding:1rem; border-radius:4px; margin:0.5rem 0; }
    .tag-badge { display:inline-block; background:#849bb5; border:1px solid #1a3c5e;
                 border-radius:12px; padding:2px 10px; margin:2px; font-size:0.85rem; }
    .stTabs [data-baseweb="tab-list"] { gap:8px; }
    .stTabs [data-baseweb="tab"] { height:40px; border-radius:8px 8px 0 0; font-weight:600; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  Sidebar Navigation
# ─────────────────────────────────────────────
st.sidebar.markdown("## 🧠 HMM TP")
st.sidebar.markdown("**Modèles de Markov Cachés**")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    ["🌿 Part 1 — La petite brise la glace", "⚙️ Part 2 — Exercices Interactifs"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.info("Backend FastAPI requis sur `localhost:8000`")


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def api_get(endpoint: str):
    try:
        r = requests.get(f"{API_URL}{endpoint}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"❌ Erreur API : {e}")
        return None


def api_post(endpoint: str, payload: dict):
    try:
        r = requests.post(f"{API_URL}{endpoint}", json=payload, timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as e:
        detail = e.response.json().get("detail", str(e))
        st.error(f"❌ Erreur API : {detail}")
        return None
    except Exception as e:
        st.error(f"❌ Erreur réseau : {e}")
        return None


def matrix_to_df(matrix: list, row_labels: list = None, col_labels: list = None) -> pd.DataFrame:
    df = pd.DataFrame(matrix)
    if row_labels and len(row_labels) == len(df):
        df.index = row_labels
    if col_labels and len(col_labels) == len(df.columns):
        df.columns = col_labels
    return df


def parse_matrix_input(text: str) -> list:
    """Parse a matrix from user text input (rows separated by newlines, values by commas/spaces)."""
    rows = []
    for line in text.strip().splitlines():
        line = line.strip().strip("[]")
        if not line:
            continue
        vals = [float(x) for x in line.replace(",", " ").split()]
        rows.append(vals)
    return rows


def show_matrix(matrix, title, row_labels=None, col_labels=None):
    st.markdown(f"**{title}**")
    df = matrix_to_df(matrix, row_labels, col_labels)
    st.dataframe(df.style.format("{:.4f}"), use_container_width=True)


# ─────────────────────────────────────────────
#  PAGE 1 — La petite brise la glace
# ─────────────────────────────────────────────

def page_part1():
    st.markdown('<div class="main-title">🌿 Part 1 — La petite brise la glace</div>', unsafe_allow_html=True)
    st.markdown("Application des algorithmes **Forward, Backward et Viterbi** sur le corpus POS-tagging.")

    st.markdown("---")

    # ── Corpus description ──────────────────────
    with st.expander("📖 Corpus utilisé", expanded=True):
        st.markdown("""
**Deux phrases annotées :**
| Phrase | Tokens | Tags |
|--------|--------|------|
| 1 | la, petite, brise, la, glace | DET, NOUN, VERB, DET, NOUN |
| 2 | la, petite, brise, la, glace | DET, ADJ, NOUN, PRON, VERB |

**Tags possibles :** `DET`, `NOUN`, `VERB`, `ADJ`, `PRON`
        """)

    # ── Fetch from API ─────────────────────────
    if st.button("▶️ Lancer les algorithmes sur le corpus", type="primary"):
        with st.spinner("Calcul en cours..."):
            data = api_get("/part1/brise")

        if data is None:
            return

        st.success("✅ Résultats calculés !")

        tags = data["tags"]
        tokens = data["tokens"]
        time_labels = [f"{tok} (t{i + 1})" for i, tok in enumerate(tokens)]

        # Matrices HMM
        st.markdown('<div class="section-header">📊 Paramètres HMM appris du corpus</div>', unsafe_allow_html=True)
        st.markdown("")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**π — Probabilités initiales**")
            pi_df = pd.DataFrame({"Tag": tags, "π": [round(v, 4) for v in data["pi"]]})
            st.dataframe(pi_df, use_container_width=True, hide_index=True)

        with col2:
            show_matrix(data["A"], "A — Matrice de transition", row_labels=tags, col_labels=tags)

        with col3:
            show_matrix(data["B"], "B — Matrice d'émission", row_labels=tags, col_labels=tokens)

        st.markdown("---")

        # ── Algorithm Results Tabs ─────────────
        st.markdown('<div class="section-header">🔬 Résultats des Algorithmes</div>', unsafe_allow_html=True)
        st.markdown("")

        tab_fwd, tab_bwd, tab_vit, tab_gamma = st.tabs(
            ["⏩ Forward", "⏪ Backward", "🏆 Viterbi", "🎯 Posterior γ"]
        )

        with tab_fwd:
            fwd = data["forward"]
            st.markdown(f'<div class="result-box">P(O|λ) = <b>{fwd["proba"]:.6f}</b></div>', unsafe_allow_html=True)
            show_matrix(fwd["alpha"], "Matrice Alpha (α)", row_labels=tags, col_labels=time_labels)

        with tab_bwd:
            bwd = data["backward"]
            st.markdown(f'<div class="result-box">P(O|λ) = <b>{bwd["proba"]:.6f}</b></div>', unsafe_allow_html=True)
            show_matrix(bwd["beta"], "Matrice Beta (β)", row_labels=tags, col_labels=time_labels)

        with tab_vit:
            vit = data["viterbi"]
            st.markdown(f'<div class="result-box">Meilleure probabilité : <b>{vit["best_prob"]:.6f}</b></div>', unsafe_allow_html=True)

            st.markdown("**Chemin optimal (séquence de tags) :**")
            path_cols = st.columns(len(tokens))
            ref_tags = data["reference_tags"]["sentence_1"]
            ref_cols = st.columns(len(ref_tags))
            for i, (tokens, ref_tags) in enumerate(zip(tokens, ref_tags)):
                with path_cols[i]:
                    st.markdown(f"<center><code>{tokens}</code><br>↓<br>"
                                f"<span class='tag-badge'>{ref_tags}</span></center>",
                                unsafe_allow_html=True)

            st.markdown("")
            show_matrix(vit["V"], "Matrice V (delta — trellis)", row_labels=tags, col_labels=time_labels)

        with tab_gamma:
            gamma = np.array(data["gamma"])  # shape (T_obs, N)
            tokens = data["tokens"]  # list of length T_obs
            g_df = pd.DataFrame(gamma, index=time_labels, columns=tags)
            st.markdown("**Probabilités postérieures γ(t, état)**")
            st.dataframe(g_df.style.format("{:.4f}").background_gradient(cmap="Blues"),
                         use_container_width=True)


# ─────────────────────────────────────────────
#  PAGE 2 — Interactive Exercises (Part 2)
# ─────────────────────────────────────────────

def matrix_input_widget(label: str, default: str, key: str) -> list | None:
    st.markdown(f"**{label}**")
    txt = st.text_area("", value=default, key=key, height=120,
                       help="Une ligne par ligne de la matrice. Valeurs séparées par des espaces ou virgules.")
    try:
        return parse_matrix_input(txt)
    except Exception:
        st.error(f"Format invalide pour {label}")
        return None


def page_part2():
    st.markdown('<div class="main-title">⚙️ Part 2 — Exercices Interactifs</div>', unsafe_allow_html=True)
    st.markdown("Saisissez vos paramètres HMM, choisissez un algorithme et explorez les résultats.")

    st.markdown("---")

    # ── Sub-tabs : Standard algos vs Baum-Welch ──
    tab_std, tab_bw = st.tabs(["🔬 Forward / Backward / Viterbi / Gamma", "🔄 Baum-Welch (EM)"])

    # ============================================================
    #  Tab A — Standard algorithms
    # ============================================================
    with tab_std:
        st.markdown("### Paramètres du modèle HMM")

        col_left, col_right = st.columns([1, 2])

        with col_left:
            st.markdown("**États cachés** (un par ligne)")
            states_raw = st.text_area("", value="Active\nLazy", key="states_p2", height=80)
            states = [s.strip() for s in states_raw.strip().splitlines() if s.strip()]
            N = len(states)
            st.caption(f"N = {N} états")

            st.markdown("**Observations disponibles** (une par ligne, dans l'ordre d'index)")
            obs_raw = st.text_area("", value="Study\nSleep", key="obs_names_p2", height=80)
            obs_names = [o.strip() for o in obs_raw.strip().splitlines() if o.strip()]
            M = len(obs_names)
            st.caption(f"M = {M} symboles")

        with col_right:
            default_pi = "0.6 0.4"
            default_A = "0.8 0.2\n0.1 0.9"
            default_B = "0.75 0.25\n0.10 0.90"

            pi_raw = matrix_input_widget("π — Probabilités initiales (1 ligne)", default_pi, "pi_p2")
            A_raw = matrix_input_widget("A — Matrice de transition (N×N)", default_A, "A_p2")
            B_raw = matrix_input_widget("B — Matrice d'émission (N×M)", default_B, "B_p2")

        st.markdown("---")
        st.markdown("### Séquence d'observation")

        # Build sequence selector
        if obs_names:
            obs_index_map = {name: i for i, name in enumerate(obs_names)}
            seq_raw = st.text_input(
                "Séquence (noms des observations séparés par des espaces/virgules)",
                value="Study Sleep Study",
                key="seq_p2",
                help=f"Symboles disponibles : {', '.join(obs_names)}"
            )
            seq_tokens = [t.strip() for t in seq_raw.replace(",", " ").split() if t.strip()]
            invalid = [t for t in seq_tokens if t not in obs_index_map]
            if invalid:
                st.warning(f"⚠️ Symboles inconnus : {invalid}. Utiliser : {obs_names}")
                seq_indices = []
            else:
                seq_indices = [obs_index_map[t] for t in seq_tokens]
                st.caption(f"Indices → {seq_indices}")
        else:
            st.warning("Définissez d'abord les observations.")
            seq_indices = []

        st.markdown("---")
        col_algo, col_run = st.columns([2, 1])
        with col_algo:
            algorithm = st.selectbox(
                "Algorithme à exécuter",
                ["all", "forward", "backward", "viterbi", "gamma"],
                format_func=lambda x: {
                    "all": "🔥 Tous les algorithmes",
                    "forward": "⏩ Forward uniquement",
                    "backward": "⏪ Backward uniquement",
                    "viterbi": "🏆 Viterbi uniquement",
                    "gamma": "🎯 Posterior γ",
                }[x],
                key="algo_p2"
            )
        with col_run:
            st.markdown("<br>", unsafe_allow_html=True)
            run_btn = st.button("▶️ Exécuter", type="primary", key="run_p2", use_container_width=True)

        if run_btn:
            # Validation
            errors = []
            if pi_raw is None or A_raw is None or B_raw is None:
                errors.append("Matrices invalides.")
            if not seq_indices:
                errors.append("Séquence d'observation invalide ou vide.")
            if pi_raw and len(pi_raw) == 1 and len(pi_raw[0]) != N:
                errors.append(f"π doit avoir {N} valeurs.")
            if A_raw and (len(A_raw) != N or any(len(r) != N for r in A_raw)):
                errors.append(f"A doit être {N}×{N}.")
            if B_raw and (len(B_raw) != N or any(len(r) != M for r in B_raw)):
                errors.append(f"B doit être {N}×{M}.")

            if errors:
                for e in errors:
                    st.error(f"❌ {e}")
            else:
                pi_flat = pi_raw[0] if len(pi_raw) == 1 else [row[0] for row in pi_raw]
                payload = {
                    "pi": pi_flat,
                    "A": A_raw,
                    "B": B_raw,
                    "observation_sequence": seq_indices,
                    "state_names": states,
                    "algorithm": algorithm,
                }

                with st.spinner("Calcul en cours..."):
                    data = api_post("/part2/run", payload)

                if data:
                    st.success("✅ Résultats calculés !")
                    _display_part2_results(data, states, obs_names, seq_tokens, seq_indices)

    # ============================================================
    #  Tab B — Baum-Welch
    # ============================================================
    with tab_bw:
        st.markdown("### Paramètres Baum-Welch (matrices d'émission diagonales)")
        st.info("Cet algorithme utilise des matrices d'émission **diagonales** (format EM du cours).")

        col1, col2 = st.columns(2)

        with col1:
            bw_pi = st.text_input("π (ex: 0.6 0.4)", value="0.6 0.4", key="bw_pi")
            bw_A = st.text_area("A (une ligne par ligne)", value="0.7 0.3\n0.4 0.6", key="bw_A", height=80)

        with col2:
            bw_obs_keys = st.text_input("Symboles d'observation (séparés par des virgules)", value="s,Ed,off", key="bw_keys")
            bw_diag = st.text_area(
                "Diagonales des matrices B (une ligne par symbole)",
                value="0.8 0.1\n0.1 0.5\n0.1 0.4",
                key="bw_diag",
                height=100,
                help="Une ligne par symbole d'observation, contenant les N valeurs de la diagonale."
            )

        bw_seq = st.text_input("Séquence d'observation (symboles séparés par des espaces/virgules)",
                               value="s Ed off", key="bw_seq")

        if st.button("▶️ Lancer Baum-Welch (1 itération)", type="primary", key="run_bw"):
            try:
                pi_vals = [float(x) for x in bw_pi.split()]
                N_bw = len(pi_vals)
                pi_np = [pi_vals]  # shape (1, N)

                A_bw = parse_matrix_input(bw_A)
                keys = [k.strip() for k in bw_obs_keys.split(",") if k.strip()]
                diag_rows = parse_matrix_input(bw_diag)

                if len(keys) != len(diag_rows):
                    st.error("Le nombre de symboles doit correspondre au nombre de lignes de diagonales.")
                else:
                    seq_bw = [t.strip() for t in bw_seq.replace(",", " ").split() if t.strip()]
                    payload = {
                        "pi": pi_np,
                        "A": A_bw,
                        "B_obs_keys": keys,
                        "B_diag_values": diag_rows,
                        "observation_sequence": seq_bw,
                    }

                    with st.spinner("Baum-Welch en cours..."):
                        result = api_post("/part2/baum-welch", payload)

                    if result:
                        st.success(f"✅ Likelihood P(O|λ) = **{result['likelihood']:.5f}**")

                        steps = result["steps"]
                        observations = steps["observations"]
                        T = len(observations)

                        # ── Step 1 – Forward (α) ──
                        with st.expander("🔹 Étape 1 – Forward (α)", expanded=True):
                            for t in range(T):
                                st.markdown(f"**t = {t + 1} — observation '{observations[t]}'**")
                                df_alpha = pd.DataFrame([steps["alphas"][t]],
                                                        columns=[f"État {i}" for i in range(len(steps["alphas"][t]))])
                                st.dataframe(df_alpha.style.format("{:.6f}"))

                        # ── Step 2 – Backward (β) ──
                        with st.expander("🔹 Étape 2 – Backward (β)", expanded=False):
                            for t in range(T - 1, -1, -1):
                                st.markdown(f"**t = {t + 1} — observation '{observations[t]}'**")
                                df_beta = pd.DataFrame([steps["betas"][t]],
                                                       columns=[f"État {i}" for i in range(len(steps["betas"][t]))])
                                st.dataframe(df_beta.style.format("{:.6f}"))

                        # ── Step 3 – E-step : γ(t,i) ──
                        with st.expander("🔹 Étape 3 – E‑step : γ(t,i)", expanded=False):
                            # Show gamma as a T x N matrix
                            gamma_matrix = steps["gammas"]  # list of T lists, each length N
                            df_gamma = pd.DataFrame(gamma_matrix,
                                                    columns=[f"État {i}" for i in range(len(gamma_matrix[0]))],
                                                    index=[f"t={t + 1} ({obs})" for t, obs in enumerate(observations)])
                            st.dataframe(df_gamma.style.format("{:.6f}"))

                        # ── Step 4 – E-step : ξ(t,i,j) ──
                        with st.expander("🔹 Étape 4 – E‑step : ξ(t,i,j)", expanded=False):
                            if T > 1:
                                # Display each xi matrix
                                for t in range(T - 1):
                                    st.markdown(f"**t = {t + 1} → t = {t + 2}**")
                                    xi_df = pd.DataFrame(steps["xis"][t],
                                                         columns=[f"État {j}" for j in range(len(steps["xis"][t]))],
                                                         index=[f"État {i}" for i in range(len(steps["xis"][t]))])
                                    st.dataframe(xi_df.style.format("{:.6f}"))

                        # ── Step 5 – M‑step : Re‑estimation ──
                        with st.expander("🔹 Étape 5 – M‑step : Réestimation", expanded=True):
                            m = steps["m_step"]
                            col1, col2 = st.columns(2)
                            with col1:
                                st.markdown("**Somme des ξ (xi_sum)**")
                                st.dataframe(pd.DataFrame(m["xi_sum"],
                                                          columns=[f"État {j}" for j in range(len(m["xi_sum"]))],
                                                          index=[f"État {i}" for i in range(len(m["xi_sum"]))])
                                             .style.format("{:.6f}"))
                            with col2:
                                st.markdown("**Somme des γ (sauf dernier)**")
                                st.dataframe(pd.DataFrame([m["gamma_sum_no_last"]],
                                                          columns=[f"État {i}" for i in
                                                                   range(len(m["gamma_sum_no_last"]))])
                                             .style.format("{:.6f}"))
                            st.markdown("**Somme totale des γ**")
                            st.dataframe(pd.DataFrame([m["gamma_sum_all"]],
                                                      columns=[f"État {i}" for i in range(len(m["gamma_sum_all"]))])
                                         .style.format("{:.6f}"))

                            # New parameters
                            st.markdown("---")
                            st.markdown("**Nouveaux paramètres**")
                            col_pi, col_A, col_B = st.columns(3)
                            with col_pi:
                                st.markdown("**π**")
                                pi_out = result["new_pi"]
                                if isinstance(pi_out[0], list):
                                    pi_out = pi_out[0]
                                st.dataframe(pd.DataFrame({"π": [round(v, 4) for v in pi_out]}),
                                             use_container_width=True, hide_index=True)
                            with col_A:
                                st.markdown("**A**")
                                st.dataframe(pd.DataFrame(result["new_A"]).style.format("{:.4f}"),
                                             use_container_width=True)
                            with col_B:
                                st.markdown("**Diagonales de B**")
                                rows_b = []
                                for sym, diag in result["new_B"].items():
                                    rows_b.append(
                                        {"Symbole": sym, **{f"État {i}": round(v, 4) for i, v in enumerate(diag)}})
                                st.dataframe(pd.DataFrame(rows_b), use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"❌ Erreur : {e}")


def _display_part2_results(data, states, obs_names, seq_tokens, seq_indices):
    """Render Part-2 algorithm results in tabs."""
    T = len(seq_tokens)

    tabs_available = []
    if "forward" in data:
        tabs_available.append("⏩ Forward")
    if "backward" in data:
        tabs_available.append("⏪ Backward")
    if "viterbi" in data:
        tabs_available.append("🏆 Viterbi")
    if "gamma" in data:
        tabs_available.append("🎯 Gamma γ")

    if not tabs_available:
        return

    result_tabs = st.tabs(tabs_available)
    tab_i = 0

    if "forward" in data:
        with result_tabs[tab_i]:
            fwd = data["forward"]
            st.markdown(f'<div class="result-box">P(O|λ) Forward = <b>{fwd["proba"]:.6f}</b></div>',
                        unsafe_allow_html=True)
            alpha_df = pd.DataFrame(fwd["alpha"], columns=states, index=[f"t={i+1} ({seq_tokens[i]})" for i in range(T)])
            st.markdown("**Matrice Alpha (α)**")
            st.dataframe(alpha_df.style.format("{:.6f}").background_gradient(cmap="Blues"),
                         use_container_width=True)
        tab_i += 1

    if "backward" in data:
        with result_tabs[tab_i]:
            bwd = data["backward"]
            st.markdown(f'<div class="result-box">P(O|λ) Backward = <b>{bwd["proba"]:.6f}</b></div>',
                        unsafe_allow_html=True)
            beta_df = pd.DataFrame(bwd["beta"], columns=states, index=[f"t={i+1} ({seq_tokens[i]})" for i in range(T)])
            st.markdown("**Matrice Beta (β)**")
            st.dataframe(beta_df.style.format("{:.6f}").background_gradient(cmap="Greens"),
                         use_container_width=True)
        tab_i += 1

    if "viterbi" in data:
        with result_tabs[tab_i]:
            vit = data["viterbi"]
            st.markdown(f'<div class="result-box">Probabilité best path = <b>{vit["best_prob"]:.6f}</b></div>',
                        unsafe_allow_html=True)
            st.markdown("**Chemin optimal :**")
            path_cols = st.columns(T)
            for i, (word, state) in enumerate(zip(seq_tokens, vit["path"])):
                with path_cols[i]:
                    st.markdown(f"<center><code>{word}</code><br>↓<br>"
                                f"<span class='tag-badge'>{state}</span></center>",
                                unsafe_allow_html=True)
            st.markdown("")
            delta_df = pd.DataFrame(vit["delta"], columns=states, index=[f"t={i+1} ({seq_tokens[i]})" for i in range(T)])
            st.markdown("**Trellis Delta (δ)**")
            st.dataframe(delta_df.style.format("{:.6f}").background_gradient(cmap="Oranges"),
                         use_container_width=True)
        tab_i += 1

    if "gamma" in data:
        with result_tabs[tab_i]:
            st.markdown("**Probabilités postérieures γ(t, état)**")
            gamma_flat = []
            for t_list in data["gamma"]:
                for entry in t_list:
                    gamma_flat.append(entry)
            if gamma_flat:
                gamma_df = pd.DataFrame(gamma_flat)
                pivot = gamma_df.pivot(index="t", columns="state", values="gamma")
                pivot.index = [f"t={i} ({seq_tokens[i-1]})" for i in pivot.index]
                st.dataframe(pivot.style.format("{:.6f}").background_gradient(cmap="Purples"),
                             use_container_width=True)


# ─────────────────────────────────────────────
#  Router
# ─────────────────────────────────────────────

if "Part 1" in page:
    page_part1()
else:
    page_part2()
