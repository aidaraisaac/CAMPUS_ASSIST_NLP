# frontend/app.py
"""Interface conversationnelle Streamlit pour CAMPUS-ASSIST NLP.

Toutes les données proviennent exclusivement des routes HTTP de l'API FastAPI
via le module `frontend/api_client.py`.
"""
import streamlit as st

try:
    from frontend.api_client import APIError, answer, health, passages, request_json, stats
except ImportError:
    from api_client import APIError, answer, health, passages, request_json, stats

st.set_page_config(
    page_title="CAMPUS-ASSIST NLP",
    page_icon=":mortar_board:",
    layout="wide",
)

# Bandeau d'en-tête fidèle à l'identité visuelle bleue
st.markdown(
    """
    <div style="background-color:#286FA8;padding:16px 22px;border-radius:10px;margin-bottom:16px;">
        <h1 style="color:#FFFFFF;margin:0;font-size:1.85rem;">CAMPUS-ASSIST NLP</h1>
        <p style="color:#EAF1F8;margin:4px 0 0 0;font-size:0.95rem;">
            Assistant pédagogique intelligent — Master 2
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

ENGINE_LABELS = {
    "tfidf": "TF-IDF (recherche lexicale)",
    "embeddings": "Embeddings MiniLM (recherche sémantique)",
    "hybrid": "Hybride (TF-IDF + Embeddings)",
}

# Barre latérale
st.sidebar.header("Navigation")
page = st.sidebar.radio("Aller à", ["Assistant", "Corpus", "À propos"])

st.sidebar.divider()
st.sidebar.header("Paramètres NLP")
phase = st.sidebar.selectbox("Mode de fonctionnement", ["NLP avancé", "Phase 1"])
method = st.sidebar.selectbox(
    "Moteur NLP",
    options=list(ENGINE_LABELS.keys()),
    format_func=lambda k: ENGINE_LABELS[k],
    disabled=(phase == "Phase 1"),
)

st.sidebar.divider()
try:
    health()
    st.sidebar.success("API FastAPI : disponible")
    api_online = True
except APIError as exc:
    st.sidebar.error("API FastAPI : indisponible")
    st.sidebar.caption(str(exc))
    api_online = False

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Bonjour ! Posez une question sur le cours de NLP. "
                "Je réponds uniquement à partir de passages vérifiés du corpus "
                "et je m'abstiens si aucune preuve suffisante n'est trouvée."
            ),
            "sources": [],
            "status": "info",
            "method": None,
            "predicted_type": None,
            "top_score": None,
            "threshold": None,
        }
    ]

if page == "Assistant":
    col_title, col_btn = st.columns([4, 1])
    with col_title:
        st.header("Assistant pédagogique")
        if phase == "Phase 1":
            st.caption("Mode actif : **Phase 1** (aucun moteur NLP activé)")
        else:
            st.caption(f"Mode actif : **NLP avancé** — {ENGINE_LABELS[method]}")
    with col_btn:
        if st.button("Nouvelle conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Historique conversationnel
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            status = msg.get("status")
            if status == "abstention":
                st.warning(msg["content"])
            elif status == "error":
                st.error(msg["content"])
            elif status == "phase1":
                st.info(msg["content"])
            else:
                st.write(msg["content"])

            # Métadonnées explicables du résultat
            meta_parts = []
            if msg.get("method"):
                meta_parts.append(f"Moteur : `{msg['method']}`")
            if msg.get("top_score") is not None and msg.get("threshold") is not None:
                meta_parts.append(
                    f"Score top-1 : `{msg['top_score']:.3f}` (seuil : `{msg['threshold']:.3f}`)"
                )
            if msg.get("predicted_type"):
                meta_parts.append(f"Catégorie prédite (classifieur) : `{msg['predicted_type']}`")
            if msg.get("latency_ms") is not None:
                meta_parts.append(f"Latence : `{msg['latency_ms']:.1f} ms`")
            if meta_parts:
                st.caption(" | ".join(meta_parts))

            for src in msg.get("sources", []):
                title = (
                    f"Source : {src.get('passage_id', '?')} — "
                    f"Ch. {src.get('chapitre', '?')}, p. {src.get('page_pdf', '?')} "
                    f"(score : {src.get('score', 0.0):.3f})"
                )
                with st.expander(title):
                    st.write(src.get("texte_extrait", ""))
                    st.caption(
                        f"Chapitre : {src.get('chapitre', '?')} | "
                        f"Section : {src.get('section', '?')} | "
                        f"Page PDF : {src.get('page_pdf', '?')}"
                    )

    question = st.chat_input("Posez votre question sur le cours de NLP...")
    if question is not None:
        cleaned = question.strip()
        if not cleaned:
            st.warning("Veuillez saisir une question non vide.")
        else:
            st.session_state.messages.append(
                {"role": "user", "content": cleaned, "sources": []}
            )
            if phase == "Phase 1":
                result = {
                    "content": "Recherche NLP non disponible en phase 1.",
                    "sources": [],
                    "status": "phase1",
                }
            else:
                try:
                    data = answer(cleaned, method=method)
                    result = {
                        "content": data.get("message", "Aucune réponse."),
                        "sources": data.get("sources", []),
                        "status": data.get("status", "passage_retrouve"),
                        "method": data.get("method"),
                        "top_score": data.get("top_score"),
                        "threshold": data.get("threshold"),
                        "latency_ms": data.get("latency_ms"),
                        "predicted_type": data.get("predicted_type"),
                    }
                except APIError as exc:
                    result = {
                        "content": f"Service indisponible : {exc}",
                        "sources": [],
                        "status": "error",
                    }
            st.session_state.messages.append({"role": "assistant", **result})
            st.rerun()

elif page == "Corpus":
    st.header("Explorer le corpus")
    chap_options = ["Tous"]
    if api_online:
        try:
            chap_options += [str(c) for c in request_json("GET", "/chapitres", timeout=5)]
        except APIError:
            pass

    c1, c2, c3 = st.columns([1.2, 2.3, 1.0])
    with c1:
        selected_chap = st.selectbox("Chapitre", options=chap_options)
    with c2:
        keyword = st.text_input("Filtrer par mot-clé", placeholder="Ex : tokenisation, TF-IDF, attention...")
    with c3:
        offset = st.number_input("Décalage", min_value=0, value=0, step=20)

    try:
        items = passages(
            limit=20,
            offset=int(offset),
            chapitre=selected_chap,
            q=keyword,
        )
        if not items:
            st.info("Aucun passage ne correspond à ces critères.")
        else:
            st.caption(f"{len(items)} passage(s) affiché(s) (offset={int(offset)}).")
            for item in items:
                label = (
                    f"{item['passage_id']} — Chapitre {item.get('chapitre', '?')} | "
                    f"Page {item.get('page_pdf', '?')}"
                )
                with st.expander(label):
                    st.write(item["texte_extrait"])
                    st.caption(
                        f"Identifiant : {item['passage_id']} | "
                        f"Chapitre : {item.get('chapitre', '?')} | "
                        f"Section : {item.get('section', '?')} | "
                        f"Page PDF : {item.get('page_pdf', '?')}"
                    )
    except APIError as exc:
        st.error(f"Impossible de consulter le corpus : {exc}")

else:
    st.header("À propos")
    st.markdown(
        """
        **CAMPUS-ASSIST NLP** est un assistant pédagogique développé dans le cadre du
        projet intégrateur de **Master 2**. Son principe est de retrouver des passages
        vérifiables du cours de NLP à partir d'une question, avec **citation explicite
        de la source** et **abstention** lorsque le corpus ne contient pas de preuve suffisante.
        """
    )

    if api_online:
        try:
            s = stats()
            m1, m2, m3 = st.columns(3)
            m1.metric("Passages indexés", s.get("passages", 0))
            m2.metric("Questions annotées", s.get("questions", 0))
            m3.metric("Requêtes historique", s.get("historique", 0))
            if s.get("thresholds"):
                st.caption(f"Seuils d'abstention calibrés sur DEV : `{s['thresholds']}`")
        except APIError:
            st.warning("Statistiques indisponibles.")

    st.subheader("Fonctionnalités réellement implémentées")
    st.markdown(
        """
        - **Phase 1** : Base relationnelle SQLite (`passages`, `questions`, `historique`), import idempotent contrôlé, API FastAPI, interface Streamlit 3 pages sans réponse fictive.
        - **Phase 2** : Pipeline de normalisation et tokenisation française préservant les négations et les sigles techniques (`TF-IDF`, `auto-attention`, `3,14`).
        - **Phase 3** : Moteur de recherche lexicale **TF-IDF** (unigrammes/bigrammes) évalué sur un split DEV/TEST gelé.
        - **Phase 4** : Classification supervisée du type de question et de la difficulté (`MultinomialNB`, `LogisticRegression`, `LinearSVC`, `MLP`) avec comparaison stratifiée vs groupée par `passage_id`.
        - **Phase 5** : Moteur de recherche sémantique (**`paraphrase-multilingual-MiniLM-L12-v2`**) et moteur **hybride** (TF-IDF + Embeddings).
        - **Phase 6** : Comparaison et fine-tuning **Transformer (`camembert-base`)** avec expérience d'ablation.
        - **Phase 7** : Réponse extractive sourcée avec **calibration des seuils d'abstention** sur DEV.
        """
    )

    st.subheader("Limites et éthique")
    st.markdown(
        """
        - Les réponses de référence (`reponse_reference`) du CSV sont réservées à l'évaluation et **ne sont jamais utilisées en production**.
        - L'historique conversationnel affiché dans Streamlit est conservé uniquement en session navigateur (mémoire temporaire).
        - Un score de similarité élevé indique une proximité lexicale ou sémantique, pas une garantie absolue d'exactitude : référez-vous toujours au passage source et au cours original.
        """
    )
