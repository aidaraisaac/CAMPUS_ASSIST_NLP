# frontend/app.py
import requests
import streamlit as st

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="CAMPUS-ASSIST NLP", layout="wide")
st.title("CAMPUS-ASSIST NLP")
st.caption("Assistant pédagogique intelligent")

page = st.sidebar.radio("Navigation", ["Assistant", "Corpus", "À propos"])


def fetch(path, params=None):
    try:
        response = requests.get(API + path, params=params, timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        st.error("API indisponible. Vérifiez que le serveur FastAPI est lancé.")
        return None


if page == "Assistant":
    st.header("Poser une question")
    question = st.text_input("Question sur le cours")
    if st.button("Rechercher"):
        st.info("Recherche NLP non disponible en phase 1.")
        if question.strip():
            st.caption("La question a été saisie, sans calcul de réponse.")

elif page == "Corpus":
    st.header("Corpus")
    offset = st.number_input("Décalage", min_value=0, value=0, step=20)
    rows = fetch("/passages", {"limit": 20, "offset": int(offset)})
    if rows is not None:
        if not rows:
            st.warning("Aucun passage à cet emplacement.")
        for item in rows:
            st.subheader(str(item["passage_id"]))
            st.write(item["texte_extrait"])
            st.caption(f"Chapitre : {item['chapitre']} | "
                       f"Section : {item['section']} | "
                       f"Page : {item['page_pdf']}")

else:
    st.header("À propos")
    st.write("Assistant pédagogique fondé sur les passages du cours.")
    st.info("Phase 1 : consultation du corpus ; NLP non activé.")