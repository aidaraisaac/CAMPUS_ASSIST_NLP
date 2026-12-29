# Rapport scientifique — CAMPUS-ASSIST NLP (Master 2)

**Titre** : *Du corpus annoté à un assistant pédagogique fiable, explicable et évalué*  
**Date d'exécution** : 29 décembre 2026  
**Dépôt / Commit de base** : `2d03186f310dfade74a58a42823cadd1658cc0df`

---

## 1. Objectif et architecture du système

CAMPUS-ASSIST NLP est un assistant pédagogique fondé sur la **recherche de passages vérifiables** dans un cours de NLP (7 chapitres, 162 passages, 178 questions annotées). Conformément au cahier des charges :
- La **phase 1** est strictement séparée des phases NLP (base SQLite relationnelle, import idempotent, API FastAPI, interface Streamlit 3 pages affichant « Recherche NLP non disponible en phase 1 » sans aucune réponse fictive).
- Le frontend Streamlit (`frontend/app.py`) communique **exclusivement par HTTP** avec l'API FastAPI (`backend/main.py`) via `frontend/api_client.py`.
- Les réponses humaines de référence (`reponse_reference`) sont réservées à l'évaluation et **ne sont jamais retournées ni utilisées** pour fabriquer une réponse en production.
- Toute réponse est extractive, sourcée (`passage_id`, `chapitre`, `section`, `page_pdf`, `score`), ou remplacée par une **abstention explicite** lorsque le score est inférieur au seuil calibré sur DEV.

---

## 2. Audit du corpus et intégrité des données

- **Fichier source** : `data/Dataset_CAMPUS_ASSIST.csv` (178 lignes, 13 colonnes, encodage `utf-8-sig`, séparateur `;`, 0 valeur manquante).
- **Conversion traçable** : généré depuis `data/Dataset_CAMPUS_ASSIST_complete.xlsx` (feuille `Corpus_et_annotations`) via `backend/convert_xlsx.py` sans modifier le fichier `.xlsx` original (correction de la faute de frappe `reponse_referencre` → `reponse_reference` et `status` → `statut`, harmonisation de casse/accents).
- **Base SQLite (`database/campus_assist.db`)** :
  - `passages` : **162** passages distincts (7 chapitres : ch.1=18, ch.2=25, ch.3=22, ch.4=26, ch.5=25, ch.6=25, ch.7=21).
  - `questions` : **178** questions uniques (`PRAGMA foreign_keys = ON`), **0 ligne rejetée** (`reports/lignes_rejetees.csv`).
  - `historique` : journalise les questions saisies via `POST /answer`.
- **Distributions des annotations** :
  - `repondabilite` : `répondable` = **167**, `non répondable` = **11**.
  - `difficulte` : `moyenne` = **110**, `facile` = **43**, `difficile` = **25**.
  - `statut` : `à valider` = **154**, `valide` = **24**.
  - `type` : `explication` (51), `calcul` (36), `définition` (30), `comparaison` (19), `factuelle` (13), `énumération` (11), `procédure` (7), `application` (4), `exemple` (3), `fait` (2), `cause et solution` (2).
- **Longueurs des passages** (en tokens normalisés) : min = 26, médiane = 98, moyenne = 108,7, max = 330 ; **44 passages / 162 (27,2 %)** dépassent 128 mots.
- **Split gelé (`data/split_questions.csv`)** : 70 % DEV / 30 % TEST stratifié sur `repondabilite` (graine `42`).
  - DEV : **124** questions (116 répondables, 8 non répondables).
  - TEST : **54** questions (51 répondables, 3 non répondables).
  - **Limitation identifiée** : 6 `passage_id` sont partagés entre DEV et TEST en raison de passages multi-questions (1,10 question/passage en moyenne, max 3). Pour la classification, ce biais est explicitement mesuré via `StratifiedGroupKFold`.

---

## 3. Prétraitement NLP (Phase 2)

Trois variantes évaluées via `python -m nlp.experiment_preprocess` (`reports/preprocess_stats.csv`, `reports/longueurs.png`) :

| Variante | Taille du vocabulaire | Tokens totaux | Hapax |
| :--- | ---: | ---: | ---: |
| `A_brut` (découpage espaces) | 5 317 | 21 995 | 3 264 |
| `B_normalise` (NFKC, minuscules, apostrophes, sigles, `n'`→`ne`) | 3 257 | 20 168 | 1 588 |
| `C_sans_mots_vides` (filtrage stopwords français) | 3 206 | 13 326 | 1 588 |

- La normalisation réduit le vocabulaire de **38,7 %** et les hapax de **51,3 %**.
- Les négations (`ne`, `pas`, `non`, `sans`, `ni`, `jamais`, `aucun`, `impossible`) sont **explicitement conservées** dans les trois variantes afin d'éviter toute inversion sémantique.
- Les nombres décimaux (`3,14`) et termes à trait d'union (`TF-IDF`, `auto-attention`) sont préservés comme unités atomiques.

---

## 4. Recherche lexicale, sémantique et hybride (Phases 3 & 5)

Protocole équitable : **exactement les mêmes 162 passages indexés**, et les mêmes questions répondables sur DEV (`n=116`) et TEST (`n=51`).

### 4.1. Comparaison TF-IDF sur DEV (`reports/tfidf_dev.csv`, `n=116`)

| Config | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Latence médiane (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `A_1-1` (sklearn défaut, unigrammes) | 0,716 | 0,879 | 0,931 | 0,801 | 2,053 |
| `A_1-2` (sklearn défaut, 1-2 grammes) | 0,776 | 0,897 | 0,931 | 0,840 | 2,451 |
| `B_1-1` (normalisé, unigrammes) | 0,759 | 0,888 | 0,922 | 0,821 | 2,002 |
| `B_1-2` (normalisé, 1-2 grammes) | 0,793 | 0,922 | 0,948 | 0,859 | 4,142 |
| `C_1-1` (sans mots vides, unigrammes) | 0,793 | 0,888 | 0,948 | 0,852 | 1,975 |
| **`C_1-2` (sans mots vides, 1-2 grammes)** | **0,793** | **0,940** | **0,957** | **0,869** | **2,196** |

### 4.2. Comparaison TF-IDF vs Embeddings vs Hybride (`reports/semantic_dev.csv` & `reports/semantic_test_final.csv`)

Modèle d'embeddings : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions, troncature à 128 sous-mots).

**Sur DEV (`n=116`)** :

| Méthode | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Latence méd. (ms) | Temps index (s) | Mémoire index (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tfidf_C_1-2` | **0,793** | **0,940** | **0,957** | **0,869** | **2,336** | **0,205** | **232,1** |
| `embeddings_minilm` | 0,517 | 0,707 | 0,767 | 0,611 | 37,955 | 116,856 | 243,0 |
| `hybrid_rrf` (k=60) | 0,698 | 0,879 | 0,940 | 0,792 | 43,730 | 117,061 | 475,1 |
| **`hybrid_weighted_0.4`** | 0,776 | 0,922 | **0,957** | 0,851 | 42,015 | 117,061 | 475,1 |
| `hybrid_weighted_0.5` | 0,741 | 0,897 | 0,940 | 0,822 | 42,918 | 117,061 | 475,1 |
| `hybrid_weighted_0.6` | 0,690 | 0,862 | 0,897 | 0,779 | 40,708 | 117,061 | 475,1 |

**Sur TEST final gelé (`n=51`)** :

| Méthode | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Latence méd. (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`tfidf_C_1-2`** | **0,804** | **0,882** | **0,902** | **0,845** | **2,267** |
| `embeddings_minilm` | 0,490 | 0,647 | 0,725 | 0,564 | 40,728 |
| `hybrid_weighted_0.4` | **0,804** | **0,882** | 0,882 | 0,837 | 40,407 |

**Complémentarité top-1 sur DEV** (`artifacts/semantic_meta.json`) : les deux moteurs réussissent sur 51 questions, TF-IDF seul sur 41, **Embeddings seul sur 9**, et les deux échouent sur 15. Exemples où MiniLM rattrape une erreur TF-IDF : `CH5-Q024` (LSTM / gradient qui s'évanouit, absent du top-5 TF-IDF), `CH5-Q020` (propagation avant), `CH3-Q009` (limites du sac de mots, rang 4 TF-IDF), `CH6-Q025` (LoRA, rang 2 TF-IDF).

**Pourquoi MiniLM est-il en retrait globalement ?**
1. **Troncature** : 44/162 passages dépassent 128 mots (donc encore davantage en sous-mots), perdant une partie importante des définitions situées en fin de passage.
2. **Spécialisation technique** : les sigles et symboles exacts (`TF-IDF`, `fit_transform()`, `z2`, `softmax`, `LoRA`) sont fortement discriminants en TF-IDF mais dilués par un modèle générique de paraphrase.

Graphique comparatif : [`comparaison_retrieval.png`](comparaison_retrieval.png).

---

## 5. Classification supervisée et fine-tuning Transformer (Phases 4 & 6)

### 5.1. Cible principale : `type` (7 classes avec effectif ≥ 5 ; n=167 : DEV=120, TEST=47)

Classes exclues (effectif < 5, insuffisant pour stratification) : `application` (4), `exemple` (3), `fait` (2), `cause et solution` (2).

**Comparaison validation croisée stratifiée vs groupée par `passage_id` sur DEV** (`reports/classification_type_cv.csv`) :

| Modèle | Split | Accuracy | Macro-F1 (moy ± écart-type) |
| :--- | :--- | ---: | ---: |
| `MultinomialNB` | StratifiedKFold-4 | 0,583 | 0,378 ± 0,062 |
| `MultinomialNB` | StratifiedGroupKFold-4 | 0,592 | 0,367 ± 0,060 |
| `LogisticRegression` | StratifiedKFold-4 | 0,683 | 0,590 ± 0,049 |
| **`LogisticRegression`** | **StratifiedGroupKFold-4** | **0,675** | **0,544 ± 0,119** |
| `LinearSVC` | StratifiedKFold-4 | 0,683 | 0,597 ± 0,045 |
| `LinearSVC` | StratifiedGroupKFold-4 | 0,658 | 0,537 ± 0,126 |
| `MLP` | StratifiedKFold-4 | 0,617 | 0,528 ± 0,091 |
| `MLP` | StratifiedGroupKFold-4 | 0,617 | 0,484 ± 0,076 |

> **Observation méthodologique** : pour **tous** les modèles, la macro-F1 baisse de 1 à 6 points lorsqu'on groupe par `passage_id` (ex. `LinearSVC` : 0,597 → 0,537 ; `LogisticRegression` : 0,590 → 0,544), illustrant le biais optimiste lié aux questions partageant le même passage.

**Comparaison finale sur TEST gelé (`n=47`) — Modèles classiques, Embeddings figés et CamemBERT fine-tuné** (`reports/classification_type_test.csv` & `reports/transformer_comparison.csv`) :

| Méthode | Accuracy | Précision macro | Rappel macro | Macro-F1 | IC 95 % Macro-F1 | F1 pondéré | Temps entraînement | Latence inférence |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `MultinomialNB` | 0,553 | 0,386 | 0,352 | 0,340 | [0,213 ; 0,482] | 0,494 | 0,086 s | — |
| `LogisticRegression` *(sélectionné DEV)* | 0,617 | 0,478 | 0,507 | 0,462 | [0,305 ; 0,607] | 0,577 | 0,154 s | — |
| `MLP` | 0,489 | 0,420 | 0,349 | 0,347 | [0,195 ; 0,506] | 0,459 | 3,257 s | — |
| `A_TFIDF_LinearSVC` | **0,660** | 0,505 | 0,537 | 0,495 | [0,341 ; 0,655] | **0,620** | **0,023 s** | 0,134 ms/q |
| `B_Embeddings_LogReg` (MiniLM figé) | 0,617 | 0,458 | **0,548** | 0,489 | — | 0,601 | 9,523 s | **0,009 ms/q** |
| **`B_Embeddings_LinearSVC` (MiniLM figé)** | 0,617 | 0,501 | 0,540 | **0,516** | — | 0,606 | 9,519 s | 0,014 ms/q |
| `C_CamemBERT_finetuned_L128` (ep=6) | 0,574 | **0,517** | 0,489 | 0,449 | — | 0,562 | 347,110 s | 110,400 ms/q |

Matrices de confusion : [`confusion_matrix_type.png`](confusion_matrix_type.png), [`confusion_matrix_camembert.png`](confusion_matrix_camembert.png).  
Les classes minoritaires (`comparaison`, `n_test=2` ; `procédure`, `n_test=3`) expliquent la variance élevée de la macro-F1. Avec seulement **96 questions d'entraînement interne** pour 7 classes, le fine-tuning complet de `camembert-base` (110M paramètres) sous-performe face aux embeddings figés (`0,449` vs `0,516`) tout en étant **~15 000× plus lent** à entraîner que TF-IDF+LinearSVC.

### 5.2. Tâche secondaire : `difficulte` (3 classes, n=178 : DEV=124, TEST=54)

`MultinomialNB` s'effondre vers la classe majoritaire `moyenne` (`macro-F1 = 0,243`). `LogisticRegression` obtient le meilleur équilibre sur TEST (`accuracy = 0,574`, `macro-F1 = 0,436`, IC 95 % `[0,294 ; 0,584]`), devant `MLP` (`0,370`) et `LinearSVC` (`0,339`). Matrice : [`confusion_matrix_difficulte.png`](confusion_matrix_difficulte.png).

### 5.3. Expériences d'ablation (`reports/ablation_results.csv`)

| Ablation | Variable testée | Accuracy | Macro-F1 |
| :--- | :--- | ---: | ---: |
| `TFIDF_SVC_unigrammes_seuls` | n-grammes `(1,1)` vs `(1,2)` | 0,574 | 0,446 |
| `TFIDF_SVC_avec_normalisation` | normalisation complète, `(1,2)` | **0,660** | 0,495 |
| `TFIDF_SVC_sans_normalisation` | casse/ponctuation conservées, `(1,2)` | 0,638 | **0,542** |
| `TFIDF_SVC_train_50pct` (moy. 3 graines) | 50 % des données DEV | 0,574 | 0,455 |
| `TFIDF_SVC_train_75pct` (moy. 3 graines) | 75 % des données DEV | 0,610 | 0,500 |
| `TFIDF_SVC_train_100pct` (moy. 3 graines) | 100 % des données DEV | **0,660** | 0,495 |
| `CamemBERT_max_length_64` (ep=6) | longueur max 64 tokens | 0,574 | 0,449 |
| `CamemBERT_max_length_128` (ep=6) | longueur max 128 tokens | 0,574 | 0,449 |

- Les **bigrammes** apportent un gain net en classification (`+8,6` pts d'accuracy, `+4,9` pts de macro-F1).
- Passer `max_length` de 64 à 128 pour CamemBERT ne change rien, car toutes les questions tiennent en moins de 64 sous-mots.
- La hausse monotone avec la taille de train (`0,574 → 0,610 → 0,660`) confirme que le jeu de données reste un facteur limitant majeur.

---

## 6. Réponse sourcée et calibration de l'abstention (Phase 7)

Seuils calibrés **exclusivement sur DEV** (`reports/calibration_seuils.csv`, `reports/calibration_seuils.png`, `artifacts/thresholds.json`) :

| Moteur | Seuil DEV | Score moy. rép. (TEST) | Score moy. non rép. (TEST) | F1-macro abstention (TEST) | Couverture répondables (TEST) | Abstention non rép. (TEST) | Fausses rép. non rép. (TEST) | Précision source si rép. (TEST) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tfidf` (sans seuil) | 0,000 | 0,277 | 0,117 | 0,486 | 1,000 | 0,000 | 1,000 | 0,759 |
| **`tfidf` (calibré)** | **0,082** | 0,277 | 0,117 | **0,740** | **1,000** | **0,333** | **0,667** | **0,774** |
| `embeddings` (sans seuil) | 0,000 | 0,666 | 0,519 | 0,486 | 1,000 | 0,000 | 1,000 | 0,463 |
| `embeddings` (calibré) | 0,449 | 0,666 | 0,519 | 0,685 | 0,980 | 0,333 | 0,667 | 0,481 |
| `hybrid` (sans seuil) | 0,000 | 0,414 | 0,238 | 0,486 | 1,000 | 0,000 | 1,000 | 0,759 |
| `hybrid` (calibré) | 0,226 | 0,414 | 0,238 | 0,647 | 0,961 | 0,333 | 0,667 | **0,804** |

- Sur TEST, le seuil TF-IDF (`0,0823`) fait chuter les fausses réponses sur questions non répondables de **100 % à 66,7 %** sans perdre un seul passage répondable (**100 % de couverture**).
- **Limite cruciale** : l'échantillon de questions non répondables est très faible (11 au total : 8 DEV, 3 TEST) et comporte surtout des questions *pièges intra-domaine* (ex. montant précis supprimé après ALPAC ou loi burkinabè précise), plus difficiles à filtrer qu'une question purement hors sujet (ex. sport/météo).

---

## 7. Tableau expérimental récapitulatif obligatoire

| Expérience | Mesure principale | Autres mesures clés |
| :--- | :--- | :--- |
| Recherche TF-IDF (`C_1-2`, TEST) | `Recall@5 = 0,902`, `MRR@5 = 0,845` | `Recall@1 = 0,804`, latence `2,27 ms`, 24 erreurs DEV catégorisées |
| Recherche embeddings (`MiniLM`, TEST) | `Recall@5 = 0,725`, `MRR@5 = 0,564` | Mémoire `243 KB`, temps index `116,9 s`, latence `40,7 ms` |
| Recherche hybride (`weighted 0.4`, TEST) | `Recall@5 = 0,882`, `MRR@5 = 0,837` | `Recall@1 = 0,804`, mémoire `475 KB`, latence `40,4 ms` |
| Classification NB / LR / SVM / MLP (`type`, TEST) | `Macro-F1` : `0,340` / `0,462` / `0,495` / `0,347` | Accuracy `0,553`–`0,660`, IC 95 %, matrices de confusion |
| Transformer (`CamemBERT` fine-tuné, TEST) | `Macro-F1 = 0,449` | Train `347,1 s`, inférence `110,4 ms/q`, embeddings figés `0,516` |
| Réponse sourcée & abstention (`tfidf`, TEST) | `Précision source = 0,774`, citation 100 % SQLite | `Taux abstention non rép. = 0,333` (vs `0,000` sans seuil), 0 fuite `reponse_reference` |

---

## 8. Analyse qualitative des erreurs TF-IDF (24 erreurs DEV)

Fichier complet annoté : [`erreurs_tfidf_dev.csv`](erreurs_tfidf_dev.csv).

| Catégorie | Nb | Exemple représentatif | Cause probable & piste testable |
| :--- | ---: | :--- | :--- |
| `decoupage_contexte_adjacent` | 7 | `CH5-Q024` (LSTM vs gradient évanouissant), `CH6-Q007` (exemple self-attention) | Le passage précédent/suivant contient le terme vedette de la question ; tester un découpage avec recouvrement (chunk overlap) ou une fenêtre contextuelle. |
| `passage_multi_pertinent` | 4 | `CH1-Q007` (token défini en CH1 et CH2), `CH3-Q015` (`transform()` vs `fit_transform()`) | Plusieurs passages répondent légitimement ; annoter plusieurs `passage_id` pertinents par question. |
| `paraphrase_lexicale` | 4 | `CH3-Q009` (limites du sac de mots), `CH5-Q013` (échantillonnage négatif) | Faible recouvrement lexical entre question et début de passage ; la fusion hybride TF-IDF + embeddings améliore certains cas. |
| `ambiguite_multi_passage` | 3 | `CH1-Q012` (similarité cosinus), `CH4-Q005` (split avant TF-IDF) | Concept repris dans plusieurs chapitres ; ajouter un filtre ou un re-ranking par contexte/chapitre. |
| `termes_generiques_partages` | 3 | `CH1-Q017` (`classifier_message`), `CH6-Q025` (LoRA) | Mots fréquents (« règles », « nombre de paramètres ») écrasent les termes techniques rares ; tester BM25 ou pondération des sigles. |
| `termes_techniques_et_bruit` | 1 | `CH3-Q014` (`TfidfVectorizer`) | Extraction PDF et tokens techniques bruités ; nettoyer les artefacts de mise en page PDF. |
| `normalisation_formules_symboles` | 1 | `CH5-Q020` (`z2`, `p`, `x`, `y`) | Variables mathématiques courtes peu discriminantes en sac de mots ; préserver les expressions symboliques. |
| `morphologie_flexion_et_sigle` | 1 | `CH6-Q018` (`préentraîné` / BERT) | Absence de lemmatisation/racinisation française ; tester un stemmer léger ou modèle français dédié. |

---

## 9. Verdicts sur les hypothèses de recherche (H1–H4)

- **H1 : Les bigrammes améliorent la recherche TF-IDF sur les termes techniques du cours.**  
  → **Confirmée sur DEV** : dans les 3 variantes de prétraitement, passer de `(1,1)` à `(1,2)` améliore `MRR@5` et `Recall@1/3` (`A` : `0,801 → 0,840`, `B` : `0,821 → 0,859`, `C` : `0,852 → 0,869`).
- **H2 : Les embeddings multilingues améliorent le rappel sur les paraphrases.**  
  → **Infirmée sur le rappel global, nuancée sur les cas sémantiques** : `embeddings_minilm` obtient un `Recall@5` global inférieur (`0,725` vs `0,902` sur TEST), en partie à cause de la troncature à 128 sous-mots et du vocabulaire technique. Toutefois, sur DEV, il retrouve en top-1 **9 questions ratées par TF-IDF** (dont des paraphrases comme `CH3-Q009` et `CH5-Q024`).
- **H3 : Le fine-tuning Transformer améliore la macro-F1, au prix d'un coût supérieur.**  
  → **Infirmée sur la macro-F1 dans ce petit corpus** (`CamemBERT` : `0,449` vs `TF-IDF + LinearSVC` : `0,495` vs `Embeddings figés + LinearSVC` : `0,516`), avec un coût **très supérieur confirmé** (`347,1 s` d'entraînement et `110,4 ms/q` d'inférence sur CPU).
- **H4 : Un seuil d'abstention calibré réduit les réponses incorrectes sur les questions hors corpus.**  
  → **Confirmée avec réserve d'effectif** : sur TEST, les fausses réponses sur questions non répondables passent de **100 % à 66,7 %** (`tfidf`, `embeddings` et `hybrid`) tout en conservant `96,1 %–100 %` de couverture sur les questions répondables. La petite taille du sous-ensemble non répondable (`n=3` en TEST) empêche toutefois une estimation statistique précise.

---

## 10. Éthique, limites et reproductibilité

### Limites & éthique
- **Taille du corpus** : 162 passages et 178 questions (dont seulement 11 non répondables) limitent la puissance statistique et favorisent les approches frugales (TF-IDF, embeddings figés).
- **Statut des annotations** : 154/178 questions portent le statut `à valider` ; une relecture humaine croisée est recommandée.
- **Intégrité et transparence** : aucune donnée personnelle sensible intégrée ; `reponse_reference` strictement isolée de l'inférence ; distinction claire entre *extrait cité*, *catégorie prédite par classifieur* et *abstention*.

### Traçabilité technique
- **Python** : `3.13.7` (Windows x64)
- **Matériel** : CPU 4 threads logiques, 23,9 Go RAM (aucun GPU requis)
- **SHA-256 `Dataset_CAMPUS_ASSIST.csv`** : `F7BE9B17DECCDFA0628E933B9B18DFB51CAEDC25A6F8740346216EF75CDCBE73`
- **SHA-256 `split_questions.csv`** : `9772A17AC3F3538135C1796DEF147AE65BEEDED5FC9F4CED7F072F49FC4A3655`
- **Versions figées** : voir `requirements.txt` (`torch==2.16.0+cpu`, `transformers==5.27.1`, `sentence-transformers==6.3.0`, `scikit-learn==1.9.1`, `fastapi==0.162.4`, `streamlit==1.67.0`).
- **Graine aléatoire** : `42` (et `{42, 43, 44}` pour l'ablation de taille d'entraînement).
