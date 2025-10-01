import streamlit as st
import pandas as pd
from pycaret.datasets import get_data
from pycaret.clustering import setup, create_model, pull, assign_model, plot_model, ClusteringExperiment
import matplotlib.pyplot as plt
from dotenv import dotenv_values
import numpy as np
from openai import OpenAI
import os
import re
st.title('Generator Kampanii reklamowych')
@st.cache_data
def load_pycaret_dataset(name: str):
    return get_data(name)
def get_openai_key() -> str | None:
    # 1) session_state (manual input stored for this session)
    if "openai_api_key" in st.session_state and st.session_state["openai_api_key"]:
        return st.session_state["openai_api_key"].strip()

    # 2) Streamlit secrets (deployment-friendly)
    try:
        secrets_obj = getattr(st, "secrets", None)
        if secrets_obj:
            for key_name in ("OPENAI_API_KEY", "OPENAIAPIKEY", "openai_api_key"):
                try:
                    val = secrets_obj.get(key_name, None)
                except Exception:
                    val = None
                if val:
                    return str(val).strip()
    except Exception:
        pass

    # 3) Environment variables
    for key_name in ("OPENAI_API_KEY", "OPENAIAPIKEY", "openai_api_key"):
        env_val = os.getenv(key_name)
        if env_val:
            return env_val.strip()

    # 4) .env file (local dev)
    try:
        env_values = dotenv_values(".env")
        for key_name in ("OPENAI_API_KEY", "OPENAIAPIKEY", "openai_api_key"):
            if key_name in env_values and env_values[key_name]:
                return str(env_values[key_name]).strip()
    except Exception:
        pass

    return None


def build_cluster_prompt(clustered_df: pd.DataFrame, columns: list[str], sample_rows_per_cluster: int = 20, language: str = "pl") -> str:
    usable_columns = [c for c in columns if c in clustered_df.columns and c != "Cluster"]
    if not usable_columns:
        usable_columns = [c for c in clustered_df.columns if c != "Cluster"]

    # Preserve original order of cluster appearance to avoid mixed-type sort issues
    clusters = list(pd.unique(clustered_df["Cluster"]))
    parts: list[str] = []

    header = (
        "Jesteś analitykiem marketingowym i specjalistą ds. segmentacji klientów. "
        "Na podstawie poniższych danych tabelarycznych członków klastrów opisz każdy klaster. "
        "Zwracaj uwagę na cechy różnicujące klastry między sobą. Odpowiadaj po polsku.\n\n"
        "Dla każdego klastra podaj: 1) zwięzły opis persony, 2) kluczowe potrzeby i motywacje, "
        "3) potencjalne bariery, 4) wartość oferty, 5) rekomendacje marketingowe (kanały, przekaz, oferta), "
        "6) propozycje KPI. Unikaj identyfikowalnych danych osobowych.\n"
    )
    parts.append(header)

    # Rozkład liczebności klastrów
    counts = clustered_df["Cluster"].value_counts()

    def label_to_str(label: object) -> str:
        if isinstance(label, (int, np.integer)):
            return str(int(label))
        if isinstance(label, float) and np.isfinite(label):
            return str(int(label)) if float(label).is_integer() else f"{label}"
        if isinstance(label, str):
            m = re.search(r"(-?\d+)\s*$", label)
            return m.group(1) if m else label
        return str(label)

    parts.append(
        "Rozkład liczebności klastrów:\n"
        + "\n".join([f"- Klaster {label_to_str(k)}: {int(v)}" for k, v in counts.items()])
        + "\n\n"
    )

    for cl in clusters:
        sub = clustered_df[clustered_df["Cluster"] == cl]
        sample = sub[usable_columns].head(sample_rows_per_cluster)
        csv_block = sample.to_csv(index=False)
        parts.append(
            f"Dane przykładowe dla klastra {label_to_str(cl)} (kolumny: {', '.join(usable_columns)}), pierwsze {len(sample)} rekordów:\n"
        )
        parts.append("```csv\n" + csv_block + "```\n")

    parts.append(
        "Na podstawie powyższych danych przygotuj porównanie klastrów w formie list punktowanych, a następnie krótki wniosek strategiczny.\n"
    )
    return "\n".join(parts)
# --- Funkcja do cache'owania plików użytkownika ---
@st.cache_data
def load_uploaded_file(file) -> pd.DataFrame:
    return pd.read_csv(file, sep=None, engine="python")

t1,t2,t3=st.tabs(["Wczytywanie danych","Clustrowanie danych",'Opis grupy i propozycja marketingu'])

with t1:
    uploaded_file = st.file_uploader("Wgraj plik CSV", type=["csv"])

    if uploaded_file is not None:
        df = load_uploaded_file(uploaded_file)
        st.success("✅ Załadowano dane z pliku ")
    else:
        datasets_index = get_data("index")
        dataset_names = datasets_index["Dataset"].tolist()
        chosen_dataset = st.selectbox("Wybierz przykładowy zbiór danych (PyCaret)", dataset_names)

        df = load_pycaret_dataset(chosen_dataset)
        st.success(f"✅ Załadowano dane z zestawu: {chosen_dataset} ")


    st.subheader("Podgląd danych")
    st.dataframe(df.head())

    st.subheader("Statystyki opisowe")
    st.dataframe(df.describe())



with st.sidebar:
    clusters_num = st.slider("📌 Wpisz ilość grup", min_value=2, max_value=20, value=3)
    # Wybór kolumn do klastrowania (domyślnie kolumny numeryczne, bez prawie unikalnych/ID)
    default_numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    high_card_cols = [c for c in default_numeric_cols if df[c].nunique(dropna=False) >= 0.9 * len(df)]
    suggested_cols = [c for c in default_numeric_cols if c not in high_card_cols] or default_numeric_cols
    selected_cols = st.multiselect(
        "Kolumny do klastrowania",
        options=df.columns.tolist(),
        default=suggested_cols,
    )
    enforce_exact_k = st.checkbox("Wymuś dokładnie N klastrów (wybiera tylko modele wspierające liczbę klastrów)", value=True)
with t2:
    if st.button("Uruchom klastrowanie"):
        # Tworzymy nowy eksperyment
        st.session_state['exp'] = ClusteringExperiment()
        exp=st.session_state['exp']
        # Konfiguracja (każdy exp jest izolowany)
        data_for_clustering = df[selected_cols] if selected_cols else df.select_dtypes(include=[np.number])
        exp.setup(data=data_for_clustering, session_id=123, verbose=False)

        # lista dostępnych algorytmów
        if enforce_exact_k:
            models = ["kmeans", "hclust", "birch", "gmm"]
        else:
            models = ["kmeans", "ap", "meanshift", "hclust", "dbscan", "optics", "birch", "gmm"]

        results_list = []
        best_score = -999
        best_model = None
        best_name = None

        for m in models:
            try:
                # num_clusters działa tylko w niektórych algorytmach
                if m in ["kmeans", "hclust", "birch", "gmm"]:
                    model = exp.create_model(m, num_clusters=clusters_num)
                else:
                    model = exp.create_model(m)

                results = exp.pull()  # wyniki dla modelu
                results["Model"] = m
                results_list.append(results)

                if "Silhouette" in results.columns:
                    score = results.loc[0, "Silhouette"]
                    if score > best_score:
                        best_score = score
                        best_model = model
                        best_name = m
            except Exception as e:
                st.warning(f"⚠️ Model {m} nie zadziałał: {e}")

    # tabela wyników
        if results_list:
            all_results = pd.concat(results_list, ignore_index=True)
            st.subheader("📊 Wyniki wszystkich modeli")
            st.dataframe(all_results)

        # najlepszy model
        if best_model is not None:
            st.subheader("🏆 Najlepszy model")
            st.write(f"{best_name} (Silhouette: {best_score:.3f})")
            st.write(best_model)

            # przypisanie klastrów
            clustered_df = exp.assign_model(best_model)
            st.subheader("📌 Dane z przypisanymi klastrami")
            st.dataframe(clustered_df.head())
            st.write("Rozkład grup:")
            st.dataframe(clustered_df["Cluster"].value_counts().rename_axis("Cluster").reset_index(name="Count"))

            # Persist to session for Tab 3 usage
            st.session_state["clustered_df"] = clustered_df
            st.session_state["selected_cols_for_clustering"] = selected_cols
            st.session_state["best_model_name"] = best_name
            st.session_state["clusters_num"] = clusters_num

            # wizualizacja
            st.subheader("🎨 Wizualizacja grup")
            plt.clf()
            fig=exp.plot_model(best_model, plot="cluster", display_format='streamlit')
with t3:
    st.subheader("Opisywanie grup oraz tworzenie kampanii marketingowych")
    existing_key = get_openai_key()

    clustered_df = st.session_state.get("clustered_df")
    if clustered_df is None:
        st.info("Najpierw uruchom klastrowanie w zakładce 'Clustrowanie danych'.")
    else:
        st.write("Dane dostępne do opisu (pierwsze wiersze):")
        st.dataframe(clustered_df.head())

        default_cols = st.session_state.get("selected_cols_for_clustering") or [c for c in clustered_df.columns if c != "Cluster"]
        prompt_cols = st.multiselect(
            "Wybierz kolumny, które mają wejść do promptu",
            options=[c for c in clustered_df.columns if c != "Cluster"],
            default=default_cols,
        )
        sample_n = st.slider("Liczba wierszy na klaster (próbka)", min_value=5, max_value=100, value=20, step=5)
        target_language = st.selectbox("Język odpowiedzi", options=["pl", "en"], index=0)

        prompt_text = build_cluster_prompt(clustered_df, prompt_cols, sample_rows_per_cluster=sample_n, language=target_language)

        st.text_area("Prompt do OpenAI (możesz edytować)", value=prompt_text, height=300)

        col_a, col_b = st.columns(2)
        with col_a:
            model_name = st.selectbox("Model", options=["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"], index=0)
        with col_b:
            temperature = st.slider("Temperatura", 0.0, 1.0, 0.4, 0.05)

        if not existing_key:
            st.warning("Brak klucza OpenAI – wprowadź go w tej zakładce powyżej lub skonfiguruj w środowisku.")

        if st.button("Wygeneruj opis z OpenAI", disabled=existing_key is None):
            try:
                client = OpenAI(api_key=existing_key) if existing_key else OpenAI()
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "Jesteś doświadczonym analitykiem marketingowym i specjalistą ds. segmentacji."},
                        {"role": "user", "content": prompt_text},
                    ],
                    temperature=temperature,
                )
                output = response.choices[0].message.content if response.choices else "Brak odpowiedzi."
                st.subheader("Opis klastrów")
                st.write(output)
            except Exception as e:
                st.error(f"Błąd podczas wywołania OpenAI: {e}")

    def mask(k: str) -> str:
        if not k:
            return "****"
        k = k.strip()
        return (k[:3] + "..." + k[-4:]) if len(k) >= 8 else "****"

    if existing_key:
        st.success(f"Wykryto klucz: {mask(existing_key)}")
    else:
        st.warning("Nie znaleziono klucza OpenAI w .env / zmiennych środowiskowych / secrets. Wprowadź go ręcznie poniżej.")

    manual_key = st.text_input("Wklej OpenAI API Key", type="password", placeholder="sk-...", help="Klucz zostanie zapisany tylko w tej sesji aplikacji.")
    if st.button("Zapisz klucz w sesji"):
        if manual_key:
            st.session_state["openai_api_key"] = manual_key.strip()
            st.success("Zapisano klucz dla bieżącej sesji.")
        else:
            st.warning("Podaj poprawny klucz API.")

    st.divider()
    
            