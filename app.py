from __future__ import annotations

import sqlite3
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from inference import predict_sentiment, predict_texts, preprocess_texts_for_model
from evaluation import evaluate_historical_holdout
from model import (
    ModelKind,
    ModelSelection,
    choose_model_kind,
    detect_model_resources,
    load_model_artifacts,
)
from reports import (
    build_pdf_report,
    build_report_archive,
    load_product_sentiment_rankings,
)


ROOT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = ROOT_DIR / "database.sqlite"
SENTIMENT_COLORS = {
    "Négatif": "#c46a32",
    "Neutre": "#89949b",
    "Positif": "#155d45",
}
PAGE_LABELS = {
    "Tableau de bord": "Accueil",
    "Analyse individuelle": "Analyse des avis",
    "Analyse massive": "Analyse massive",
    "Évaluation du modèle": "Évaluation du modèle",
    "Analyse des produits": "Analyse des produits",
    "Rapports": "Rapports",
}
PAGE_ICONS = {
    "Tableau de bord": "home",
    "Analyse individuelle": "rate_review",
    "Analyse massive": "upload_file",
    "Évaluation du modèle": "query_stats",
    "Analyse des produits": "inventory_2",
    "Rapports": "description",
}
CSV_CHUNK_SIZE = 5000
PREDICTION_BATCH_SIZE = 512
PREVIEW_LIMIT = 500


@st.cache_data(ttl=600, show_spinner=False)
def load_dashboard_data(database_path: str) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    path = Path(database_path)
    if not path.is_file():
        raise FileNotFoundError(f"Base de données introuvable : {path}")

    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        summary = pd.read_sql_query(
            """
            SELECT
                COUNT(*) AS total_reviews,
                COUNT(DISTINCT ProductId) AS product_count,
                AVG(Score) AS average_rating,
                100.0 * SUM(CASE WHEN Score >= 4 THEN 1 ELSE 0 END)
                    / NULLIF(SUM(CASE WHEN Score IS NOT NULL THEN 1 ELSE 0 END), 0)
                    AS satisfaction_rate,
                SUM(CASE WHEN Score IS NOT NULL THEN 1 ELSE 0 END) AS rated_reviews
            FROM Reviews
            """,
            connection,
        )
        sentiments = pd.read_sql_query(
            """
            SELECT
                CASE
                    WHEN Score >= 4 THEN 'Positif'
                    WHEN Score = 3 THEN 'Neutre'
                    ELSE 'Négatif'
                END AS sentiment,
                COUNT(*) AS reviews
            FROM Reviews
            WHERE Score IS NOT NULL
            GROUP BY sentiment
            """,
            connection,
        )
        monthly_reviews = pd.read_sql_query(
            """
            SELECT
                strftime('%Y-%m-01', Time, 'unixepoch') AS month,
                COUNT(*) AS reviews
            FROM Reviews
            WHERE Time IS NOT NULL
            GROUP BY month
            ORDER BY month
            """,
            connection,
        )
    finally:
        connection.close()

    if summary.empty or int(summary.loc[0, "total_reviews"]) == 0:
        raise ValueError("La table Reviews ne contient aucun avis à afficher.")
    if not monthly_reviews.empty:
        monthly_reviews["month"] = pd.to_datetime(monthly_reviews["month"], errors="raise")

    return summary.iloc[0], sentiments, monthly_reviews


def show_dashboard(model, tokenizer, config, label_names) -> None:
    with st.container(border=True):
        logo_column, title_column, assistant_column = st.columns(
            [0.7, 5, 0.7],
            vertical_alignment="center",
        )
        logo_column.markdown("## :material/shopping_bag:")
        with title_column:
            st.title("SmartReview AI", icon=":material/rate_review:")
            st.write("Plateforme d’analyse des avis produits pour mieux décider.")
        assistant_column.markdown("## :material/smart_toy:")
    st.caption(f"Modèle actif : {config['display_name']}")

    try:
        summary, sentiments, monthly_reviews = load_dashboard_data(str(DATABASE_PATH))
    except (OSError, sqlite3.Error, pd.errors.DatabaseError, ValueError) as exc:
        st.error(f"Impossible de charger les indicateurs du tableau de bord : {exc}")
        return

    total_reviews = int(summary["total_reviews"])
    average_rating = summary["average_rating"]
    rated_reviews = int(summary["rated_reviews"])
    sentiment_counts = (
        sentiments.set_index("sentiment")["reviews"]
        if not sentiments.empty
        else pd.Series(dtype="int64")
    )
    positive_count = int(sentiment_counts.get("Positif", 0))
    negative_count = int(sentiment_counts.get("Négatif", 0))
    positive_rate = 100 * positive_count / rated_reviews if rated_reviews else 0
    negative_rate = 100 * negative_count / rated_reviews if rated_reviews else 0

    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Avis analysés",
        f"{total_reviews:,}".replace(",", " "),
        icon=":material/reviews:",
        border=True,
        height="stretch",
    )
    metric_columns[1].metric(
        "Avis positifs",
        f"{positive_rate:.1f} %" if rated_reviews else "Indisponible",
        help=f"{positive_count:,} avis notés 4 ou 5 sur {rated_reviews:,}.".replace(",", " "),
        icon=":material/sentiment_satisfied:",
        border=True,
        height="stretch",
    )
    metric_columns[2].metric(
        "Avis négatifs",
        f"{negative_rate:.1f} %" if rated_reviews else "Indisponible",
        help=f"{negative_count:,} avis notés 1 ou 2 sur {rated_reviews:,}.".replace(",", " "),
        icon=":material/sentiment_dissatisfied:",
        border=True,
        height="stretch",
    )
    metric_columns[3].metric(
        "Note moyenne",
        f"{average_rating:.2f} / 5" if pd.notna(average_rating) else "Indisponible",
        help=f"Calculée sur {rated_reviews:,} avis notés.".replace(",", " "),
        icon=":material/star:",
        border=True,
        height="stretch",
    )

    chart_columns = st.columns(2)
    with chart_columns[0]:
        with st.container(border=True, height="stretch"):
            st.subheader(
                "Répartition des sentiments",
                icon=":material/donut_small:",
            )
            if sentiments.empty:
                st.info("Aucun avis noté ne permet de calculer cette répartition.")
            else:
                sentiment_chart = px.pie(
                    sentiments,
                    names="sentiment",
                    values="reviews",
                    hole=0.55,
                    color="sentiment",
                    color_discrete_map=SENTIMENT_COLORS,
                    category_orders={"sentiment": ["Positif", "Neutre", "Négatif"]},
                )
                sentiment_chart.update_traces(
                    textposition="inside",
                    textinfo="percent+label",
                )
                sentiment_chart.update_layout(
                    template="plotly_white",
                    margin=dict(t=20, b=20, l=20, r=20),
                    legend_title_text="Sentiment",
                )
                st.plotly_chart(
                    sentiment_chart,
                    width="stretch",
                    alt="Part des avis négatifs, neutres et positifs déduits des notes.",
                )

    with chart_columns[1]:
        with st.container(border=True, height="stretch"):
            st.subheader(
                "Évolution mensuelle des avis",
                icon=":material/trending_up:",
            )
            if monthly_reviews.empty:
                st.info("Aucune date exploitable n’est disponible pour afficher une évolution.")
            else:
                timeline = px.line(
                    monthly_reviews,
                    x="month",
                    y="reviews",
                    markers=True,
                    labels={"month": "Mois", "reviews": "Nombre d’avis"},
                )
                timeline.update_traces(
                    line_color="#155d45",
                    fill="tozeroy",
                    fillcolor="rgba(21, 93, 69, 0.12)",
                )
                timeline.update_layout(
                    template="plotly_white",
                    margin=dict(t=20, b=20, l=20, r=20),
                    xaxis_title=None,
                    yaxis_title="Nombre d’avis",
                )
                st.plotly_chart(
                    timeline,
                    width="stretch",
                    alt="Nombre d’avis par mois.",
                )

    dashboard_analysis = st.session_state.get("dashboard_analysis")
    if (
        dashboard_analysis is not None
        and dashboard_analysis["model_kind"] != config["model_kind"]
    ):
        st.session_state.pop("dashboard_analysis", None)
        dashboard_analysis = None

    analysis_columns = st.columns(2)
    with analysis_columns[0]:
        with st.container(border=True, height="stretch"):
            st.subheader("Analyser un avis", icon=":material/search:")
            with st.form("dashboard_review_form", border=False):
                review_text = st.text_area(
                    "Texte de l’avis",
                    height=110,
                    placeholder="Saisissez ou collez le texte d’un avis produit…",
                )
                submitted = st.form_submit_button(
                    "Analyser",
                    type="primary",
                    icon=":material/play_arrow:",
                    width="stretch",
                )
            if submitted:
                st.session_state.pop("dashboard_analysis", None)
                dashboard_analysis = None
                if not review_text.strip():
                    st.warning("Saisissez un avis avant de lancer l’analyse.")
                else:
                    try:
                        with st.spinner("Analyse de l’avis…"):
                            predictions, probabilities = predict_sentiment(
                                review_text,
                                model=model,
                                tokenizer=tokenizer,
                                config=config,
                                label_names=label_names,
                                return_proba=True,
                            )
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        st.session_state.dashboard_analysis = {
                            "model_kind": config["model_kind"],
                            "sentiment": predictions[0],
                            "confidence": float(probabilities[0].max()),
                        }
                        dashboard_analysis = st.session_state.dashboard_analysis

    with analysis_columns[1]:
        with st.container(border=True, height="stretch"):
            st.subheader("Résultat", icon=":material/check_circle:")
            if dashboard_analysis is None:
                st.caption("Le résultat de l’analyse apparaîtra ici.")
            else:
                sentiment = dashboard_analysis["sentiment"]
                confidence = dashboard_analysis["confidence"]
                if sentiment == "Positif":
                    st.success(
                        f"Sentiment détecté : {sentiment}",
                        icon=":material/sentiment_satisfied:",
                    )
                elif sentiment == "Négatif":
                    st.warning(
                        f"Sentiment détecté : {sentiment}",
                        icon=":material/sentiment_dissatisfied:",
                    )
                else:
                    st.info(
                        f"Sentiment détecté : {sentiment}",
                        icon=":material/sentiment_neutral:",
                    )
                st.metric(
                    "Confiance indicative",
                    f"{confidence:.1%}",
                    icon=":material/verified:",
                )
                st.caption(
                    "La probabilité softmax n’est pas calibrée et ne garantit pas "
                    "la fiabilité de la prédiction."
                )

    st.caption(
        "Les sentiments du tableau de bord proviennent des notes : "
        "1–2 = Négatif, 3 = Neutre, 4–5 = Positif. Ces indicateurs ne sont pas "
        "les prédictions du modèle affichées dans le résultat ci-dessus."
    )


@st.cache_resource
def get_cached_model_bundle(
    model_kind: ModelKind,
    allow_insufficient_ram: bool = False,
):
    return load_model_artifacts(
        model_kind,
        allow_insufficient_ram=allow_insufficient_ram,
    )


@st.cache_resource
def get_cached_machine_profile():
    return detect_model_resources()


def clear_mass_analysis() -> None:
    result = st.session_state.pop("mass_analysis", None)
    if result is None:
        return

    output_path = Path(result["path"])
    temp_dir = Path(tempfile.gettempdir()).resolve()
    if (
        output_path.parent.resolve() == temp_dir
        and output_path.name.startswith("smartreview-results-")
        and output_path.is_file()
    ):
        output_path.unlink()


def get_uploaded_columns_and_preview(uploaded_file) -> tuple[pd.Index, pd.DataFrame]:
    uploaded_file.seek(0)
    if uploaded_file.name.lower().endswith(".csv"):
        preview = pd.read_csv(uploaded_file, nrows=5)
        uploaded_file.seek(0)
        columns = pd.read_csv(uploaded_file, nrows=0).columns
    else:
        excel_data = pd.read_excel(uploaded_file)
        columns = excel_data.columns
        preview = excel_data.head(5)
    uploaded_file.seek(0)
    return columns, preview


def iter_uploaded_chunks(uploaded_file):
    uploaded_file.seek(0)
    if uploaded_file.name.lower().endswith(".csv"):
        yield from pd.read_csv(uploaded_file, chunksize=CSV_CHUNK_SIZE)
    else:
        yield pd.read_excel(uploaded_file)


def process_mass_analysis(
    uploaded_file,
    text_column: str,
    source_columns: list[str],
    model,
    tokenizer,
    config: dict,
    label_names: list[str],
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict:
    probability_columns = [f"prob_{label}" for label in label_names]
    output_columns = [*source_columns, "sentiment", *probability_columns]
    handle = tempfile.NamedTemporaryFile(
        prefix="smartreview-results-",
        suffix=".csv",
        delete=False,
    )
    output_path = Path(handle.name)
    handle.close()

    counts = dict.fromkeys(label_names, 0)
    total_rows = 0
    predicted_rows = 0
    preview_frames = []
    preview_rows = 0
    wrote_header = False
    started_at = time.perf_counter()

    completed = False
    try:
        with output_path.open("w", encoding="utf-8-sig", newline="") as output_file:
            for chunk in iter_uploaded_chunks(uploaded_file):
                if text_column not in chunk.columns:
                    raise ValueError(f"La colonne « {text_column} » est absente du fichier.")

                texts = chunk[text_column].fillna("").astype(str).tolist()
                predictions = [pd.NA] * len(texts)
                probabilities = [
                    [float("nan")] * len(label_names) for _ in texts
                ]
                prepared_texts = preprocess_texts_for_model(texts, config)
                valid_indices = [
                    index
                    for index, text in enumerate(prepared_texts)
                    if text.strip()
                ]

                if valid_indices:
                    batch_predictions, batch_probabilities = predict_texts(
                        [prepared_texts[index] for index in valid_indices],
                        model=model,
                        tokenizer=tokenizer,
                        config=config,
                        label_names=label_names,
                        return_proba=True,
                        batch_size=PREDICTION_BATCH_SIZE,
                        already_prepared=True,
                    )
                    for batch_index, source_index in enumerate(valid_indices):
                        prediction = batch_predictions[batch_index]
                        predictions[source_index] = prediction
                        probabilities[source_index] = batch_probabilities[batch_index].tolist()
                        counts[prediction] += 1

                output_chunk = chunk.copy()
                output_chunk["sentiment"] = predictions
                output_chunk[probability_columns] = pd.DataFrame(
                    probabilities,
                    columns=probability_columns,
                    index=output_chunk.index,
                )
                output_chunk.to_csv(output_file, index=False, header=not wrote_header)
                wrote_header = True

                total_rows += len(chunk)
                predicted_rows += len(valid_indices)
                if progress_callback is not None:
                    progress_callback(total_rows, predicted_rows)
                if preview_rows < PREVIEW_LIMIT:
                    available = PREVIEW_LIMIT - preview_rows
                    preview_frames.append(output_chunk.head(available))
                    preview_rows += min(available, len(output_chunk))

            if not wrote_header:
                pd.DataFrame(columns=output_columns).to_csv(output_file, index=False)
        completed = True
    finally:
        if not completed:
            output_path.unlink(missing_ok=True)

    preview = (
        pd.concat(preview_frames, ignore_index=True)
        if preview_frames
        else pd.DataFrame(columns=output_columns)
    )
    elapsed_seconds = time.perf_counter() - started_at
    return {
        "path": str(output_path),
        "preview": preview,
        "counts": counts,
        "total_rows": total_rows,
        "predicted_rows": predicted_rows,
        "elapsed_seconds": elapsed_seconds,
        "source_name": uploaded_file.name,
        "text_column": text_column,
    }


@st.cache_data(ttl=600, show_spinner=False)
def load_product_metrics(database_path: str, product_ids: tuple[str, ...]) -> pd.DataFrame:
    if not product_ids:
        return pd.DataFrame()

    placeholders = ", ".join("?" for _ in product_ids)
    query = f"""
        SELECT
            ProductId,
            COUNT(*) AS review_count,
            COUNT(Score) AS rated_reviews,
            AVG(Score) AS average_rating,
            100.0 * SUM(CASE WHEN Score >= 4 THEN 1 ELSE 0 END)
                / NULLIF(COUNT(Score), 0) AS satisfaction_rate,
            SUM(CASE WHEN Score IS NOT NULL AND Score <= 2 THEN 1 ELSE 0 END)
                AS negative_count,
            SUM(CASE WHEN Score = 3 THEN 1 ELSE 0 END) AS neutral_count,
            SUM(CASE WHEN Score >= 4 THEN 1 ELSE 0 END) AS positive_count
        FROM Reviews
        WHERE ProductId COLLATE NOCASE IN ({placeholders})
        GROUP BY ProductId
        ORDER BY ProductId
    """
    path = Path(database_path)
    if not path.is_file():
        raise FileNotFoundError(f"Base de données introuvable : {path}")

    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(query, connection, params=product_ids)
    finally:
        connection.close()


@st.cache_data(ttl=600, show_spinner=False)
def load_low_satisfaction_products(
    database_path: str,
    minimum_reviews: int,
) -> pd.DataFrame:
    path = Path(database_path)
    if not path.is_file():
        raise FileNotFoundError(f"Base de données introuvable : {path}")

    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(
            """
            SELECT
                ProductId,
                COUNT(*) AS rated_reviews,
                AVG(Score) AS average_rating,
                100.0 * SUM(CASE WHEN Score >= 4 THEN 1 ELSE 0 END)
                    / COUNT(*) AS satisfaction_rate
            FROM Reviews
            WHERE Score IS NOT NULL
            GROUP BY ProductId
            HAVING COUNT(*) >= ?
            ORDER BY average_rating ASC, satisfaction_rate ASC, rated_reviews DESC
            LIMIT 20
            """,
            connection,
            params=(minimum_reviews,),
        )
    finally:
        connection.close()


def show_product_analysis() -> None:
    st.title("Analyse des produits")
    st.caption(
        "Les indicateurs et classements ci-dessous sont calculés à partir des notes "
        "et avis présents dans la base locale."
    )
    search_tab, compare_tab, improve_tab = st.tabs(
        ["Rechercher un produit", "Comparer", "Produits à améliorer"]
    )

    with search_tab:
        product_id = st.text_input(
            "ProductId",
            placeholder="Exemple : B001E4KFG0",
            key="product_search_id",
        ).strip()
        if st.button("Rechercher", key="product_search_button"):
            if not product_id:
                st.warning("Saisis un ProductId pour effectuer la recherche.")
            else:
                try:
                    details = load_product_metrics(str(DATABASE_PATH), (product_id,))
                    st.session_state.product_details = {
                        "product_id": product_id,
                        "metrics": details,
                    }
                except (OSError, sqlite3.Error, pd.errors.DatabaseError) as exc:
                    st.error(f"Impossible de charger les données du produit : {exc}")

        product_details = st.session_state.get("product_details")
        if product_details and product_details["product_id"].casefold() == product_id.casefold():
            details = product_details["metrics"]
            if details.empty:
                st.warning(f"Aucun avis trouvé pour le produit {product_id}.")
            else:
                row = details.iloc[0]
                metric_columns = st.columns(4)
                metric_columns[0].metric("Nombre d’avis", f"{int(row['review_count']):,}".replace(",", " "))
                metric_columns[1].metric(
                    "Note moyenne",
                    f"{row['average_rating']:.2f} / 5" if pd.notna(row["average_rating"]) else "Indisponible",
                )
                metric_columns[2].metric(
                    "Satisfaction",
                    f"{row['satisfaction_rate']:.1f} %" if pd.notna(row["satisfaction_rate"]) else "Indisponible",
                )
                metric_columns[3].metric("Avis notés", f"{int(row['rated_reviews']):,}".replace(",", " "))

                distribution = pd.DataFrame(
                    {
                        "sentiment": ["Négatif", "Neutre", "Positif"],
                        "avis": [
                            int(row["negative_count"]),
                            int(row["neutral_count"]),
                            int(row["positive_count"]),
                        ],
                    }
                )
                distribution_chart = px.bar(
                    distribution,
                    x="sentiment",
                    y="avis",
                    color="sentiment",
                    color_discrete_map=SENTIMENT_COLORS,
                    category_orders={"sentiment": ["Négatif", "Neutre", "Positif"]},
                    labels={"sentiment": "Sentiment dérivé de la note", "avis": "Nombre d’avis"},
                )
                distribution_chart.update_layout(
                    template="plotly_dark",
                    showlegend=False,
                    margin=dict(t=20, b=20, l=20, r=20),
                )
                st.plotly_chart(distribution_chart, width="stretch")

    with compare_tab:
        product_ids_text = st.text_area(
            "ProductId à comparer (séparés par une virgule ou une nouvelle ligne)",
            placeholder="B001E4KFG0, B00813GRG4",
            key="comparison_product_ids",
        )
        if st.button("Comparer les produits", key="compare_products_button"):
            product_ids = tuple(
                dict.fromkeys(
                    product_id.strip()
                    for product_id in product_ids_text.replace(";", ",").replace("\n", ",").split(",")
                    if product_id.strip()
                )
            )
            if len(product_ids) < 2:
                st.warning("Saisis au moins deux ProductId distincts.")
            else:
                try:
                    comparison = load_product_metrics(str(DATABASE_PATH), product_ids)
                    st.session_state.product_comparison = {
                        "input": product_ids_text,
                        "requested_ids": product_ids,
                        "metrics": comparison,
                    }
                except (OSError, sqlite3.Error, pd.errors.DatabaseError) as exc:
                    st.error(f"Impossible de comparer les produits : {exc}")

        comparison_result = st.session_state.get("product_comparison")
        if comparison_result and comparison_result["input"] == product_ids_text:
            comparison = comparison_result["metrics"]
            found_ids = {value.casefold() for value in comparison["ProductId"]}
            missing_ids = [
                value
                for value in comparison_result["requested_ids"]
                if value.casefold() not in found_ids
            ]
            if missing_ids:
                st.warning("Aucun avis trouvé pour : " + ", ".join(missing_ids))
            if comparison.empty:
                st.info("Aucune donnée produit à comparer.")
            else:
                display_comparison = comparison.rename(
                    columns={
                        "review_count": "Nombre d’avis",
                        "rated_reviews": "Avis notés",
                        "average_rating": "Note moyenne",
                        "satisfaction_rate": "Taux de satisfaction (%)",
                        "negative_count": "Avis négatifs",
                        "neutral_count": "Avis neutres",
                        "positive_count": "Avis positifs",
                    }
                )
                st.dataframe(display_comparison, width="stretch")
                chart_columns = st.columns(2)
                with chart_columns[0]:
                    rating_chart = px.bar(
                        comparison,
                        x="ProductId",
                        y="average_rating",
                        color="ProductId",
                        labels={"ProductId": "ProductId", "average_rating": "Note moyenne"},
                    )
                    rating_chart.update_layout(
                        template="plotly_dark",
                        showlegend=False,
                        yaxis_range=[0, 5],
                    )
                    st.plotly_chart(rating_chart, width="stretch")
                with chart_columns[1]:
                    satisfaction_chart = px.bar(
                        comparison,
                        x="ProductId",
                        y="satisfaction_rate",
                        color="ProductId",
                        labels={
                            "ProductId": "ProductId",
                            "satisfaction_rate": "Satisfaction (%)",
                        },
                    )
                    satisfaction_chart.update_layout(
                        template="plotly_dark",
                        showlegend=False,
                        yaxis_range=[0, 100],
                    )
                    st.plotly_chart(satisfaction_chart, width="stretch")

    with improve_tab:
        minimum_reviews = st.slider(
            "Nombre minimal d’avis notés par produit",
            min_value=1,
            max_value=100,
            value=10,
            help="Le seuil évite de classer en tête des produits avec trop peu d’avis.",
        )
        if st.button("Afficher les produits les moins satisfaisants", key="low_satisfaction_button"):
            try:
                st.session_state.low_satisfaction_products = {
                    "minimum_reviews": minimum_reviews,
                    "metrics": load_low_satisfaction_products(
                        str(DATABASE_PATH),
                        minimum_reviews,
                    ),
                }
            except (OSError, sqlite3.Error, pd.errors.DatabaseError) as exc:
                st.error(f"Impossible de classer les produits : {exc}")

        least_satisfied = st.session_state.get("low_satisfaction_products")
        if least_satisfied and least_satisfied["minimum_reviews"] == minimum_reviews:
            products = least_satisfied["metrics"]
            if products.empty:
                st.info("Aucun produit ne correspond au seuil d’avis choisi.")
            else:
                st.caption(
                    "Classement par note moyenne croissante; en cas d’égalité, "
                    "le taux de satisfaction le plus faible apparaît en premier. "
                    "Résultats limités aux 20 produits les moins bien notés."
                )
                st.dataframe(
                    products.rename(
                        columns={
                            "ProductId": "ProductId",
                            "rated_reviews": "Avis notés",
                            "average_rating": "Note moyenne",
                            "satisfaction_rate": "Satisfaction (%)",
                        }
                    ),
                    width="stretch",
                )


def show_model_evaluation(model, tokenizer, config, label_names) -> None:
    data_path = ROOT_DIR / "data" / "Reviews.csv"
    st.title("Évaluation du modèle")
    st.caption(
        "Cette évaluation prédit les classes des avis du holdout historique à l’aide "
        "du modèle sélectionné, puis les compare aux classes dérivées des notes."
    )
    st.warning(
        "Limite méthodologique : ce holdout de 20 % a déjà servi à comparer et "
        "sélectionner le modèle. Ces mesures sont reproductibles, mais ne constituent "
        "pas une estimation finale sur un jeu indépendant."
    )
    st.markdown(
        "**Protocole historique :** découpage stratifié 80/20, `random_state=42`; "
        "Score 1–2 → Négatif, Score 3 → Neutre, Score 4–5 → Positif. "
        f"Source : `{data_path.relative_to(ROOT_DIR)}`."
    )

    if st.button("Évaluer le modèle sur le holdout", type="primary"):
        progress = st.progress(0.0, text="Préparation des classes et du holdout…")

        def update_progress(
            rows_read: int,
            total_rows: int,
            evaluated_rows: int,
            test_rows: int,
        ) -> None:
            fraction = rows_read / total_rows if total_rows else 0.0
            progress.progress(
                fraction,
                text=(
                    f"{rows_read:,} / {total_rows:,} lignes parcourues · "
                    f"{evaluated_rows:,} / {test_rows:,} avis du holdout évalués"
                ).replace(",", " "),
            )

        try:
            with st.spinner("Évaluation du holdout en cours…"):
                evaluation_result = evaluate_historical_holdout(
                    data_path,
                    model,
                    tokenizer,
                    config,
                    label_names,
                    progress_callback=update_progress,
                )
            evaluation_result["source_path"] = str(data_path.resolve())
            evaluation_result["source_mtime_ns"] = data_path.stat().st_mtime_ns
            st.session_state.model_evaluation = evaluation_result
            progress.progress(
                1.0,
                text=(
                    f"Évaluation terminée · {evaluation_result['sample_count']:,} "
                    "avis dans le holdout"
                ).replace(",", " "),
            )
        except (
            FileNotFoundError,
            OSError,
            ValueError,
            pd.errors.ParserError,
            RuntimeError,
        ) as exc:
            st.error(f"Impossible d’évaluer le modèle : {exc}")

    result = st.session_state.get("model_evaluation")
    if result is None:
        return
    try:
        current_mtime = data_path.stat().st_mtime_ns
    except OSError as exc:
        st.error(f"Impossible de vérifier le jeu de données : {exc}")
        return
    if (
        result["source_path"] != str(data_path.resolve())
        or result["source_mtime_ns"] != current_mtime
    ):
        st.info("Le fichier d’évaluation a changé. Relance l’évaluation pour actualiser les résultats.")
        return

    st.subheader("Résultats du holdout")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Accuracy", f"{result['accuracy']:.3f}")
    metric_columns[1].metric("Precision macro", f"{result['precision_macro']:.3f}")
    metric_columns[2].metric("Recall macro", f"{result['recall_macro']:.3f}")
    metric_columns[3].metric("F1 macro", f"{result['f1_macro']:.3f}")
    st.caption(
        f"{result['sample_count']:,} avis évalués sur "
        f"{result['dataset_rows']:,} avis · "
        f"durée : {result['elapsed_seconds']:.1f} s"
    )

    report_columns, matrix_columns = st.columns([1, 1])
    with report_columns:
        st.markdown("#### Rapport de classification")
        st.dataframe(
            result["report"].style.format(
                {
                    "Precision": "{:.3f}",
                    "Recall": "{:.3f}",
                    "F1-score": "{:.3f}",
                    "Support": "{:.0f}",
                }
            ),
            width="stretch",
        )
        st.download_button(
            "Télécharger le rapport de classification",
            data=result["report"].to_csv(index=True).encode("utf-8-sig"),
            file_name="smartreview_classification_report.csv",
            mime="text/csv",
        )

    with matrix_columns:
        st.markdown("#### Matrice de confusion")
        matrix = px.imshow(
            result["confusion_matrix"],
            x=result["class_names"],
            y=result["class_names"],
            text_auto=True,
            color_continuous_scale="Blues",
            labels={"x": "Prédit", "y": "Réel", "color": "Avis"},
            aspect="auto",
        )
        matrix.update_layout(
            template="plotly_dark",
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(matrix, width="stretch")


def show_reports() -> None:
    st.title("Rapports")
    st.caption(
        "Génère une synthèse exportable à partir des avis et indicateurs réellement "
        "présents dans la base locale."
    )
    minimum_reviews = st.slider(
        "Nombre minimal d’avis notés par produit",
        min_value=1,
        max_value=100,
        value=10,
        key="report_minimum_reviews",
    )
    st.caption(
        "Ce seuil s’applique aux classements de produits. Les sentiments sont "
        "déduits des notes : 1–2 négatif, 3 neutre, 4–5 positif."
    )

    if st.button("Générer le rapport", type="primary"):
        try:
            summary, sentiments, monthly_reviews = load_dashboard_data(
                str(DATABASE_PATH)
            )
            products = load_low_satisfaction_products(
                str(DATABASE_PATH),
                minimum_reviews,
            )
            positive_products, negative_products = load_product_sentiment_rankings(
                str(DATABASE_PATH),
                minimum_reviews,
            )

            model_evaluation = st.session_state.get("model_evaluation")
            if model_evaluation is not None:
                evaluation_path = Path(model_evaluation["source_path"])
                if (
                    not evaluation_path.is_file()
                    or evaluation_path.stat().st_mtime_ns
                    != model_evaluation["source_mtime_ns"]
                ):
                    model_evaluation = None

            archive = build_report_archive(
                summary,
                sentiments,
                monthly_reviews,
                products,
                model_evaluation=model_evaluation,
            )
            pdf_report = build_pdf_report(
                summary,
                sentiments,
                monthly_reviews,
                products,
                positive_products,
                negative_products,
                minimum_reviews,
                model_evaluation=model_evaluation,
            )
            st.session_state.generated_report = {
                "minimum_reviews": minimum_reviews,
                "summary": summary,
                "sentiments": sentiments,
                "sentiments": sentiments,
                "products": products,
                "positive_products": positive_products,
                "negative_products": negative_products,
                "model_evaluation": model_evaluation,
                "archive": archive,
                "pdf": pdf_report,
            }
        except (
            FileNotFoundError,
            OSError,
            sqlite3.Error,
            ValueError,
            pd.errors.DatabaseError,
        ) as exc:
            st.error(f"Impossible de générer le rapport : {exc}")

    report = st.session_state.get("generated_report")
    if report is None or report["minimum_reviews"] != minimum_reviews:
        return

    summary = report["summary"]
    st.subheader("Synthèse")
    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Nombre total d’avis",
        f"{int(summary['total_reviews']):,}".replace(",", " "),
    )
    metric_columns[1].metric(
        "Produits",
        f"{int(summary['product_count']):,}".replace(",", " "),
    )
    metric_columns[2].metric(
        "Note moyenne",
        f"{summary['average_rating']:.2f} / 5"
        if pd.notna(summary["average_rating"])
        else "Indisponible",
    )
    metric_columns[3].metric(
        "Satisfaction",
        f"{summary['satisfaction_rate']:.1f} %"
        if pd.notna(summary["satisfaction_rate"])
        else "Indisponible",
    )

    sentiments = report["sentiments"].set_index("sentiment")["reviews"]
    sentiments = sentiments.reindex(
        ["Négatif", "Neutre", "Positif"],
        fill_value=0,
    )
    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.markdown("#### Répartition réelle par note")
        st.bar_chart(sentiments)
    with chart_columns[1]:
        st.markdown("#### Produits à améliorer")
        products = report["products"]
        if products.empty:
            st.info("Aucun produit ne correspond au seuil d’avis choisi.")
        else:
            st.dataframe(
                products.rename(
                    columns={
                        "ProductId": "ProductId",
                        "rated_reviews": "Avis notés",
                        "average_rating": "Note moyenne",
                        "satisfaction_rate": "Satisfaction (%)",
                    }
                ),
                width="stretch",
            )

    if report["model_evaluation"] is None:
        st.info(
            "Aucune évaluation du modèle n’est disponible dans cette session. "
            "Le rapport ne contient donc pas de métriques du modèle."
        )
    else:
        st.subheader("Évaluation du modèle disponible")
        evaluation = report["model_evaluation"]
        metric_columns = st.columns(4)
        metric_columns[0].metric("Accuracy", f"{evaluation['accuracy']:.3f}")
        metric_columns[1].metric(
            "Precision macro",
            f"{evaluation['precision_macro']:.3f}",
        )
        metric_columns[2].metric(
            "Recall macro",
            f"{evaluation['recall_macro']:.3f}",
        )
        metric_columns[3].metric("F1 macro", f"{evaluation['f1_macro']:.3f}")
        st.caption(
            "Ces mesures sont issues du holdout historique, déjà utilisé pour "
            "la sélection du modèle; elles ne sont pas indépendantes."
        )

    download_columns = st.columns(2)
    with download_columns[0]:
        st.download_button(
            "Télécharger le rapport complet (ZIP de CSV)",
            data=report["archive"],
            file_name="smartreview_rapport.zip",
            mime="application/zip",
            on_click="ignore",
        )
    with download_columns[1]:
        st.download_button(
            "Télécharger le rapport analytique (PDF)",
            data=report["pdf"],
            file_name="smartreview_rapport.pdf",
            mime="application/pdf",
            on_click="ignore",
        )


st.set_page_config(
    page_title="SmartReview AI",
    page_icon=":material/insights:",
    layout="wide",
)

with st.sidebar:
    st.subheader("SmartReview AI", icon=":material/shopping_cart:")
    st.caption("Analysez. Comparez. Décidez.")
    page = st.radio(
        "Navigation",
        list(PAGE_LABELS),
        format_func=lambda label: (
            f":material/{PAGE_ICONS[label]}: {PAGE_LABELS[label]}"
        ),
    )
    st.markdown("---")
    machine_profile = get_cached_machine_profile()
    model_options: dict[str, ModelSelection] = {
        "Automatique (recommandé)": "auto",
        "Multilingue (XLM-RoBERTa)": "multilingual",
    }
    if machine_profile["lightweight_eligible"]:
        model_options["Léger (BiLSTM)"] = "lightweight"
    if st.session_state.get("model_selection") not in model_options:
        st.session_state.pop("model_selection", None)

    model_icons = {
        "Automatique (recommandé)": "auto_awesome",
        "Multilingue (XLM-RoBERTa)": "language",
        "Léger (BiLSTM)": "speed",
    }
    model_choice = st.radio(
        "Modèle de prédiction",
        list(model_options),
        format_func=lambda label: f":material/{model_icons[label]}: {label}",
        key="model_selection",
    )
    selection_mode = model_options[model_choice]
    allow_insufficient_ram = selection_mode == "multilingual"
    try:
        selected_model_kind = choose_model_kind(
            machine_profile,
            selection_mode,
            allow_insufficient_ram=allow_insufficient_ram,
        )
    except (FileNotFoundError, MemoryError) as exc:
        st.error(f"Impossible d’utiliser le modèle sélectionné : {exc}")
        st.stop()
    if selection_mode == "auto":
        st.caption(
            f"Choix automatique : {machine_profile['recommendation_reason']}"
        )
    else:
        st.caption("Sélection manuelle active.")

    free_ram_gib = int(machine_profile["available_ram"]) / 1024**3
    total_ram_gib = int(machine_profile["total_ram"]) / 1024**3
    cpu_cores = int(machine_profile["physical_cores"])
    logical_cores = int(machine_profile["logical_cores"])
    free_vram = int(machine_profile["free_vram"])
    total_vram = int(machine_profile["total_vram"])
    required_ram_gib = int(machine_profile["required_ram"]) / 1024**3
    required_lightweight_ram_gib = (
        int(machine_profile["required_lightweight_ram"]) / 1024**3
    )
    required_vram_gib = int(machine_profile["required_vram"]) / 1024**3

    xlm_ram_status = (
        "Suffisante"
        if machine_profile["multilingual_eligible"]
        else "Insuffisante (chargement manuel autorisé)"
    )
    xlm_files_status = (
        "Disponibles" if machine_profile["multilingual_available"] else "Manquants"
    )
    if machine_profile["cuda_suitable"]:
        xlm_compute_status = (
            f"GPU suffisant ({free_vram / 1024**3:.1f} Gio libres; "
            f"{required_vram_gib:.1f} Gio requis)"
        )
    elif cpu_cores >= 4:
        xlm_compute_status = f"CPU possible ({cpu_cores} cœurs physiques)"
    else:
        xlm_compute_status = (
            f"CPU possible ({cpu_cores} cœurs physiques); "
            "le mode automatique peut préférer le BiLSTM"
        )
    lightweight_ram_status = (
        "Suffisante"
        if machine_profile["lightweight_eligible"]
        else "Insuffisante"
    )
    lightweight_files_status = (
        "Disponibles" if machine_profile["lightweight_available"] else "Manquants"
    )

    with st.expander("Ressources et compatibilité des modèles", expanded=True):
        st.table(
            {
                "RAM": f"{free_ram_gib:.1f} Gio libres sur {total_ram_gib:.1f} Gio",
                "Processeur": str(machine_profile["cpu_model"]),
                "Cœurs CPU": f"{cpu_cores} physiques, {logical_cores} logiques",
                "GPU": str(machine_profile["gpu_name"]),
                "VRAM": (
                    f"{free_vram / 1024**3:.1f} Gio libres sur "
                    f"{total_vram / 1024**3:.1f} Gio"
                    if total_vram
                    else "Non disponible"
                ),
            }
        )
        st.markdown("**XLM-RoBERTa**")
        st.caption(
            f"RAM : {xlm_ram_status} ({required_ram_gib:.1f} Gio estimés). "
            f"Calcul : {xlm_compute_status}. Fichiers : {xlm_files_status}."
        )
        st.markdown("**BiLSTM**")
        st.caption(
            f"RAM : {lightweight_ram_status} "
            f"({required_lightweight_ram_gib:.1f} Gio estimés). "
            f"Calcul sur CPU. Fichiers : {lightweight_files_status}."
        )

    if selection_mode == "multilingual":
        if machine_profile["multilingual_eligible"]:
            st.success(
                f"RAM suffisante estimée pour XLM-RoBERTa : {free_ram_gib:.1f} Gio "
                f"disponibles sur environ {required_ram_gib:.1f} Gio requis."
            )
        else:
            st.warning(
                f"RAM estimée insuffisante pour XLM-RoBERTa : {free_ram_gib:.1f} Gio "
                f"disponibles sur environ {required_ram_gib:.1f} Gio requis. "
                "Le chargement manuel est tenté malgré cet avertissement et peut "
                "échouer ou ralentir l’ordinateur."
            )
    if selected_model_kind == "lightweight":
        st.warning(
            "Le BiLSTM est plus léger, mais ses performances sont surtout établies "
            "pour l'anglais; les résultats multilingues peuvent être moins fiables."
        )
    elif not machine_profile["cuda_suitable"]:
        st.info("XLM-RoBERTa sera exécuté sur le CPU.")
    st.markdown(":material/psychology: Propulsé par l’intelligence artificielle")

if st.session_state.get("_cached_model_kind") != selected_model_kind:
    get_cached_model_bundle.clear()
    st.session_state["_cached_model_kind"] = selected_model_kind

try:
    model, tokenizer, config, label_names, device = get_cached_model_bundle(
        selected_model_kind,
        allow_insufficient_ram=allow_insufficient_ram,
    )
except (FileNotFoundError, MemoryError) as exc:
    if (
        selection_mode == "auto"
        and selected_model_kind == "multilingual"
        and machine_profile["lightweight_eligible"]
    ):
        selected_model_kind = "lightweight"
        st.session_state["_cached_model_kind"] = selected_model_kind
        get_cached_model_bundle.clear()
        model, tokenizer, config, label_names, device = get_cached_model_bundle(
            selected_model_kind
        )
    else:
        st.error(f"Impossible de charger le modèle sélectionné : {exc}")
        st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

if page == "Tableau de bord":
    show_dashboard(model, tokenizer, config, label_names)
elif page == "Analyse individuelle":
    st.title("Analyse individuelle")
    st.caption(f"Modèle actif : {config['display_name']}")
    comments = st.text_area(
        "Commentaires à analyser",
        height=220,
        placeholder="Un commentaire par ligne\nExemple :\nJ'adore ce produit !\nTrès décevant et peu utile.",
    )

    col1, col2 = st.columns(2)
    with col1:
        analyze_button = st.button("Analyser le sentiment", type="primary")
    with col2:
        if st.button("Effacer l'historique"):
            st.session_state.history.clear()

    if analyze_button:
        entries = [line.strip() for line in comments.splitlines() if line.strip()]
        if not entries:
            st.warning("Veuillez saisir au moins un commentaire valide.")
        else:
            try:
                with st.spinner("Analyse des commentaires…"):
                    predictions, probabilities = predict_sentiment(
                        entries,
                        model=model,
                        tokenizer=tokenizer,
                        config=config,
                        label_names=label_names,
                        return_proba=True,
                    )

                for index, (text, sentiment, probability) in enumerate(
                    zip(entries, predictions, probabilities),
                    start=1,
                ):
                    predicted_probability = float(probability.max())
                    with st.container(border=True):
                        st.markdown(f"#### Résultat {index}")
                        st.caption("Commentaire")
                        st.text(text)

                        result_columns = st.columns([3, 1])
                        with result_columns[0]:
                            if sentiment == "Positif":
                                st.success(f"Sentiment prédit : {sentiment}")
                            elif sentiment == "Négatif":
                                st.error(f"Sentiment prédit : {sentiment}")
                            else:
                                st.info(f"Sentiment prédit : {sentiment}")
                        with result_columns[1]:
                            st.metric(
                                "Probabilité prédite",
                                f"{predicted_probability:.1%}",
                            )

                        st.progress(predicted_probability)
                        st.caption(
                            "Probabilité softmax indicative; elle n’est pas calibrée "
                            "et ne garantit pas la fiabilité de la prédiction."
                        )

                        probability_columns = st.columns(len(label_names))
                        for column, label, value in zip(
                            probability_columns,
                            label_names,
                            probability,
                        ):
                            column.metric(label, f"{float(value):.1%}")

                    st.session_state.history.insert(
                        0,
                        {
                            "commentaire": text,
                            "prédiction": sentiment,
                            "probabilité softmax": f"{predicted_probability:.1%}",
                        },
                    )
            except ValueError as exc:
                st.error(str(exc))
elif page == "Analyse massive":
    st.title("Analyse massive")
    st.caption(
        "Importe un CSV ou un fichier Excel. Les CSV sont lus par blocs et les "
        "prédictions sont calculées par lots avec le modèle sélectionné."
    )
    uploaded_file = st.file_uploader(
        "Téléverser un fichier",
        type=["csv", "xlsx"],
        key="mass_uploaded_file",
        on_change=clear_mass_analysis,
    )

    if uploaded_file is not None:
        try:
            source_columns, preview = get_uploaded_columns_and_preview(uploaded_file)
        except (
            ImportError,
            OSError,
            UnicodeDecodeError,
            ValueError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
        ) as exc:
            st.error(f"Impossible de lire ce fichier : {exc}")
        else:
            if len(source_columns) == 0:
                st.error("Le fichier ne contient aucune colonne.")
            else:
                st.subheader("Aperçu des données")
                st.dataframe(preview, width="stretch")
                st.caption(
                    f"{uploaded_file.name} · "
                    f"{uploaded_file.size / (1024 * 1024):.1f} Mo"
                )
                text_column = st.selectbox(
                    "Colonne des commentaires",
                    list(source_columns),
                    key="mass_text_column",
                    on_change=clear_mass_analysis,
                )

                if st.button("Lancer l'analyse du fichier", type="primary"):
                    clear_mass_analysis()
                    try:
                        progress = st.progress(0.0, text="Préparation de l’analyse…")

                        def update_progress(processed_rows: int, predicted_rows: int) -> None:
                            file_size = max(int(uploaded_file.size), 1)
                            progress_value = min(uploaded_file.tell() / file_size, 1.0)
                            progress.progress(
                                progress_value,
                                text=(
                                    f"{processed_rows:,} lignes parcourues · "
                                    f"{predicted_rows:,} commentaires analysés"
                                ).replace(",", " "),
                            )

                        with st.spinner("Analyse des commentaires par lots…"):
                            st.session_state.mass_analysis = process_mass_analysis(
                                uploaded_file,
                                text_column,
                                list(source_columns),
                                model,
                                tokenizer,
                                config,
                                label_names,
                                progress_callback=update_progress,
                            )
                        progress.progress(
                            1.0,
                            text=(
                                f"{st.session_state.mass_analysis['total_rows']:,} lignes traitées · "
                                f"{st.session_state.mass_analysis['predicted_rows']:,} prédictions"
                            ).replace(",", " "),
                        )
                    except (
                        ImportError,
                        OSError,
                        UnicodeDecodeError,
                        ValueError,
                        pd.errors.EmptyDataError,
                        pd.errors.ParserError,
                    ) as exc:
                        st.error(f"Impossible de terminer l'analyse : {exc}")

                result = st.session_state.get("mass_analysis")
                if (
                    result is not None
                    and result["source_name"] == uploaded_file.name
                    and result["text_column"] == text_column
                ):
                    st.subheader("Résultats")
                    st.dataframe(result["preview"], width="stretch")
                    if result["total_rows"] > PREVIEW_LIMIT:
                        st.caption(
                            f"Aperçu limité aux {PREVIEW_LIMIT} premières lignes. "
                            "Le téléchargement contient toutes les lignes."
                        )

                    elapsed_seconds = result["elapsed_seconds"]
                    if elapsed_seconds < 60:
                        elapsed_display = f"{elapsed_seconds:.2f} s"
                    else:
                        minutes, seconds = divmod(int(elapsed_seconds), 60)
                        elapsed_display = f"{minutes} min {seconds:02d} s"

                    metric_columns = st.columns(4)
                    metric_columns[0].metric("Lignes du fichier", result["total_rows"])
                    metric_columns[1].metric(
                        "Commentaires prédits",
                        result["predicted_rows"],
                    )
                    metric_columns[2].metric(
                        "Sans prédiction",
                        result["total_rows"] - result["predicted_rows"],
                    )
                    metric_columns[3].metric("Durée de l’analyse", elapsed_display)

                    counts = pd.Series(result["counts"], dtype="int64")
                    if counts.sum():
                        chart = px.bar(
                            counts.rename_axis("sentiment").reset_index(name="avis"),
                            x="sentiment",
                            y="avis",
                            color="sentiment",
                            color_discrete_map=SENTIMENT_COLORS,
                            category_orders={
                                "sentiment": ["Négatif", "Neutre", "Positif"]
                            },
                            labels={"sentiment": "Sentiment", "avis": "Nombre d’avis"},
                        )
                        chart.update_layout(
                            template="plotly_dark",
                            showlegend=False,
                            margin=dict(t=20, b=20, l=20, r=20),
                        )
                        st.plotly_chart(chart, width="stretch")
                    else:
                        st.info("Aucun commentaire exploitable n’a reçu de prédiction.")

                    try:
                        with Path(result["path"]).open("rb") as output_file:
                            st.download_button(
                                label="Télécharger les résultats enrichis (CSV)",
                                data=output_file,
                                file_name=(
                                    f"{Path(result['source_name']).stem}_sentiment.csv"
                                ),
                                mime="text/csv",
                                on_click="ignore",
                                width="stretch",
                            )
                    except OSError as exc:
                        st.error(f"Impossible de lire le fichier de résultats : {exc}")

else:
    if page == "Analyse des produits":
        show_product_analysis()
    elif page == "Évaluation du modèle":
        show_model_evaluation(model, tokenizer, config, label_names)
    else:
        show_reports()

if st.session_state.history:
    st.subheader("Historique des prédictions")
    st.dataframe(pd.DataFrame(st.session_state.history).head(10), width="stretch")
