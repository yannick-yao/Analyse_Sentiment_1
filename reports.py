from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

SENTIMENT_ORDER = ("Négatif", "Neutre", "Positif")
SENTIMENT_COLORS = {
    "Négatif": "#C46A32",
    "Neutre": "#89949B",
    "Positif": "#155D45",
}


def load_product_sentiment_rankings(
    database_path: str,
    minimum_reviews: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if minimum_reviews < 1:
        raise ValueError("Le nombre minimal d’avis doit être supérieur à zéro.")

    path = Path(database_path)
    if not path.is_file():
        raise FileNotFoundError(f"Base de données introuvable : {path}")

    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        products = pd.read_sql_query(
            """
            SELECT
                ProductId,
                COUNT(Score) AS rated_reviews,
                AVG(Score) AS average_rating,
                SUM(CASE WHEN Score >= 4 THEN 1 ELSE 0 END) AS positive_reviews,
                SUM(CASE WHEN Score <= 2 THEN 1 ELSE 0 END) AS negative_reviews,
                100.0 * SUM(CASE WHEN Score >= 4 THEN 1 ELSE 0 END)
                    / COUNT(Score) AS positive_rate,
                100.0 * SUM(CASE WHEN Score <= 2 THEN 1 ELSE 0 END)
                    / COUNT(Score) AS negative_rate
            FROM Reviews
            WHERE Score IS NOT NULL
            GROUP BY ProductId
            HAVING COUNT(Score) >= ?
            """,
            connection,
            params=(minimum_reviews,),
        )
    finally:
        connection.close()

    positive = products.sort_values(
        ["positive_rate", "average_rating", "positive_reviews", "rated_reviews", "ProductId"],
        ascending=[False, False, False, False, True],
        kind="mergesort",
    ).head(10).reset_index(drop=True)
    negative = products.sort_values(
        ["negative_rate", "average_rating", "negative_reviews", "rated_reviews", "ProductId"],
        ascending=[False, True, False, False, True],
        kind="mergesort",
    ).head(10).reset_index(drop=True)
    return positive, negative


def build_pdf_report(
    summary: pd.Series,
    sentiments: pd.DataFrame,
    monthly_reviews: pd.DataFrame,
    products_to_improve: pd.DataFrame,
    positive_products: pd.DataFrame,
    negative_products: pd.DataFrame,
    minimum_reviews: int,
    model_evaluation: dict | None = None,
) -> bytes:
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    def format_count(value: object) -> str:
        return f"{int(value):,}".replace(",", " ")

    def format_number(value: object, decimals: int = 2) -> str:
        if pd.isna(value):
            return "Indisponible"
        return f"{float(value):,.{decimals}f}".replace(",", " ").replace(".", ",")

    def add_table(
        axis,
        headers: list[str],
        rows: list[list[str]],
        *,
        font_size: float = 8,
        column_widths: list[float] | None = None,
    ) -> None:
        axis.axis("off")
        table = axis.table(
            cellText=rows,
            colLabels=headers,
            cellLoc="center",
            colWidths=column_widths,
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(font_size)
        table.scale(1, 1.3)
        for (row_index, _), cell in table.get_celld().items():
            cell.set_edgecolor("#89978F")
            cell.set_linewidth(0.5)
            if row_index == 0:
                cell.set_facecolor("#155D45")
                cell.get_text().set_color("#FFFFFF")
                cell.get_text().set_weight("bold")
            elif row_index % 2 == 0:
                cell.set_facecolor("#F1F5F2")

    def product_rows(
        products: pd.DataFrame,
        count_column: str,
        rate_column: str,
    ) -> list[list[str]]:
        return [
            [
                str(index + 1),
                str(row["ProductId"]),
                format_number(row["average_rating"]),
                f"{format_count(row[count_column])} ({format_number(row[rate_column], 1)} %)",
                format_count(row["rated_reviews"]),
            ]
            for index, (_, row) in enumerate(products.head(10).iterrows())
        ]

    buffer = BytesIO()
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sentiment_counts = (
        sentiments.set_index("sentiment")["reviews"]
        .reindex(SENTIMENT_ORDER, fill_value=0)
        .astype("int64")
    )
    rated_count = int(summary["rated_reviews"])

    with PdfPages(buffer) as pdf:
        overview = Figure(figsize=(8.27, 11.69))
        overview.text(0.08, 0.96, "SmartReview AI — rapport d’analyse", fontsize=19, weight="bold")
        overview.text(0.08, 0.93, f"Généré le {generated_at}", fontsize=9, color="#526158")

        overview_axis = overview.add_axes([0.08, 0.72, 0.84, 0.17])
        add_table(
            overview_axis,
            ["Indicateur", "Valeur", "Indicateur", "Valeur"],
            [
                [
                    "Avis analysés",
                    format_count(summary["total_reviews"]),
                    "Produits",
                    format_count(summary["product_count"]),
                ],
                [
                    "Avis notés",
                    format_count(rated_count),
                    "Note moyenne",
                    f"{format_number(summary['average_rating'])} / 5",
                ],
                [
                    "Satisfaction (notes 4–5)",
                    f"{format_number(summary['satisfaction_rate'], 1)} %",
                    "Seuil produit",
                    f"{minimum_reviews} avis notés minimum",
                ],
            ],
            font_size=8.5,
            column_widths=[0.3, 0.2, 0.3, 0.2],
        )

        sentiment_axis = overview.add_axes([0.1, 0.43, 0.8, 0.2])
        sentiment_axis.set_title("Répartition des sentiments dérivés des notes", loc="left")
        bars = sentiment_axis.bar(
            list(SENTIMENT_ORDER),
            sentiment_counts.to_list(),
            color=[SENTIMENT_COLORS[label] for label in SENTIMENT_ORDER],
        )
        sentiment_axis.set_ylabel("Nombre d’avis")
        sentiment_axis.grid(axis="y", alpha=0.2)
        sentiment_axis.set_axisbelow(True)
        for bar, label in zip(bars, SENTIMENT_ORDER):
            count = int(sentiment_counts[label])
            percentage = count * 100 / rated_count if rated_count else 0
            sentiment_axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f" {count:,} ({percentage:.1f} %)".replace(",", " "),
                ha="center",
                va="bottom",
                fontsize=8,
            )

        monthly_axis = overview.add_axes([0.1, 0.12, 0.8, 0.23])
        monthly_axis.set_title("Évolution mensuelle du nombre d’avis", loc="left")
        if monthly_reviews.empty:
            monthly_axis.axis("off")
            monthly_axis.text(0.5, 0.5, "Aucune date exploitable.", ha="center", va="center")
        else:
            months = pd.to_datetime(monthly_reviews["month"], errors="raise")
            monthly_axis.plot(
                range(len(monthly_reviews)),
                monthly_reviews["reviews"],
                color="#155D45",
                marker="o",
                markersize=3,
            )
            step = max(1, (len(monthly_reviews) + 11) // 12)
            tick_positions = list(range(0, len(monthly_reviews), step))
            monthly_axis.set_xticks(tick_positions)
            monthly_axis.set_xticklabels(
                [months.iloc[index].strftime("%Y-%m") for index in tick_positions],
                rotation=30,
                ha="right",
            )
            monthly_axis.set_ylabel("Nombre d’avis")
            monthly_axis.grid(axis="y", alpha=0.2)
        overview.text(
            0.08,
            0.06,
            "Sentiments calculés depuis les notes : 1–2 négatif, 3 neutre, 4–5 positif.",
            fontsize=8,
            color="#526158",
        )
        pdf.savefig(overview)

        rankings = Figure(figsize=(11.69, 8.27))
        rankings.text(0.05, 0.95, "Classement des produits", fontsize=18, weight="bold")
        rankings.text(
            0.05,
            0.91,
            f"Seuil : {minimum_reviews} avis notés minimum par produit.",
            fontsize=9,
            color="#526158",
        )

        positive_axis = rankings.add_axes([0.04, 0.13, 0.45, 0.72])
        positive_axis.set_title("Top 10 — avis positifs (notes 4–5)", loc="left", fontsize=11)
        positive_rows = product_rows(positive_products, "positive_reviews", "positive_rate")
        if positive_rows:
            add_table(
                positive_axis,
                ["Rang", "ProductId", "Note", "Avis +", "Avis notés"],
                positive_rows,
                font_size=7,
                column_widths=[0.08, 0.34, 0.13, 0.22, 0.23],
            )
        else:
            positive_axis.axis("off")
            positive_axis.text(0.5, 0.5, "Aucun produit ne satisfait le seuil.", ha="center")

        negative_axis = rankings.add_axes([0.51, 0.13, 0.45, 0.72])
        negative_axis.set_title("Top 10 — avis négatifs (notes 1–2)", loc="left", fontsize=11)
        negative_rows = product_rows(negative_products, "negative_reviews", "negative_rate")
        if negative_rows:
            add_table(
                negative_axis,
                ["Rang", "ProductId", "Note", "Avis −", "Avis notés"],
                negative_rows,
                font_size=7,
                column_widths=[0.08, 0.34, 0.13, 0.22, 0.23],
            )
        else:
            negative_axis.axis("off")
            negative_axis.text(0.5, 0.5, "Aucun produit ne satisfait le seuil.", ha="center")

        rankings.text(
            0.05,
            0.06,
            "Tri par part d’avis positifs ou négatifs, puis par note moyenne et nombre d’avis.",
            fontsize=8,
            color="#526158",
        )
        pdf.savefig(rankings)

        additional = Figure(figsize=(8.27, 11.69))
        additional.text(0.08, 0.96, "Autres analyses disponibles", fontsize=18, weight="bold")
        if model_evaluation is not None:
            evaluation_axis = additional.add_axes([0.08, 0.79, 0.84, 0.1])
            add_table(
                evaluation_axis,
                ["Accuracy", "Précision macro", "Rappel macro", "F1 macro"],
                [[
                    format_number(model_evaluation["accuracy"], 3),
                    format_number(model_evaluation["precision_macro"], 3),
                    format_number(model_evaluation["recall_macro"], 3),
                    format_number(model_evaluation["f1_macro"], 3),
                ]],
                font_size=8,
            )
            additional.text(
                0.08,
                0.76,
                "Évaluation sur le holdout historique, déjà utilisé pour sélectionner le modèle : "
                "ces résultats ne sont pas indépendants.",
                fontsize=8,
                color="#526158",
                wrap=True,
            )
            confusion_axis = additional.add_axes([0.2, 0.51, 0.6, 0.2])
            class_names = [str(name) for name in model_evaluation["class_names"]]
            confusion_rows = [
                [class_names[index]]
                + [format_count(value) for value in row]
                for index, row in enumerate(model_evaluation["confusion_matrix"])
            ]
            add_table(
                confusion_axis,
                ["Classe réelle / prédite", *class_names],
                confusion_rows,
                font_size=8,
            )
            confusion_axis.set_title("Matrice de confusion", pad=10)
        else:
            additional.text(
                0.08,
                0.82,
                "Aucune évaluation du modèle n’est disponible dans cette session.",
                fontsize=9,
                color="#526158",
            )

        products_axis = additional.add_axes([0.08, 0.08, 0.84, 0.36])
        products_axis.set_title(
            "Produits à améliorer — notes moyennes les plus basses",
            loc="left",
            fontsize=11,
        )
        improvement_rows = [
            [
                str(index + 1),
                str(row["ProductId"]),
                format_count(row["rated_reviews"]),
                format_number(row["average_rating"]),
                f"{format_number(row['satisfaction_rate'], 1)} %",
            ]
            for index, (_, row) in enumerate(products_to_improve.head(10).iterrows())
        ]
        if improvement_rows:
            add_table(
                products_axis,
                ["Rang", "ProductId", "Avis notés", "Note moyenne", "Satisfaction"],
                improvement_rows,
                font_size=8,
                column_widths=[0.1, 0.3, 0.18, 0.2, 0.22],
            )
        else:
            products_axis.axis("off")
            products_axis.text(
                0.5,
                0.5,
                "Aucun produit ne satisfait le seuil.",
                ha="center",
                va="center",
            )
        pdf.savefig(additional)

    return buffer.getvalue()


def build_report_archive(
    summary: pd.Series,
    sentiments: pd.DataFrame,
    monthly_reviews: pd.DataFrame,
    products_to_improve: pd.DataFrame,
    model_evaluation: dict | None = None,
) -> bytes:
    """Create a ZIP of CSV reports based only on observed source data."""
    overview = pd.DataFrame(
        [
            {"Indicateur": "Date de génération UTC", "Valeur": datetime.now(timezone.utc).isoformat()},
            {"Indicateur": "Nombre total d’avis", "Valeur": int(summary["total_reviews"])},
            {"Indicateur": "Nombre de produits", "Valeur": int(summary["product_count"])},
            {"Indicateur": "Note moyenne sur 5", "Valeur": summary["average_rating"]},
            {"Indicateur": "Satisfaction (notes 4–5, %)", "Valeur": summary["satisfaction_rate"]},
            {"Indicateur": "Nombre d’avis notés", "Valeur": int(summary["rated_reviews"])},
        ]
    )

    counts = (
        sentiments.set_index("sentiment")["reviews"]
        .reindex(SENTIMENT_ORDER, fill_value=0)
        .astype("int64")
    )
    rated_count = int(counts.sum())
    sentiment_distribution = pd.DataFrame(
        {
            "Sentiment dérivé de la note": SENTIMENT_ORDER,
            "Nombre d’avis": counts.to_numpy(),
            "Pourcentage parmi les avis notés (%)": (
                counts.to_numpy() * 100.0 / rated_count if rated_count else 0.0
            ),
        }
    )

    archive_buffer = BytesIO()
    with ZipFile(archive_buffer, mode="w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            "synthese_generale.csv",
            overview.to_csv(index=False).encode("utf-8-sig"),
        )
        archive.writestr(
            "repartition_des_sentiments.csv",
            sentiment_distribution.to_csv(index=False).encode("utf-8-sig"),
        )
        archive.writestr(
            "evolution_mensuelle.csv",
            monthly_reviews.to_csv(index=False).encode("utf-8-sig"),
        )
        archive.writestr(
            "produits_a_ameliorer.csv",
            products_to_improve.to_csv(index=False).encode("utf-8-sig"),
        )

        if model_evaluation is not None:
            metrics = pd.DataFrame(
                [
                    {"Métrique": "Accuracy", "Valeur": model_evaluation["accuracy"]},
                    {
                        "Métrique": "Precision macro",
                        "Valeur": model_evaluation["precision_macro"],
                    },
                    {
                        "Métrique": "Recall macro",
                        "Valeur": model_evaluation["recall_macro"],
                    },
                    {"Métrique": "F1 macro", "Valeur": model_evaluation["f1_macro"]},
                    {
                        "Métrique": "Avis dans le holdout",
                        "Valeur": model_evaluation["sample_count"],
                    },
                ]
            )
            archive.writestr(
                "metriques_du_modele.csv",
                metrics.to_csv(index=False).encode("utf-8-sig"),
            )
            archive.writestr(
                "rapport_de_classification.csv",
                model_evaluation["report"]
                .rename_axis("Classe")
                .reset_index()
                .to_csv(index=False)
                .encode("utf-8-sig"),
            )
            confusion = pd.DataFrame(
                model_evaluation["confusion_matrix"],
                index=model_evaluation["class_names"],
                columns=model_evaluation["class_names"],
            )
            confusion.index.name = "Classe réelle"
            confusion.columns.name = "Classe prédite"
            archive.writestr(
                "matrice_de_confusion.csv",
                confusion.reset_index().to_csv(index=False).encode("utf-8-sig"),
            )

        archive.writestr(
            "LISEZ_MOI.txt",
            (
                "SmartReview AI - rapport généré à partir de database.sqlite.\n"
                "Les sentiments du tableau de bord sont dérivés des notes "
                "(1-2 Négatif, 3 Neutre, 4-5 Positif), pas prédits par le modèle.\n"
                "Les données d'évaluation du modèle sont incluses uniquement si "
                "une évaluation est disponible dans la session.\n"
                "Le holdout historique a déjà servi à la sélection du modèle; "
                "ses métriques ne constituent pas une estimation indépendante.\n"
            ).encode("utf-8"),
        )

    return archive_buffer.getvalue()
