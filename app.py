import os

os.environ["STREAMLIT_SERVER_FILE_WATCHER_TYPE"] = "none"

import json
import traceback
from pathlib import Path

import pandas as pd
import streamlit as st

from temperature_forecasting import TemperatureForecastingPipeline


st.set_page_config(
    page_title="Temperature Forecasting",
    page_icon="🌍",
    layout="wide",
)

st.title("🌍 Global Temperature Forecasting")
st.caption("Интерфейс для запуска пайплайна, анализа метрик, таблиц и графиков")


# =============================================================================
# HELPERS
# =============================================================================

def find_latest_plot_dir() -> Path | None:
    candidates = []

    for base in [
        Path("."),
        Path("results"),
        Path("outputs"),
        Path("temperature_forecasting_results"),
    ]:
        if base.exists():
            candidates.extend(
                p for p in base.rglob("*")
                if p.is_dir() and list(p.glob("*.png"))
            )

    if not candidates:
        return None

    return max(candidates, key=lambda p: p.stat().st_mtime)


def resolve_output_dir(results: dict) -> Path | None:
    output_dir_raw = results.get("output_dir")

    if output_dir_raw:
        output_dir = Path(output_dir_raw)

        if output_dir.exists():
            return output_dir

    return find_latest_plot_dir()


def show_summary_cards(results: dict):
    st.subheader("📊 Ключевые результаты")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Best model",
            results.get("best_model", "N/A"),
        )

    with col2:
        rmse = results.get("best_model_rmse")

        st.metric(
            "Best RMSE",
            round(rmse, 6) if rmse is not None else "N/A",
        )

    with col3:
        st.metric(
            "Output exists",
            "Yes" if results.get("output_dir") else "N/A",
        )


def show_tables(output_dir: Path):
    metrics_path = output_dir / "model_comparison.csv"
    predictions_path = output_dir / "predictions.csv"
    summary_path = output_dir / "results_summary.json"

    # -------------------------------------------------------------------------
    # MODEL COMPARISON
    # -------------------------------------------------------------------------

    if metrics_path.exists():
        st.subheader("🏆 Таблица сравнения моделей")

        metrics_df = pd.read_csv(metrics_path)

        st.dataframe(
            metrics_df,
            use_container_width=True,
        )

        if "RMSE" in metrics_df.columns and "Model" in metrics_df.columns:
            best_row = metrics_df.sort_values("RMSE").iloc[0]

            st.success(
                f"Лучшая модель: "
                f"{best_row['Model']} "
                f"(RMSE={best_row['RMSE']:.6f})"
            )

        numeric_cols = [
            col for col in metrics_df.columns
            if pd.api.types.is_numeric_dtype(metrics_df[col])
        ]

        if numeric_cols:
            st.subheader("📌 Статистика метрик")

            st.dataframe(
                metrics_df[numeric_cols].describe(),
                use_container_width=True,
            )
    else:
        st.info("Файл model_comparison.csv не найден")

    # -------------------------------------------------------------------------
    # PREDICTIONS
    # -------------------------------------------------------------------------

    if predictions_path.exists():
        st.subheader("🔮 Прогнозы")

        predictions_df = pd.read_csv(predictions_path)

        st.write(
            f"Всего строк прогнозов: "
            f"`{len(predictions_df)}`"
        )

        st.dataframe(
            predictions_df,
            use_container_width=True,
        )

    else:
        st.info("Файл predictions.csv не найден")


def show_plots(output_dir: Path):
    st.subheader("📈 Визуализация")

    png_files = sorted(output_dir.glob("*.png"))

    if not png_files:
        st.warning(f"В папке `{output_dir}` png-файлы не найдены")
        return

    show_graphs = st.toggle(
        "📈 Показать графики",
        key=f"show_graphs_{str(output_dir)}",
    )

    if show_graphs:
        tabs = st.tabs([
            p.stem.replace("_", " ").title()
            for p in png_files
        ])

        for tab, plot_path in zip(tabs, png_files):
            with tab:
                st.markdown(f"### {plot_path.name}")
                st.image(
                    str(plot_path),
                    use_container_width=True,
                )


def show_dataset_info():
    data_path = Path("data/GlobalTemperatures.csv")

    if not data_path.exists():
        return

    st.subheader("🧾 Информация о датасете")

    try:
        df = pd.read_csv(data_path)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Строк", len(df))

        with col2:
            st.metric("Колонок", len(df.columns))

        with col3:
            st.metric("Пропусков", int(df.isna().sum().sum()))

        st.write("Колонки:")
        st.code(", ".join(df.columns))

        st.dataframe(
            df.head(20),
            use_container_width=True,
        )

    except Exception as e:
        st.warning(f"Не удалось прочитать датасет: {e}")


def run_pipeline(
    test_size: float,
    seasonality_period: int,
    use_synthetic: bool,
):
    config = {
        "test_size": test_size,
        "seasonality_period": seasonality_period,
    }

    pipeline = TemperatureForecastingPipeline(config)

    pipeline.data_config.test_size = test_size
    pipeline.data_config.seasonality_period = seasonality_period
    pipeline.data_config.enable_synthetic_fallback = use_synthetic

    return pipeline.run()


def show_results_from_state():
    if "output_dir" not in st.session_state:
        return

    output_dir = Path(st.session_state["output_dir"])
    results = st.session_state.get("pipeline_results", {})

    if not output_dir.exists():
        st.warning(f"Папка результатов не найдена: {output_dir}")
        return

    st.divider()

    show_summary_cards(results)

    st.subheader("📁 Output directory")
    st.code(str(output_dir))

    show_tables(output_dir)
    show_plots(output_dir)


# =============================================================================
# SIDEBAR
# =============================================================================

st.sidebar.header("⚙️ Настройки")

test_size = st.sidebar.slider(
    "Test size",
    min_value=0.1,
    max_value=0.4,
    value=0.2,
    step=0.05,
)

seasonality_period = st.sidebar.slider(
    "Seasonality period",
    min_value=1,
    max_value=24,
    value=12,
)

use_synthetic = st.sidebar.checkbox(
    "Использовать synthetic fallback",
    value=True,
)

# =============================================================================
# DATA UPLOAD
# =============================================================================

st.subheader("📂 Загрузка данных")

uploaded_file = st.file_uploader(
    "Загрузите GlobalTemperatures.csv",
    type=["csv"],
)

if uploaded_file is not None:
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    save_path = data_dir / "GlobalTemperatures.csv"

    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("Файл успешно загружен")

show_dataset_info()


# =============================================================================
# RUN PIPELINE
# =============================================================================

st.subheader("🚀 Запуск pipeline")

if st.button(
    "🚀 Запустить forecasting pipeline",
    key="run_pipeline_button",
    use_container_width=True,
):
    if (
        not Path("data/GlobalTemperatures.csv").exists()
        and not use_synthetic
    ):
        st.error("Загрузите CSV файл или включите synthetic fallback")
        st.stop()

    try:
        with st.spinner("Пайплайн выполняется..."):
            results = run_pipeline(
                test_size=test_size,
                seasonality_period=seasonality_period,
                use_synthetic=use_synthetic,
            )

        output_dir = resolve_output_dir(results)

        if output_dir is None:
            st.error("Pipeline завершился, но output-папка не найдена")
            st.stop()

        results["output_dir"] = str(output_dir)

        st.session_state["pipeline_results"] = results
        st.session_state["output_dir"] = str(output_dir)

        st.success("✅ Pipeline завершён")

    except Exception as e:
        st.error("❌ Ошибка при выполнении pipeline")
        st.code(str(e))

        st.subheader("Traceback")
        st.code(traceback.format_exc())


show_results_from_state()