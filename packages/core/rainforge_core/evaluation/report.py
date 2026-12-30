"""Build a unified evaluation report with chart-ready JSON payloads."""

from __future__ import annotations

from .models import EvaluationReport


def build_evaluation_report(
    distribution: dict | None = None,
    event: dict | None = None,
    spatial: dict | None = None,
    scores: dict | None = None,
) -> EvaluationReport:
    """Assemble all metric dicts into an EvaluationReport.

    Each chart payload follows a consistent structure for frontend consumption:

    - **Histogram charts**: ``{type: "histogram", series: [{name, bin_centers, values}]}``
    - **Line charts**: ``{type: "line", xAxis, series: [{name, data}]}``
    - **Bar charts**: ``{type: "bar", categories, series: [{name, data}]}``
    - **Heatmap charts**: ``{type: "heatmap", y, x, obs, sim}``
    - **Scalar cards**: ``{type: "scalar", items: [{label, obs, sim}]}``
    - **Score table**: ``{type: "table", columns, rows}``
    """
    metrics: dict = {}
    charts: dict[str, dict] = {}

    if distribution:
        metrics["distribution"] = distribution
        _build_distribution_charts(distribution, charts)

    if event:
        metrics["event"] = event
        _build_event_charts(event, charts)

    if spatial:
        metrics["spatial"] = spatial
        _build_spatial_charts(spatial, charts)

    if scores:
        metrics["scores"] = scores
        _build_score_table(scores, charts)

    return EvaluationReport(metrics=metrics, charts=charts)


def _build_score_table(scores: dict, charts: dict) -> None:
    """Flatten the nested skill-score dict into a tabular chart payload."""
    rows: list[dict] = []
    for metric, val in scores.items():
        if isinstance(val, dict):
            for stat, num in val.items():
                if stat in ("n_obs", "n_sim"):
                    continue
                rows.append({"metric": metric, "statistic": stat, "value": num})
        else:
            rows.append({"metric": metric, "statistic": "value", "value": val})
    charts["skill_scores"] = {
        "type": "table",
        "title": "Quantitative Skill Scores (obs vs sim)",
        "columns": ["metric", "statistic", "value"],
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def _build_distribution_charts(d: dict, charts: dict) -> None:
    # Wet fraction scalar
    charts["wet_fraction"] = {
        "type": "scalar",
        "items": [
            {"label": "Wet Fraction", "obs": d["wet_fraction"]["obs"],
             "sim": d["wet_fraction"]["sim"]},
        ],
    }

    # Hourly intensity histogram
    charts["hourly_intensity"] = {
        "type": "histogram",
        "title": "Hourly Precipitation Intensity (wet hours)",
        "series": [
            {"name": "Observed", "bin_centers": d["hourly_histogram"]["obs"]["bin_centers"],
             "values": d["hourly_histogram"]["obs"]["values"]},
            {"name": "Simulated", "bin_centers": d["hourly_histogram"]["sim"]["bin_centers"],
             "values": d["hourly_histogram"]["sim"]["values"]},
        ],
    }

    # Dry spell histogram
    charts["dry_spell"] = {
        "type": "histogram",
        "title": "Dry Spell Length Distribution",
        "series": [
            {"name": "Observed", "bin_centers": d["dry_spell_histogram"]["obs"]["bin_centers"],
             "values": d["dry_spell_histogram"]["obs"]["values"]},
            {"name": "Simulated", "bin_centers": d["dry_spell_histogram"]["sim"]["bin_centers"],
             "values": d["dry_spell_histogram"]["sim"]["values"]},
        ],
    }

    # Wet spell histogram
    charts["wet_spell"] = {
        "type": "histogram",
        "title": "Wet Spell Length Distribution",
        "series": [
            {"name": "Observed", "bin_centers": d["wet_spell_histogram"]["obs"]["bin_centers"],
             "values": d["wet_spell_histogram"]["obs"]["values"]},
            {"name": "Simulated", "bin_centers": d["wet_spell_histogram"]["sim"]["bin_centers"],
             "values": d["wet_spell_histogram"]["sim"]["values"]},
        ],
    }

    # Monthly climatology
    mc = d["monthly_climatology"]
    charts["monthly_climatology"] = {
        "type": "bar",
        "title": "Monthly Mean Precipitation",
        "categories": mc["obs"]["months"],
        "series": [
            {"name": "Observed", "data": mc["obs"]["values"]},
            {"name": "Simulated", "data": mc["sim"]["values"]},
        ],
    }

    # ACF intensity
    acf_i = d["acf_intensity"]
    charts["acf_intensity"] = {
        "type": "line",
        "title": "Autocorrelation — Intensity (domain mean)",
        "xAxis": {"label": "Lag (hours)", "data": acf_i["lags"]},
        "series": [
            {"name": "Observed", "data": acf_i["obs"]},
            {"name": "Simulated", "data": acf_i["sim"]},
        ],
    }

    # ACF occurrence
    acf_o = d["acf_occurrence"]
    charts["acf_occurrence"] = {
        "type": "line",
        "title": "Autocorrelation — Occurrence (domain mean)",
        "xAxis": {"label": "Lag (hours)", "data": acf_o["lags"]},
        "series": [
            {"name": "Observed", "data": acf_o["obs"]},
            {"name": "Simulated", "data": acf_o["sim"]},
        ],
    }


def _build_event_charts(e: dict, charts: dict) -> None:
    # Event count scalar
    charts["event_count"] = {
        "type": "scalar",
        "items": [
            {"label": "Event Count", "obs": e["event_count"]["obs"],
             "sim": e["event_count"]["sim"]},
        ],
    }

    # Duration histogram
    charts["event_duration"] = {
        "type": "histogram",
        "title": "Event Duration Distribution",
        "series": [
            {"name": "Observed", "bin_centers": e["duration_histogram"]["obs"]["bin_centers"],
             "values": e["duration_histogram"]["obs"]["values"]},
            {"name": "Simulated", "bin_centers": e["duration_histogram"]["sim"]["bin_centers"],
             "values": e["duration_histogram"]["sim"]["values"]},
        ],
    }

    # Volume histogram
    charts["event_volume"] = {
        "type": "histogram",
        "title": "Event Total Volume Distribution",
        "series": [
            {"name": "Observed", "bin_centers": e["volume_histogram"]["obs"]["bin_centers"],
             "values": e["volume_histogram"]["obs"]["values"]},
            {"name": "Simulated", "bin_centers": e["volume_histogram"]["sim"]["bin_centers"],
             "values": e["volume_histogram"]["sim"]["values"]},
        ],
    }

    # Seasonal fraction bar chart
    if "seasonal_fraction" in e:
        sf = e["seasonal_fraction"]
        charts["seasonal_fraction"] = {
            "type": "bar",
            "title": "Seasonal Event Fraction",
            "categories": sf["seasons"],
            "series": [
                {"name": "Observed", "data": sf["obs"]},
                {"name": "Simulated", "data": sf["sim"]},
            ],
        }


def _build_spatial_charts(s: dict, charts: dict) -> None:
    # Mean field heatmaps
    charts["mean_field"] = {
        "type": "heatmap",
        "title": "Temporal Mean Precipitation Field",
        "y": s["mean_field"]["y"],
        "x": s["mean_field"]["x"],
        "obs": s["mean_field"]["obs"],
        "sim": s["mean_field"]["sim"],
    }

    # Variance field heatmaps
    charts["variance_field"] = {
        "type": "heatmap",
        "title": "Temporal Variance Field",
        "y": s["variance_field"]["y"],
        "x": s["variance_field"]["x"],
        "obs": s["variance_field"]["obs"],
        "sim": s["variance_field"]["sim"],
    }

    # Spatial correlation curve
    sc = s["spatial_correlation"]
    charts["spatial_correlation"] = {
        "type": "line",
        "title": "Spatial Correlation vs Distance",
        "xAxis": {"label": "Distance (km)", "data": sc["distance_km"]},
        "series": [
            {"name": "Observed", "data": sc["obs"]},
            {"name": "Simulated", "data": sc["sim"]},
        ],
    }
