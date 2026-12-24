from typing import Any, Literal

from pydantic import BaseModel, Field


ChartType = Literal[
    "bar",
    "line",
    "area",
    "scatter",
    "histogram",
    "boxplot",
    "heatmap",
    "pie",
    "treemap",
    "composed",
]


class AxisSpec(BaseModel):
    field: str
    label: str
    data_type: Literal["number", "category", "date"] | None = None


class SeriesSpec(BaseModel):
    field: str
    label: str
    chart_type: Literal["bar", "line", "area"] | None = None


class VisualizationSpec(BaseModel):
    chart_type: ChartType
    title: str
    description: str | None = None

    x_axis: AxisSpec | None = None
    y_axis: AxisSpec | None = None

    series: list[SeriesSpec] = Field(default_factory=list)

    # Chart-specific structured data.
    data: list[dict[str, Any]] = Field(default_factory=list)

    # Additional options such as bins, groups, or formatting.
    config: dict[str, Any] = Field(default_factory=dict)


class VisualizationResult(BaseModel):
    charts: list[VisualizationSpec] = Field(default_factory=list)