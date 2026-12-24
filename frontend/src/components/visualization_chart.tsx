
"use client";

import { useRef, useState } from "react";
import { toPng } from "html-to-image";

import {
  ResponsiveContainer,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  BarChart,
  Bar,
  LineChart,
  Line,
  AreaChart,
  Area,
  ScatterChart,
  Scatter,
  PieChart,
  Pie,
  Cell,
  Treemap,
  ComposedChart,
} from "recharts";

type ChartType =
  | "bar"
  | "line"
  | "area"
  | "scatter"
  | "histogram"
  | "boxplot"
  | "heatmap"
  | "pie"
  | "treemap"
  | "composed";

interface AxisSpec {
  field: string;
  label: string;
  data_type: "number" | "category" | "date" | null;
}

interface SeriesSpec {
  field: string;
  label: string;
  chart_type: "bar" | "line" | "area" | null;
}

interface VisualizationSpec {
  chart_type: ChartType;
  title: string;
  description: string | null;
  x_axis: AxisSpec | null;
  y_axis: AxisSpec | null;
  series: SeriesSpec[];
  data: Record<string, unknown>[];
  config: Record<string, unknown>;
}

interface Props {
  chart: VisualizationSpec;
}

const COLORS = [
  "#60a5fa",
  "#34d399",
  "#a78bfa",
  "#fbbf24",
  "#f87171",
  "#22d3ee",
  "#fb923c",
];

const tooltipStyle = {
  backgroundColor: "#1e293b",
  border: "1px solid #475569",
  borderRadius: "8px",
  color: "#f8fafc",
};

const axisStyle = {
  fill: "#94a3b8",
  fontSize: 12,
};

const MIN_ZOOM = 1;
const MAX_ZOOM = 2.5;
const ZOOM_STEP = 0.25;

function getNumber(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }

  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }

  return null;
}

function getHistogramData(chart: VisualizationSpec) {
  const field = chart.x_axis?.field ?? chart.y_axis?.field;
  if (!field) return [];

  const values = chart.data
    .map((row) => getNumber(row[field]))
    .filter((value): value is number => value !== null);

  if (!values.length) return [];

  const binCount = Math.min(
    20,
    Math.max(5, Math.ceil(Math.sqrt(values.length)))
  );

  const min = Math.min(...values);
  const max = Math.max(...values);
  const width = max === min ? 1 : (max - min) / binCount;

  const bins = Array.from({ length: binCount }, (_, index) => ({
    bin: `${(min + index * width).toFixed(2)}–${(
      min + (index + 1) * width
    ).toFixed(2)}`,
    count: 0,
  }));

  values.forEach((value) => {
    const index =
      min === max
        ? 0
        : Math.min(binCount - 1, Math.floor((value - min) / width));

    bins[index].count += 1;
  });

  return bins;
}

function getBoxplotStats(chart: VisualizationSpec) {
  const field = chart.y_axis?.field ?? chart.x_axis?.field;
  if (!field) return null;

  const values = chart.data
    .map((row) => getNumber(row[field]))
    .filter((value): value is number => value !== null)
    .sort((a, b) => a - b);

  if (!values.length) return null;

  const percentile = (p: number) => {
    const index = (values.length - 1) * p;
    const lower = Math.floor(index);
    const upper = Math.ceil(index);

    return (
      values[lower] +
      (values[upper] - values[lower]) * (index - lower)
    );
  };

  return {
    min: values[0],
    q1: percentile(0.25),
    median: percentile(0.5),
    q3: percentile(0.75),
    max: values[values.length - 1],
  };
}

function ChartBody({ chart }: Props) {
  const { data, x_axis, y_axis, series } = chart;

  const xField = x_axis?.field;
  const yField = y_axis?.field;

  if (!data.length) {
    return <p className="text-sm text-slate-400">No chart data available.</p>;
  }

  const axes = (
    <>
      <CartesianGrid stroke="#334155" strokeDasharray="3 3" />
      <XAxis dataKey={xField} tick={axisStyle} />
      <YAxis tick={axisStyle} />
      <Tooltip contentStyle={tooltipStyle} />
      <Legend />
    </>
  );

  switch (chart.chart_type) {
    case "bar":
      return (
        <BarChart data={data}>
          {axes}
          {series.map((item, index) => (
            <Bar
              key={item.field}
              dataKey={item.field}
              name={item.label}
              fill={COLORS[index % COLORS.length]}
              radius={[4, 4, 0, 0]}
            />
          ))}
          {series.length === 0 && yField && (
            <Bar dataKey={yField} fill={COLORS[0]} radius={[4, 4, 0, 0]} />
          )}
        </BarChart>
      );

    case "line":
      return (
        <LineChart data={data}>
          {axes}
          {series.map((item, index) => (
            <Line
              key={item.field}
              type="monotone"
              dataKey={item.field}
              name={item.label}
              stroke={COLORS[index % COLORS.length]}
              strokeWidth={2}
              dot={false}
            />
          ))}
          {series.length === 0 && yField && (
            <Line dataKey={yField} stroke={COLORS[0]} strokeWidth={2} />
          )}
        </LineChart>
      );

    case "area":
      return (
        <AreaChart data={data}>
          {axes}
          {series.map((item, index) => (
            <Area
              key={item.field}
              type="monotone"
              dataKey={item.field}
              name={item.label}
              stroke={COLORS[index % COLORS.length]}
              fill={COLORS[index % COLORS.length]}
              fillOpacity={0.2}
            />
          ))}
          {series.length === 0 && yField && (
            <Area dataKey={yField} stroke={COLORS[0]} fill={COLORS[0]} />
          )}
        </AreaChart>
      );

    case "scatter":
      return (
        <ScatterChart>
          <CartesianGrid stroke="#334155" strokeDasharray="3 3" />
          <XAxis dataKey={xField} name={x_axis?.label} tick={axisStyle} />
          <YAxis dataKey={yField} name={y_axis?.label} tick={axisStyle} />
          <Tooltip
            contentStyle={tooltipStyle}
            cursor={{ strokeDasharray: "3 3" }}
          />
          <Scatter data={data} fill={COLORS[0]} />
        </ScatterChart>
      );

    case "pie":
      return (
        <PieChart>
          <Tooltip contentStyle={tooltipStyle} />
          <Legend />
          <Pie
            data={data}
            dataKey={yField ?? "value"}
            nameKey={xField ?? "name"}
            outerRadius="75%"
            label
          >
            {data.map((_, index) => (
              <Cell key={index} fill={COLORS[index % COLORS.length]} />
            ))}
          </Pie>
        </PieChart>
      );

    case "treemap":
      return (
        <Treemap
          data={data}
          dataKey={yField ?? "value"}
          nameKey={xField ?? "name"}
          stroke="#0f172a"
          fill={COLORS[0]}
        />
      );

    case "composed":
      return (
        <ComposedChart data={data}>
          {axes}
          {series.map((item, index) => {
            const color = COLORS[index % COLORS.length];

            if (item.chart_type === "line") {
              return (
                <Line
                  key={item.field}
                  dataKey={item.field}
                  name={item.label}
                  stroke={color}
                  strokeWidth={2}
                />
              );
            }

            if (item.chart_type === "area") {
              return (
                <Area
                  key={item.field}
                  dataKey={item.field}
                  name={item.label}
                  stroke={color}
                  fill={color}
                  fillOpacity={0.15}
                />
              );
            }

            return (
              <Bar
                key={item.field}
                dataKey={item.field}
                name={item.label}
                fill={color}
              />
            );
          })}
        </ComposedChart>
      );

    case "histogram": {
      const bins = getHistogramData(chart);

      return (
        <BarChart data={bins}>
          <CartesianGrid stroke="#334155" strokeDasharray="3 3" />
          <XAxis dataKey="bin" tick={axisStyle} />
          <YAxis tick={axisStyle} />
          <Tooltip contentStyle={tooltipStyle} />
          <Bar dataKey="count" fill={COLORS[0]} />
        </BarChart>
      );
    }

    case "boxplot": {
      const stats = getBoxplotStats(chart);

      if (!stats) {
        return (
          <p className="text-sm text-slate-400">
            No numeric data for boxplot.
          </p>
        );
      }

      return (
        <div className="grid grid-cols-2 gap-3 text-sm text-slate-300 sm:grid-cols-5">
          {Object.entries(stats).map(([label, value]) => (
            <div
              key={label}
              className="rounded-lg border border-slate-700 bg-slate-800/60 p-3"
            >
              <p className="capitalize text-slate-400">{label}</p>
              <p className="mt-1 font-semibold text-slate-100">
                {value.toLocaleString(undefined, {
                  maximumFractionDigits: 2,
                })}
              </p>
            </div>
          ))}
        </div>
      );
    }

    case "heatmap": {
      const numericValues = data
        .flatMap((row) => Object.values(row).map(getNumber))
        .filter((value): value is number => value !== null);

      const max = Math.max(...numericValues, 1);
      const fields = Object.keys(data[0]);

      return (
        <div className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-1 text-xs">
            <thead>
              <tr>
                {fields.map((field) => (
                  <th key={field} className="p-2 text-left text-slate-400">
                    {field}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.map((row, rowIndex) => (
                <tr key={rowIndex}>
                  {fields.map((field) => {
                    const value = getNumber(row[field]);
                    const intensity =
                      value === null
                        ? 0
                        : Math.max(0, Math.min(1, value / max));

                    return (
                      <td
                        key={field}
                        title={`${field}: ${row[field] ?? "—"}`}
                        className="rounded p-2 text-center text-slate-950"
                        style={{
                          backgroundColor: `rgba(96, 165, 250, ${0.15 + intensity * 0.85})`,
                        }}
                      >
                        {row[field] == null ? "—" : String(row[field])}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
    }

    default:
      return <p className="text-sm text-slate-400">Unsupported chart type.</p>;
  }
}

function ChartControls({
  zoom,
  onZoomIn,
  onZoomOut,
  onReset,
  onMaximize,
  onSave,
  isFullscreen,
}: {
  zoom: number;
  onZoomIn: () => void;
  onZoomOut: () => void;
  onReset: () => void;
  onMaximize: () => void;
  onSave: () => void;
  isFullscreen: boolean;
}) {
  const buttonClass =
    "rounded-lg border border-slate-700 p-2 text-slate-300 transition hover:bg-slate-700 hover:text-white disabled:cursor-not-allowed disabled:opacity-40";

  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="mr-1 text-xs tabular-nums text-slate-400">
        {Math.round(zoom * 100)}%
      </span>

      <button
        type="button"
        onClick={onZoomOut}
        disabled={zoom <= MIN_ZOOM}
        title="Zoom out"
        aria-label="Zoom out"
        className={buttonClass}
      >
        <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2">
          <circle cx="11" cy="11" r="7" />
          <path d="m16 16 4 4M8 11h6" />
        </svg>
      </button>

      <button
        type="button"
        onClick={onZoomIn}
        disabled={zoom >= MAX_ZOOM}
        title="Zoom in"
        aria-label="Zoom in"
        className={buttonClass}
      >
        <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2">
          <circle cx="11" cy="11" r="7" />
          <path d="m16 16 4 4M11 8v6M8 11h6" />
        </svg>
      </button>

      <button
        type="button"
        onClick={onReset}
        disabled={zoom === 1}
        title="Reset zoom"
        aria-label="Reset zoom"
        className={buttonClass}
      >
        <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2">
          <path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
          <path d="M3 3v5h5" />
        </svg>
      </button>

      <button
        type="button"
        onClick={onMaximize}
        title={isFullscreen ? "Exit full screen" : "Maximize chart"}
        aria-label={isFullscreen ? "Exit full screen" : "Maximize chart"}
        className={buttonClass}
      >
        {isFullscreen ? (
          <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M8 3v5H3M16 3v5h5M8 21v-5H3M16 21v-5h5" />
          </svg>
        ) : (
          <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M8 3H3v5M16 3h5v5M8 21H3v-5M16 21h5v-5" />
          </svg>
        )}
      </button>

      <button
        type="button"
        onClick={onSave}
        title="Save chart as PNG"
        aria-label="Save chart as PNG"
        className={buttonClass}
      >
        <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2">
          <path d="M12 3v12m-5-5 5 5 5-5M4 17v4h16v-4" />
        </svg>
      </button>
    </div>
  );
}

export default function VisualizationChart({ chart }: Props) {
  const chartRef = useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = useState(1);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  const zoomIn = () => {
    setZoom((current) =>
      Math.min(MAX_ZOOM, Number((current + ZOOM_STEP).toFixed(2)))
    );
  };

  const zoomOut = () => {
    setZoom((current) =>
      Math.max(MIN_ZOOM, Number((current - ZOOM_STEP).toFixed(2)))
    );
  };

  const resetZoom = () => setZoom(1);

  const toggleFullscreen = () => {
    setIsFullscreen((current) => !current);
  };

  const saveChart = async () => {
    if (!chartRef.current || saving) return;

    setSaving(true);
    setSaveError(null);

    try {
      const dataUrl = await toPng(chartRef.current, {
        cacheBust: true,
        pixelRatio: 2,
        backgroundColor: "#0f172a",
      });

      const link = document.createElement("a");
      link.download = `${chart.title
        .trim()
        .replace(/[^a-z0-9]+/gi, "-")
        .replace(/^-|-$/g, "")
        .toLowerCase() || "opspilot-chart"}.png`;

      link.href = dataUrl;
      link.click();
    } catch (error) {
      console.error("Chart export failed:", error);
      setSaveError("Unable to export chart. Please try again.");
    } finally {
      setSaving(false);
    }
  };

  const controls = (
    <ChartControls
      zoom={zoom}
      onZoomIn={zoomIn}
      onZoomOut={zoomOut}
      onReset={resetZoom}
      onMaximize={toggleFullscreen}
      onSave={saveChart}
      isFullscreen={isFullscreen}
    />
  );

  return (
    <>
      <section
        className={
          isFullscreen
            ? "fixed inset-0 z-[100] flex flex-col overflow-auto bg-slate-950 p-5 sm:p-8"
            : "my-4 rounded-xl border border-slate-700 bg-slate-900/70 p-4"
        }
      >
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0 flex-1">
            <h3 className="font-semibold text-slate-100">{chart.title}</h3>

            {chart.description && (
              <p className="mt-1 text-sm text-slate-400">
                {chart.description}
              </p>
            )}
          </div>

          {controls}
        </div>

        {saveError && (
          <p role="alert" className="mt-3 text-xs text-red-400">
            {saveError}
          </p>
        )}

        {saving && (
          <p className="mt-3 text-xs text-slate-400">
            Preparing chart export...
          </p>
        )}

        <div
          ref={chartRef}
          className={`mt-4 w-full overflow-auto rounded-lg bg-slate-950/40 ${
            isFullscreen ? "flex-1 min-h-0" : ""
          }`}
        >
          <div
            className="w-full origin-top-left transition-transform duration-200"
            style={{
              transform: `scale(${zoom})`,
              width: `${100 / zoom}%`,
              transformOrigin: "top left",
            }}
          >
            <div
              className={
                isFullscreen
                  ? "h-[calc(100vh-180px)] min-h-[400px] w-full"
                  : "h-72 w-full"
              }
            >
              {chart.chart_type === "boxplot" ||
              chart.chart_type === "heatmap" ? (
                <ChartBody chart={chart} />
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <ChartBody chart={chart} />
                </ResponsiveContainer>
              )}
            </div>
          </div>
        </div>
      </section>
    </>
  );
}

