import { requestJson } from "./model-api.js";

/** @typedef {{second_started_at: number, value: number}} ThroughputSample */
/** @typedef {{model_id: string, unit: keyof typeof unitLabels, samples: ThroughputSample[]}} ThroughputHistory */

const unitLabels = {
    tokens_per_second: "Tokens/s",
    images_per_second: "Images/s",
    seconds_output_per_second: "Playback seconds/s",
};
const historySeconds = 300;
const rateFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const pipeline = document.querySelector("#throughput-pipeline");
const plot = document.querySelector("#throughput-chart");
const { width, height } = plot.viewBox.baseVal;
const line = document.querySelector("#throughput-line");
const marker = document.querySelector("#throughput-marker");
const unit = document.querySelector("#throughput-unit");
const latestLabel = document.querySelector("#throughput-latest");
const maximumLabel = document.querySelector("#throughput-maximum");
const midpointLabel = document.querySelector("#throughput-midpoint");
const description = document.querySelector("#throughput-chart-description");
const status = document.querySelector("#throughput-status");

/** @type {Map<string, string>} */
let modelIds = new Map();
/** @type {Map<string, ThroughputHistory>} */
let histories = new Map();
let refreshing = false;
let refreshFailed = false;

/**
 * Link each pipeline in the selector to its model using the dashboard catalog.
 * @param {{id: string, modality: string}[]} models
 * @returns {void}
 */
export function setThroughputModels(models) {
    modelIds = new Map(models.map(({ modality, id }) => [modality, id]));
    renderThroughput();
}

/**
 * Draw the selected pipeline on a fixed five-minute horizontal scale.
 * @returns {void}
 */
function renderThroughput() {
    const modelId = modelIds.get(pipeline.value);
    const history = modelId === undefined ? undefined : histories.get(modelId);
    const samples = history?.samples ?? [];
    const latest = samples.at(-1);
    const unitLabel = history ? unitLabels[history.unit] : "";
    const peak = Math.max(0, ...samples.map(({ value }) => value));
    const maximum = Math.max(1, Math.ceil(peak));
    const windowSpan = historySeconds - 1;
    const windowStart = latest ? latest.second_started_at - windowSpan : 0;
    const points = samples.map(({ second_started_at: second, value }) => {
        const x = ((second - windowStart) / windowSpan) * width;
        const y = (1 - value / maximum) * height;
        return `${x},${y}`;
    });

    line.setAttribute("points", points.join(" "));
    marker.setAttribute("d", latest ? `M ${points.at(-1)} h -0.01` : "");
    unit.textContent = unitLabel;
    latestLabel.textContent = `Latest ${latest ? rateFormat.format(latest.value) : "—"}`;
    maximumLabel.textContent = latest ? rateFormat.format(maximum) : "—";
    midpointLabel.textContent = latest ? rateFormat.format(maximum / 2) : "—";
    description.textContent = latest
        ? `Latest ${rateFormat.format(latest.value)} ${unitLabel}. Peak ${rateFormat.format(peak)} ${unitLabel}.`
        : "No completed throughput samples.";

    const message = refreshFailed ? "Throughput refresh failed. Retrying…"
        : latest ? "" : "Waiting for throughput samples…";
    if (status.textContent !== message) status.textContent = message;
}

/**
 * Fetch a new history without overlapping requests or clearing the last good data.
 * @returns {Promise<void>}
 */
async function refreshThroughput() {
    if (refreshing) return;
    refreshing = true;
    try {
        /** @type {{data: ThroughputHistory[]}} */
        const { data } = await requestJson("/system/throughput", {
            signal: AbortSignal.timeout(8000),
        });
        histories = new Map(data.map((history) => [history.model_id, history]));
        refreshFailed = false;
    } catch {
        refreshFailed = true;
    } finally {
        refreshing = false;
    }
    renderThroughput();
}

pipeline.addEventListener("change", renderThroughput);
refreshThroughput();
setInterval(refreshThroughput, 1000);
