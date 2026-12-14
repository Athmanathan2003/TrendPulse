const API_URL = "http://127.0.0.1:8000";

const symbolInput = document.getElementById("symbol");
const predictBtn = document.getElementById("predictBtn");
const message = document.getElementById("message");

// Call the API and return JSON, or throw an error with the API's message
async function fetchJSON(path) {
    const res = await fetch(API_URL + path);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Request failed");
    return data;
}

function showMessage(text, isError = false) {
    message.textContent = text;
    message.className = isError ? "message error" : "message";
}

// Next weekday after a date (skips Saturday and Sunday)
function nextTradingDay(dateStr) {
    const d = new Date(dateStr);
    do { d.setDate(d.getDate() + 1); } while (d.getDay() === 0 || d.getDay() === 6);
    return d.toISOString().slice(0, 10);
}

function showPrediction(p) {
    document.getElementById("lastDate").textContent = p.last_date;
    document.getElementById("lastClose").textContent = "$" + p.last_close.toFixed(2);
    document.getElementById("predClose").textContent = "$" + p.predicted_close.toFixed(2);

    const change = document.getElementById("predChange");
    const sign = p.predicted_change_percent >= 0 ? "+" : "";
    change.textContent = sign + p.predicted_change_percent.toFixed(2) + "%";
    change.className = p.predicted_change_percent >= 0 ? "up" : "down";
}

function drawChart(history, p) {
    const historyLine = {
        x: history.dates,
        y: history.prices,
        type: "scatter",
        mode: "lines",
        name: "Actual Close",
        line: { color: "#2563eb" },
    };

    const predictionLine = {
        x: [p.last_date, nextTradingDay(p.last_date)],
        y: [p.last_close, p.predicted_close],
        type: "scatter",
        mode: "lines+markers",
        name: "LSTM Prediction",
        line: { color: "#dc2626", dash: "dash" },
    };

    const layout = {
        title: history.symbol + " Closing Price",
        xaxis: { title: "Date" },
        yaxis: { title: "Price (USD)" },
        margin: { t: 50, l: 60, r: 20, b: 50 },
        legend: { orientation: "h", y: -0.2 },
    };

    Plotly.newPlot("chart", [historyLine, predictionLine], layout, { responsive: true });
}

async function loadMetrics() {
    try {
        const m = await fetchJSON("/metrics");
        document.getElementById("metricsBody").innerHTML = `
      <tr><td>MAE</td><td>${m.lstm.mae}</td><td>${m.baseline.mae}</td></tr>
      <tr><td>RMSE</td><td>${m.lstm.rmse}</td><td>${m.baseline.rmse}</td></tr>
      <tr><td>MAPE</td><td>${m.lstm.mape}%</td><td>${m.baseline.mape}%</td></tr>
    `;
    } catch (err) {
        showMessage("Could not load metrics: " + err.message, true);
    }
}

async function loadStock() {
    const symbol = symbolInput.value.trim().toUpperCase();
    if (!symbol) {
        showMessage("Please enter a stock symbol.", true);
        return;
    }

    predictBtn.disabled = true;
    showMessage("Loading " + symbol + "...");

    try {
        const [history, prediction] = await Promise.all([
            fetchJSON("/history/" + symbol),
            fetchJSON("/predict/" + symbol),
        ]);
        showPrediction(prediction);
        drawChart(history, prediction);
        showMessage("");
    } catch (err) {
        showMessage("Error: " + err.message + " (check the symbol and that the backend is running)", true);
    } finally {
        predictBtn.disabled = false;
    }
}

predictBtn.addEventListener("click", loadStock);
symbolInput.addEventListener("keydown", (e) => { if (e.key === "Enter") loadStock(); });

// Load metrics and AAPL when the page opens
loadMetrics();
loadStock();