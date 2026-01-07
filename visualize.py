"""TensorBoard-style Visualization Dashboard for Mini-RL training logs.

A web-based dashboard for visualizing training metrics, including:
- Interactive line charts for scalar metrics
- Parameter distribution histograms
- Experiment comparison
- Real-time log monitoring
"""

import argparse
import json
import os
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from flask import Flask, jsonify, render_template_string, request, send_from_directory
except ImportError:
    print("Flask not found. Install with: pip install flask")
    Flask = None

from logger import LogReader


# HTML Template for the dashboard
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Mini-RL Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        :root {
            --bg-primary: #1a1a2e;
            --bg-secondary: #16213e;
            --bg-tertiary: #0f3460;
            --accent: #e94560;
            --accent-hover: #ff6b6b;
            --text-primary: #eee;
            --text-secondary: #aaa;
            --border: #333;
            --success: #4caf50;
            --warning: #ff9800;
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
        }

        /* Header */
        .header {
            background: var(--bg-secondary);
            padding: 1rem 2rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid var(--border);
            position: sticky;
            top: 0;
            z-index: 100;
        }

        .logo {
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }

        .logo-icon {
            width: 32px;
            height: 32px;
            background: linear-gradient(135deg, var(--accent), var(--accent-hover));
            border-radius: 6px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: bold;
            font-size: 1.2rem;
        }

        .logo-text {
            font-size: 1.25rem;
            font-weight: 600;
        }

        .header-controls {
            display: flex;
            gap: 1rem;
            align-items: center;
        }

        .auto-refresh {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.9rem;
            color: var(--text-secondary);
        }

        .auto-refresh input[type="checkbox"] {
            width: 18px;
            height: 18px;
            accent-color: var(--accent);
        }

        /* Main Layout */
        .container {
            display: flex;
            min-height: calc(100vh - 60px);
        }

        /* Sidebar */
        .sidebar {
            width: 280px;
            background: var(--bg-secondary);
            border-right: 1px solid var(--border);
            padding: 1rem;
            overflow-y: auto;
            flex-shrink: 0;
        }

        .sidebar-section {
            margin-bottom: 1.5rem;
        }

        .sidebar-title {
            font-size: 0.85rem;
            text-transform: uppercase;
            color: var(--text-secondary);
            margin-bottom: 0.75rem;
            letter-spacing: 0.5px;
        }

        .experiment-list {
            list-style: none;
        }

        .experiment-item {
            padding: 0.6rem 0.75rem;
            margin-bottom: 0.25rem;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.2s;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .experiment-item:hover {
            background: var(--bg-tertiary);
        }

        .experiment-item.active {
            background: var(--accent);
            color: white;
        }

        .experiment-checkbox {
            width: 16px;
            height: 16px;
            accent-color: var(--accent);
        }

        .experiment-name {
            flex: 1;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            font-size: 0.9rem;
        }

        .experiment-status {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--success);
        }

        .tag-list {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }

        .tag-item {
            padding: 0.4rem 0.75rem;
            background: var(--bg-tertiary);
            border-radius: 4px;
            font-size: 0.8rem;
            cursor: pointer;
            transition: all 0.2s;
        }

        .tag-item:hover {
            background: var(--accent);
        }

        .tag-item.active {
            background: var(--accent);
        }

        /* Main Content */
        .main-content {
            flex: 1;
            padding: 1.5rem;
            overflow-y: auto;
        }

        .tab-bar {
            display: flex;
            gap: 0.25rem;
            margin-bottom: 1.5rem;
            border-bottom: 1px solid var(--border);
            padding-bottom: 0.5rem;
        }

        .tab {
            padding: 0.6rem 1.25rem;
            background: transparent;
            border: none;
            color: var(--text-secondary);
            cursor: pointer;
            font-size: 0.95rem;
            border-radius: 6px 6px 0 0;
            transition: all 0.2s;
        }

        .tab:hover {
            color: var(--text-primary);
            background: var(--bg-tertiary);
        }

        .tab.active {
            color: var(--accent);
            background: var(--bg-tertiary);
            border-bottom: 2px solid var(--accent);
        }

        /* Charts */
        .charts-container {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 1.5rem;
        }

        .chart-card {
            background: var(--bg-secondary);
            border-radius: 8px;
            padding: 1rem;
            border: 1px solid var(--border);
        }

        .chart-title {
            font-size: 1rem;
            margin-bottom: 0.75rem;
            color: var(--text-primary);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .chart-controls {
            display: flex;
            gap: 0.5rem;
        }

        .chart-btn {
            padding: 0.25rem 0.5rem;
            background: var(--bg-tertiary);
            border: none;
            color: var(--text-secondary);
            cursor: pointer;
            border-radius: 4px;
            font-size: 0.75rem;
        }

        .chart-btn:hover {
            background: var(--accent);
            color: white;
        }

        .chart {
            height: 300px;
        }

        /* Config Panel */
        .config-panel {
            background: var(--bg-secondary);
            border-radius: 8px;
            padding: 1.5rem;
            border: 1px solid var(--border);
        }

        .config-title {
            font-size: 1.1rem;
            margin-bottom: 1rem;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid var(--border);
        }

        .config-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
        }

        .config-item {
            display: flex;
            flex-direction: column;
            gap: 0.25rem;
        }

        .config-label {
            font-size: 0.85rem;
            color: var(--text-secondary);
        }

        .config-value {
            font-family: 'Consolas', monospace;
            color: var(--accent);
        }

        /* Histogram View */
        .histogram-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 1.5rem;
        }

        /* Loading & Empty States */
        .loading, .empty-state {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 400px;
            color: var(--text-secondary);
            gap: 1rem;
        }

        .loading-spinner {
            width: 40px;
            height: 40px;
            border: 3px solid var(--border);
            border-top-color: var(--accent);
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }

        /* Smoothing slider */
        .smoothing-control {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.75rem 1rem;
            background: var(--bg-secondary);
            border-radius: 6px;
            margin-bottom: 1rem;
        }

        .smoothing-control label {
            font-size: 0.9rem;
            color: var(--text-secondary);
        }

        .smoothing-control input[type="range"] {
            width: 150px;
            accent-color: var(--accent);
        }

        .smoothing-value {
            font-family: monospace;
            color: var(--accent);
            min-width: 40px;
        }

        /* Responsive */
        @media (max-width: 900px) {
            .sidebar {
                width: 220px;
            }

            .charts-container {
                grid-template-columns: 1fr;
            }
        }

        @media (max-width: 600px) {
            .container {
                flex-direction: column;
            }

            .sidebar {
                width: 100%;
                border-right: none;
                border-bottom: 1px solid var(--border);
            }
        }
    </style>
</head>
<body>
    <header class="header">
        <div class="logo">
            <div class="logo-icon">RL</div>
            <span class="logo-text">Mini-RL Dashboard</span>
        </div>
        <div class="header-controls">
            <label class="auto-refresh">
                <input type="checkbox" id="autoRefresh" checked>
                Auto-refresh (5s)
            </label>
        </div>
    </header>

    <div class="container">
        <aside class="sidebar">
            <div class="sidebar-section">
                <div class="sidebar-title">Experiments</div>
                <ul class="experiment-list" id="experimentList">
                    <li class="loading">Loading...</li>
                </ul>
            </div>

            <div class="sidebar-section" id="tagsSection" style="display: none;">
                <div class="sidebar-title">Metrics</div>
                <div class="tag-list" id="tagList"></div>
            </div>
        </aside>

        <main class="main-content">
            <div class="tab-bar">
                <button class="tab active" data-tab="scalars">Scalars</button>
                <button class="tab" data-tab="histograms">Histograms</button>
                <button class="tab" data-tab="config">Config</button>
            </div>

            <div id="scalarsTab" class="tab-content">
                <div class="smoothing-control">
                    <label>Smoothing:</label>
                    <input type="range" id="smoothingSlider" min="0" max="0.99" step="0.01" value="0.6">
                    <span class="smoothing-value" id="smoothingValue">0.6</span>
                </div>
                <div class="charts-container" id="scalarCharts">
                    <div class="empty-state">
                        <p>Select an experiment to view metrics</p>
                    </div>
                </div>
            </div>

            <div id="histogramsTab" class="tab-content" style="display: none;">
                <div class="histogram-grid" id="histogramCharts">
                    <div class="empty-state">
                        <p>Select an experiment to view histograms</p>
                    </div>
                </div>
            </div>

            <div id="configTab" class="tab-content" style="display: none;">
                <div class="config-panel" id="configPanel">
                    <div class="empty-state">
                        <p>Select an experiment to view configuration</p>
                    </div>
                </div>
            </div>
        </main>
    </div>

    <script>
        // State
        let selectedExperiments = new Set();
        let experiments = [];
        let currentTab = 'scalars';
        let smoothing = 0.6;
        let refreshInterval = null;

        // Colors for multiple experiments
        const colors = [
            '#e94560', '#4ecdc4', '#ffe66d', '#95e1d3', '#f38181',
            '#aa96da', '#fcbad3', '#a8d8ea', '#ffb6b9', '#fae3d9'
        ];

        // Plotly layout defaults
        const layoutDefaults = {
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: { color: '#eee', family: 'Segoe UI, sans-serif' },
            margin: { t: 30, r: 30, b: 40, l: 50 },
            xaxis: {
                gridcolor: '#333',
                zerolinecolor: '#444',
                title: { text: 'Step' }
            },
            yaxis: {
                gridcolor: '#333',
                zerolinecolor: '#444'
            },
            legend: {
                orientation: 'h',
                y: 1.1,
                bgcolor: 'rgba(0,0,0,0)'
            },
            hovermode: 'x unified'
        };

        // Exponential moving average smoothing
        function smoothData(data, factor) {
            if (factor === 0 || data.length === 0) return data;
            const smoothed = [data[0]];
            for (let i = 1; i < data.length; i++) {
                smoothed.push(factor * smoothed[i-1] + (1 - factor) * data[i]);
            }
            return smoothed;
        }

        // Fetch experiments list
        async function fetchExperiments() {
            try {
                const response = await fetch('/api/experiments');
                experiments = await response.json();
                renderExperimentList();
            } catch (error) {
                console.error('Error fetching experiments:', error);
            }
        }

        // Render experiment list
        function renderExperimentList() {
            const list = document.getElementById('experimentList');
            if (experiments.length === 0) {
                list.innerHTML = '<li class="empty-state" style="min-height: auto; padding: 1rem;"><p>No experiments found</p></li>';
                return;
            }

            list.innerHTML = experiments.map((exp, i) => `
                <li class="experiment-item ${selectedExperiments.has(exp) ? 'active' : ''}"
                    data-experiment="${exp}">
                    <input type="checkbox" class="experiment-checkbox"
                           ${selectedExperiments.has(exp) ? 'checked' : ''}
                           onchange="toggleExperiment('${exp}')">
                    <span class="experiment-name">${exp}</span>
                    <span class="experiment-status"></span>
                </li>
            `).join('');

            // Click handler for selecting experiment
            list.querySelectorAll('.experiment-item').forEach(item => {
                item.addEventListener('click', (e) => {
                    if (e.target.type !== 'checkbox') {
                        const exp = item.dataset.experiment;
                        toggleExperiment(exp);
                    }
                });
            });
        }

        // Toggle experiment selection
        function toggleExperiment(exp) {
            if (selectedExperiments.has(exp)) {
                selectedExperiments.delete(exp);
            } else {
                selectedExperiments.add(exp);
            }
            renderExperimentList();
            loadData();
        }

        // Load data for selected experiments
        async function loadData() {
            if (selectedExperiments.size === 0) {
                document.getElementById('scalarCharts').innerHTML = '<div class="empty-state"><p>Select an experiment to view metrics</p></div>';
                document.getElementById('histogramCharts').innerHTML = '<div class="empty-state"><p>Select an experiment to view histograms</p></div>';
                document.getElementById('configPanel').innerHTML = '<div class="empty-state"><p>Select an experiment to view configuration</p></div>';
                document.getElementById('tagsSection').style.display = 'none';
                return;
            }

            // Load scalars
            const scalarData = {};
            const configData = {};
            const histogramData = {};
            const allTags = new Set();

            for (const exp of selectedExperiments) {
                try {
                    // Fetch scalars
                    const scalarResponse = await fetch(`/api/scalars/${exp}`);
                    scalarData[exp] = await scalarResponse.json();
                    Object.keys(scalarData[exp]).forEach(tag => allTags.add(tag));

                    // Fetch config
                    const configResponse = await fetch(`/api/config/${exp}`);
                    configData[exp] = await configResponse.json();

                    // Fetch histograms
                    const histResponse = await fetch(`/api/histograms/${exp}`);
                    histogramData[exp] = await histResponse.json();
                } catch (error) {
                    console.error(`Error loading data for ${exp}:`, error);
                }
            }

            renderTags(allTags);
            renderScalars(scalarData);
            renderConfig(configData);
            renderHistograms(histogramData);
        }

        // Render metric tags
        function renderTags(tags) {
            const section = document.getElementById('tagsSection');
            const list = document.getElementById('tagList');

            if (tags.size === 0) {
                section.style.display = 'none';
                return;
            }

            section.style.display = 'block';

            // Group tags by prefix
            const groups = {};
            for (const tag of tags) {
                const prefix = tag.split('/')[0];
                if (!groups[prefix]) groups[prefix] = [];
                groups[prefix].push(tag);
            }

            list.innerHTML = Object.entries(groups).map(([prefix, tags]) =>
                tags.map(tag => `<span class="tag-item" data-tag="${tag}">${tag.split('/').pop()}</span>`).join('')
            ).join('');
        }

        // Render scalar charts
        function renderScalars(data) {
            const container = document.getElementById('scalarCharts');

            // Group metrics by tag
            const tagData = {};
            const expList = Array.from(selectedExperiments);

            for (const [exp, scalars] of Object.entries(data)) {
                for (const [tag, values] of Object.entries(scalars)) {
                    if (!tagData[tag]) tagData[tag] = {};
                    tagData[tag][exp] = values;
                }
            }

            if (Object.keys(tagData).length === 0) {
                container.innerHTML = '<div class="empty-state"><p>No scalar data available</p></div>';
                return;
            }

            // Create charts
            container.innerHTML = Object.keys(tagData).map(tag => `
                <div class="chart-card">
                    <div class="chart-title">
                        <span>${tag}</span>
                        <div class="chart-controls">
                            <button class="chart-btn" onclick="downloadChart('chart-${tag.replace(/\\//g, '-')}')">Download</button>
                        </div>
                    </div>
                    <div class="chart" id="chart-${tag.replace(/\\//g, '-')}"></div>
                </div>
            `).join('');

            // Plot each metric
            for (const [tag, expData] of Object.entries(tagData)) {
                const traces = [];
                let colorIdx = 0;

                for (const exp of expList) {
                    if (expData[exp]) {
                        const values = expData[exp];
                        const steps = values.map(v => v.step);
                        const rawValues = values.map(v => v.value);
                        const smoothedValues = smoothData(rawValues, smoothing);

                        // Smoothed line
                        traces.push({
                            x: steps,
                            y: smoothedValues,
                            name: exp,
                            type: 'scatter',
                            mode: 'lines',
                            line: { color: colors[colorIdx % colors.length], width: 2 }
                        });

                        // Raw data (faded)
                        if (smoothing > 0) {
                            traces.push({
                                x: steps,
                                y: rawValues,
                                name: `${exp} (raw)`,
                                type: 'scatter',
                                mode: 'lines',
                                line: { color: colors[colorIdx % colors.length], width: 1, opacity: 0.3 },
                                opacity: 0.3,
                                showlegend: false
                            });
                        }
                        colorIdx++;
                    }
                }

                const chartId = `chart-${tag.replace(/\\//g, '-')}`;
                Plotly.newPlot(chartId, traces, {
                    ...layoutDefaults,
                    title: null
                }, { responsive: true });
            }
        }

        // Render histograms
        function renderHistograms(data) {
            const container = document.getElementById('histogramCharts');

            // Get all histogram tags
            const allTags = new Set();
            for (const [exp, histograms] of Object.entries(data)) {
                Object.keys(histograms).forEach(tag => allTags.add(tag));
            }

            if (allTags.size === 0) {
                container.innerHTML = '<div class="empty-state"><p>No histogram data available</p></div>';
                return;
            }

            // Create charts for each tag (showing latest histogram)
            container.innerHTML = Array.from(allTags).map(tag => `
                <div class="chart-card">
                    <div class="chart-title">${tag}</div>
                    <div class="chart" id="hist-${tag.replace(/\\//g, '-')}"></div>
                </div>
            `).join('');

            // Plot histograms
            for (const tag of allTags) {
                const traces = [];
                let colorIdx = 0;

                for (const [exp, histograms] of Object.entries(data)) {
                    if (histograms[tag] && histograms[tag].length > 0) {
                        // Get latest histogram
                        const latest = histograms[tag][histograms[tag].length - 1];

                        traces.push({
                            x: latest.bin_edges.slice(0, -1),
                            y: latest.histogram,
                            name: `${exp} (step ${latest.step})`,
                            type: 'bar',
                            marker: {
                                color: colors[colorIdx % colors.length],
                                opacity: 0.7
                            }
                        });
                        colorIdx++;
                    }
                }

                const chartId = `hist-${tag.replace(/\\//g, '-')}`;
                Plotly.newPlot(chartId, traces, {
                    ...layoutDefaults,
                    barmode: 'overlay',
                    xaxis: { ...layoutDefaults.xaxis, title: { text: 'Value' } },
                    yaxis: { ...layoutDefaults.yaxis, title: { text: 'Count' } }
                }, { responsive: true });
            }
        }

        // Render config panel
        function renderConfig(data) {
            const panel = document.getElementById('configPanel');

            const expList = Array.from(selectedExperiments);
            if (expList.length === 0) {
                panel.innerHTML = '<div class="empty-state"><p>Select an experiment to view configuration</p></div>';
                return;
            }

            panel.innerHTML = expList.map(exp => {
                const config = data[exp] || {};
                return `
                    <div class="config-title">${exp}</div>
                    <div class="config-grid">
                        ${Object.entries(config).map(([key, value]) => `
                            <div class="config-item">
                                <span class="config-label">${key}</span>
                                <span class="config-value">${JSON.stringify(value)}</span>
                            </div>
                        `).join('')}
                    </div>
                `;
            }).join('<hr style="margin: 1.5rem 0; border-color: var(--border);">');
        }

        // Download chart as image
        function downloadChart(chartId) {
            Plotly.downloadImage(chartId, {
                format: 'png',
                width: 1200,
                height: 600,
                filename: chartId
            });
        }

        // Tab switching
        document.querySelectorAll('.tab').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
                tab.classList.add('active');

                currentTab = tab.dataset.tab;
                document.querySelectorAll('.tab-content').forEach(content => {
                    content.style.display = 'none';
                });
                document.getElementById(`${currentTab}Tab`).style.display = 'block';
            });
        });

        // Smoothing slider
        document.getElementById('smoothingSlider').addEventListener('input', (e) => {
            smoothing = parseFloat(e.target.value);
            document.getElementById('smoothingValue').textContent = smoothing.toFixed(2);
            loadData();
        });

        // Auto-refresh toggle
        document.getElementById('autoRefresh').addEventListener('change', (e) => {
            if (e.target.checked) {
                refreshInterval = setInterval(() => {
                    fetchExperiments();
                    loadData();
                }, 5000);
            } else {
                clearInterval(refreshInterval);
            }
        });

        // Initial load
        fetchExperiments();

        // Start auto-refresh
        refreshInterval = setInterval(() => {
            fetchExperiments();
            if (selectedExperiments.size > 0) {
                loadData();
            }
        }, 5000);
    </script>
</body>
</html>
"""


def create_app(log_dir: str) -> Flask:
    """Create Flask application for the dashboard."""
    if Flask is None:
        raise ImportError("Flask is required for the visualization dashboard. Install with: pip install flask")

    app = Flask(__name__)
    reader = LogReader(log_dir)

    @app.route("/")
    def index():
        return render_template_string(DASHBOARD_HTML)

    @app.route("/api/experiments")
    def get_experiments():
        return jsonify(reader.list_experiments())

    @app.route("/api/metadata/<experiment>")
    def get_metadata(experiment: str):
        try:
            return jsonify(reader.get_metadata(experiment))
        except Exception as e:
            return jsonify({"error": str(e)}), 404

    @app.route("/api/config/<experiment>")
    def get_config(experiment: str):
        try:
            return jsonify(reader.get_config(experiment))
        except Exception as e:
            return jsonify({"error": str(e)}), 404

    @app.route("/api/scalars/<experiment>")
    def get_scalars(experiment: str):
        try:
            tags = request.args.getlist("tags") or None
            return jsonify(reader.get_scalars(experiment, tags))
        except Exception as e:
            return jsonify({"error": str(e)}), 404

    @app.route("/api/histograms/<experiment>")
    def get_histograms(experiment: str):
        try:
            tags = request.args.getlist("tags") or None
            return jsonify(reader.get_histograms(experiment, tags))
        except Exception as e:
            return jsonify({"error": str(e)}), 404

    @app.route("/api/scalar_tags/<experiment>")
    def get_scalar_tags(experiment: str):
        try:
            return jsonify(reader.get_scalar_tags(experiment))
        except Exception as e:
            return jsonify({"error": str(e)}), 404

    return app


def main():
    """Main entry point for the visualization dashboard."""
    parser = argparse.ArgumentParser(
        description="Mini-RL Training Visualization Dashboard",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Directory containing training logs"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host to bind to"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=6006,
        help="Port to listen on (same as TensorBoard default)"
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Don't open browser automatically"
    )

    args = parser.parse_args()

    # Verify log directory exists
    if not os.path.exists(args.log_dir):
        print(f"Creating log directory: {args.log_dir}")
        os.makedirs(args.log_dir)

    # Create and run app
    app = create_app(args.log_dir)

    url = f"http://{args.host}:{args.port}"
    print(f"\nMini-RL Dashboard")
    print(f"=" * 40)
    print(f"Log directory: {os.path.abspath(args.log_dir)}")
    print(f"Dashboard URL: {url}")
    print(f"=" * 40)
    print("\nPress Ctrl+C to stop\n")

    # Open browser after a short delay
    if not args.no_browser:
        def open_browser():
            time.sleep(1)
            webbrowser.open(url)
        threading.Thread(target=open_browser, daemon=True).start()

    # Run Flask app
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
