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
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        :root {
            --bg-primary: #0c0e14;
            --bg-secondary: #12151e;
            --bg-card: #181b27;
            --bg-card-hover: #1e2233;
            --bg-input: #1a1d2b;
            --accent: #6c5ce7;
            --accent-light: #a29bfe;
            --accent-glow: rgba(108, 92, 231, 0.15);
            --accent2: #00cec9;
            --accent2-light: #55efc4;
            --accent3: #fd79a8;
            --accent4: #fdcb6e;
            --text-primary: #e8e8ef;
            --text-secondary: #8b8da3;
            --text-muted: #565874;
            --border: rgba(255, 255, 255, 0.06);
            --border-hover: rgba(255, 255, 255, 0.12);
            --success: #00b894;
            --warning: #fdcb6e;
            --danger: #e17055;
            --glass: rgba(255, 255, 255, 0.03);
            --glass-border: rgba(255, 255, 255, 0.08);
            --shadow-sm: 0 1px 3px rgba(0,0,0,0.3);
            --shadow-md: 0 4px 16px rgba(0,0,0,0.3);
            --shadow-lg: 0 8px 32px rgba(0,0,0,0.4);
            --radius-sm: 6px;
            --radius-md: 10px;
            --radius-lg: 14px;
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            overflow: hidden;
        }

        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: var(--text-muted); border-radius: 3px; }
        ::-webkit-scrollbar-thumb:hover { background: var(--text-secondary); }

        /* ===== HEADER ===== */
        .header {
            background: var(--bg-secondary);
            padding: 0 1.5rem;
            height: 52px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid var(--border);
            position: relative;
            z-index: 100;
        }

        .header::after {
            content: '';
            position: absolute;
            bottom: -1px;
            left: 0;
            right: 0;
            height: 1px;
            background: linear-gradient(90deg, transparent, var(--accent), transparent);
            opacity: 0.3;
        }

        .logo {
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }

        .logo-icon {
            width: 30px;
            height: 30px;
            background: linear-gradient(135deg, var(--accent), var(--accent3));
            border-radius: var(--radius-sm);
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 0.7rem;
            letter-spacing: 0.5px;
            color: #fff;
            box-shadow: 0 2px 12px rgba(108, 92, 231, 0.4);
        }

        .logo-text {
            font-size: 1rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            background: linear-gradient(135deg, var(--text-primary), var(--accent-light));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .header-controls {
            display: flex;
            gap: 1rem;
            align-items: center;
        }

        .header-btn {
            display: flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.35rem 0.7rem;
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
            color: var(--text-secondary);
            font-size: 0.75rem;
            font-family: inherit;
            cursor: pointer;
            transition: all 0.2s;
        }

        .header-btn:hover {
            background: var(--bg-card-hover);
            border-color: var(--border-hover);
            color: var(--text-primary);
        }

        .header-btn.active {
            background: var(--accent-glow);
            border-color: var(--accent);
            color: var(--accent-light);
        }

        .header-btn svg {
            width: 14px;
            height: 14px;
        }

        .pulse-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: var(--success);
            animation: pulse 2s infinite;
        }

        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.4; }
        }

        /* ===== LAYOUT ===== */
        .container {
            display: flex;
            height: calc(100vh - 52px);
        }

        /* ===== SIDEBAR ===== */
        .sidebar {
            width: 260px;
            background: var(--bg-secondary);
            border-right: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            flex-shrink: 0;
            transition: width 0.3s ease;
        }

        .sidebar.collapsed {
            width: 0;
            overflow: hidden;
            border-right: none;
        }

        .sidebar-section {
            padding: 1rem 0.75rem;
        }

        .sidebar-section + .sidebar-section {
            border-top: 1px solid var(--border);
        }

        .sidebar-title {
            font-size: 0.65rem;
            text-transform: uppercase;
            color: var(--text-muted);
            margin-bottom: 0.6rem;
            letter-spacing: 1px;
            font-weight: 600;
            padding: 0 0.4rem;
        }

        .experiment-list {
            list-style: none;
            display: flex;
            flex-direction: column;
            gap: 2px;
        }

        .experiment-item {
            padding: 0.5rem 0.55rem;
            border-radius: var(--radius-sm);
            cursor: pointer;
            transition: all 0.15s;
            display: flex;
            align-items: center;
            gap: 0.5rem;
            border: 1px solid transparent;
        }

        .experiment-item:hover {
            background: var(--glass);
            border-color: var(--border);
        }

        .experiment-item.active {
            background: var(--accent-glow);
            border-color: rgba(108, 92, 231, 0.3);
        }

        .experiment-checkbox {
            appearance: none;
            -webkit-appearance: none;
            width: 16px;
            height: 16px;
            border: 1.5px solid var(--text-muted);
            border-radius: 4px;
            cursor: pointer;
            position: relative;
            transition: all 0.15s;
            flex-shrink: 0;
        }

        .experiment-checkbox:checked {
            background: var(--accent);
            border-color: var(--accent);
        }

        .experiment-checkbox:checked::after {
            content: '';
            position: absolute;
            left: 4px;
            top: 1px;
            width: 5px;
            height: 9px;
            border: solid white;
            border-width: 0 2px 2px 0;
            transform: rotate(45deg);
        }

        .experiment-color-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            flex-shrink: 0;
        }

        .experiment-name {
            flex: 1;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            font-size: 0.8rem;
            font-weight: 500;
        }

        .experiment-meta {
            font-size: 0.65rem;
            color: var(--text-muted);
            font-family: 'JetBrains Mono', monospace;
        }

        /* Metric tags */
        .tags-scroll {
            overflow-y: auto;
            flex: 1;
            min-height: 0;
        }

        .metric-group {
            margin-bottom: 0.6rem;
        }

        .metric-group-header {
            display: flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.3rem 0.4rem;
            font-size: 0.7rem;
            font-weight: 600;
            color: var(--text-secondary);
            cursor: pointer;
            border-radius: 4px;
            transition: background 0.15s;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .metric-group-header:hover {
            background: var(--glass);
        }

        .metric-group-header .arrow {
            font-size: 0.55rem;
            transition: transform 0.2s;
            color: var(--text-muted);
        }

        .metric-group-header.collapsed .arrow {
            transform: rotate(-90deg);
        }

        .metric-group-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
            padding: 0.3rem 0 0 0;
        }

        .metric-group-tags.hidden {
            display: none;
        }

        .tag-item {
            padding: 0.25rem 0.55rem;
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 20px;
            font-size: 0.68rem;
            cursor: pointer;
            transition: all 0.15s;
            color: var(--text-secondary);
            font-weight: 500;
        }

        .tag-item:hover {
            background: var(--bg-card-hover);
            border-color: var(--border-hover);
            color: var(--text-primary);
        }

        .tag-item.active {
            background: var(--accent-glow);
            border-color: var(--accent);
            color: var(--accent-light);
        }

        /* ===== MAIN CONTENT ===== */
        .main-content {
            flex: 1;
            display: flex;
            flex-direction: column;
            overflow: hidden;
            min-width: 0;
        }

        /* Toolbar */
        .toolbar {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.6rem 1.25rem;
            background: var(--bg-secondary);
            border-bottom: 1px solid var(--border);
            flex-shrink: 0;
        }

        .tab-pills {
            display: flex;
            gap: 2px;
            background: var(--bg-card);
            border-radius: var(--radius-sm);
            padding: 2px;
            border: 1px solid var(--border);
        }

        .tab {
            padding: 0.35rem 0.85rem;
            background: transparent;
            border: none;
            color: var(--text-secondary);
            cursor: pointer;
            font-size: 0.78rem;
            font-weight: 500;
            font-family: inherit;
            border-radius: 4px;
            transition: all 0.15s;
            display: flex;
            align-items: center;
            gap: 0.35rem;
        }

        .tab:hover {
            color: var(--text-primary);
        }

        .tab.active {
            color: var(--text-primary);
            background: var(--accent);
            box-shadow: 0 1px 4px rgba(108, 92, 231, 0.4);
        }

        .tab svg {
            width: 14px;
            height: 14px;
        }

        .toolbar-spacer { flex: 1; }

        .toolbar-group {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            padding: 0.3rem 0.7rem;
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
        }

        .toolbar-group label {
            font-size: 0.72rem;
            color: var(--text-muted);
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .toolbar-group input[type="range"] {
            width: 100px;
            height: 4px;
            -webkit-appearance: none;
            appearance: none;
            background: var(--bg-primary);
            border-radius: 2px;
            outline: none;
        }

        .toolbar-group input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 14px;
            height: 14px;
            background: var(--accent);
            border-radius: 50%;
            cursor: pointer;
            box-shadow: 0 0 6px rgba(108, 92, 231, 0.5);
        }

        .smoothing-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            color: var(--accent-light);
            min-width: 28px;
            text-align: right;
        }

        /* Content area */
        .content-scroll {
            flex: 1;
            overflow-y: auto;
            padding: 1rem 1.25rem;
        }

        /* ===== SUMMARY CARDS ===== */
        .summary-strip {
            display: flex;
            gap: 0.6rem;
            margin-bottom: 1rem;
            overflow-x: auto;
            padding-bottom: 4px;
        }

        .summary-card {
            flex: 0 0 auto;
            min-width: 150px;
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: var(--radius-md);
            padding: 0.7rem 0.9rem;
            display: flex;
            flex-direction: column;
            gap: 0.3rem;
            transition: all 0.2s;
        }

        .summary-card:hover {
            border-color: var(--border-hover);
            background: var(--bg-card-hover);
            transform: translateY(-1px);
            box-shadow: var(--shadow-sm);
        }

        .summary-label {
            font-size: 0.65rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: var(--text-muted);
            font-weight: 600;
        }

        .summary-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.15rem;
            font-weight: 600;
        }

        .summary-change {
            font-size: 0.65rem;
            font-family: 'JetBrains Mono', monospace;
        }

        .summary-change.positive { color: var(--success); }
        .summary-change.negative { color: var(--danger); }
        .summary-change.neutral { color: var(--text-muted); }

        .summary-sparkline {
            height: 24px;
            margin-top: 2px;
        }

        /* ===== CHART GRID ===== */
        .charts-container {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
            gap: 0.75rem;
        }

        .chart-card {
            background: var(--bg-card);
            border-radius: var(--radius-md);
            border: 1px solid var(--border);
            overflow: hidden;
            transition: all 0.2s;
        }

        .chart-card:hover {
            border-color: var(--border-hover);
            box-shadow: var(--shadow-sm);
        }

        .chart-header {
            padding: 0.65rem 0.85rem 0.4rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .chart-title {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--text-primary);
            letter-spacing: -0.01em;
        }

        .chart-actions {
            display: flex;
            gap: 2px;
            opacity: 0;
            transition: opacity 0.15s;
        }

        .chart-card:hover .chart-actions {
            opacity: 1;
        }

        .chart-action-btn {
            padding: 0.2rem 0.4rem;
            background: transparent;
            border: none;
            color: var(--text-muted);
            cursor: pointer;
            border-radius: 4px;
            font-size: 0.68rem;
            font-family: inherit;
            transition: all 0.15s;
        }

        .chart-action-btn:hover {
            background: var(--glass);
            color: var(--text-primary);
        }

        .chart {
            height: 260px;
            padding: 0 0.5rem 0.25rem;
        }

        /* ===== CONFIG PANEL ===== */
        .config-panel {
            display: flex;
            flex-direction: column;
            gap: 1rem;
        }

        .config-card {
            background: var(--bg-card);
            border-radius: var(--radius-md);
            border: 1px solid var(--border);
            overflow: hidden;
        }

        .config-card-header {
            padding: 0.65rem 0.85rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
            background: var(--glass);
            border-bottom: 1px solid var(--border);
        }

        .config-card-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
        }

        .config-card-name {
            font-size: 0.82rem;
            font-weight: 600;
        }

        .config-table {
            width: 100%;
            border-collapse: collapse;
        }

        .config-table tr {
            border-bottom: 1px solid var(--border);
            transition: background 0.1s;
        }

        .config-table tr:last-child {
            border-bottom: none;
        }

        .config-table tr:hover {
            background: var(--glass);
        }

        .config-table td {
            padding: 0.45rem 0.85rem;
            font-size: 0.78rem;
        }

        .config-table td:first-child {
            color: var(--text-secondary);
            font-weight: 500;
            width: 40%;
        }

        .config-table td:last-child {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            color: var(--accent-light);
        }

        /* ===== HISTOGRAM VIEW ===== */
        .histogram-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 0.75rem;
        }

        /* ===== EMPTY STATES ===== */
        .empty-state {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 350px;
            color: var(--text-muted);
            gap: 1rem;
        }

        .empty-icon {
            width: 64px;
            height: 64px;
            border-radius: 50%;
            background: var(--bg-card);
            border: 1px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .empty-icon svg {
            width: 28px;
            height: 28px;
            opacity: 0.4;
        }

        .empty-state p {
            font-size: 0.85rem;
            font-weight: 500;
        }

        .empty-state .empty-hint {
            font-size: 0.72rem;
            color: var(--text-muted);
            max-width: 280px;
            text-align: center;
            line-height: 1.5;
        }

        /* ===== LOADING ===== */
        .loading-spinner {
            width: 28px;
            height: 28px;
            border: 2px solid var(--border);
            border-top-color: var(--accent);
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }

        /* ===== RESPONSIVE ===== */
        @media (max-width: 900px) {
            .sidebar { width: 220px; }
            .charts-container { grid-template-columns: 1fr; }
            .summary-strip { flex-wrap: wrap; }
        }

        @media (max-width: 600px) {
            .container { flex-direction: column; }
            .sidebar {
                width: 100%;
                border-right: none;
                border-bottom: 1px solid var(--border);
                max-height: 200px;
            }
        }

        /* ===== ANIMATIONS ===== */
        .fade-in {
            animation: fadeIn 0.3s ease;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .tab-content {
            animation: fadeIn 0.2s ease;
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
            <button class="header-btn" id="toggleSidebar" title="Toggle sidebar">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12h18M3 6h18M3 18h18"/></svg>
            </button>
            <button class="header-btn active" id="autoRefreshBtn">
                <span class="pulse-dot"></span>
                Live
            </button>
        </div>
    </header>

    <div class="container">
        <aside class="sidebar" id="sidebar">
            <div class="sidebar-section">
                <div class="sidebar-title">Experiments</div>
                <ul class="experiment-list" id="experimentList">
                    <li style="padding: 1rem; color: var(--text-muted); font-size: 0.8rem;">Loading...</li>
                </ul>
            </div>

            <div class="sidebar-section tags-scroll" id="tagsSection" style="display: none;">
                <div class="sidebar-title">Metrics</div>
                <div id="tagList"></div>
            </div>
        </aside>

        <main class="main-content">
            <div class="toolbar">
                <div class="tab-pills">
                    <button class="tab active" data-tab="scalars">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
                        Scalars
                    </button>
                    <button class="tab" data-tab="histograms">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="12" width="4" height="9"/><rect x="10" y="7" width="4" height="14"/><rect x="17" y="3" width="4" height="18"/></svg>
                        Histograms
                    </button>
                    <button class="tab" data-tab="config">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><path d="M12 1v6m0 6v6m-7-3.5l5.2-3m1.6-.9L17 3.5m5 8.5h-6m-6 0H4m13.5-7L12 8.5m-1.6.9L5 12.5"/></svg>
                        Config
                    </button>
                </div>
                <div class="toolbar-spacer"></div>
                <div class="toolbar-group" id="smoothingGroup">
                    <label>Smoothing</label>
                    <input type="range" id="smoothingSlider" min="0" max="0.99" step="0.01" value="0.6">
                    <span class="smoothing-val" id="smoothingValue">0.60</span>
                </div>
            </div>

            <div class="content-scroll">
                <div id="scalarsTab" class="tab-content">
                    <div id="summaryStrip" class="summary-strip" style="display: none;"></div>
                    <div class="charts-container" id="scalarCharts">
                        <div class="empty-state" style="grid-column: 1/-1;">
                            <div class="empty-icon">
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
                            </div>
                            <p>No experiments selected</p>
                            <span class="empty-hint">Select one or more experiments from the sidebar to visualize training metrics.</span>
                        </div>
                    </div>
                </div>

                <div id="histogramsTab" class="tab-content" style="display: none;">
                    <div class="histogram-grid" id="histogramCharts">
                        <div class="empty-state" style="grid-column: 1/-1;">
                            <div class="empty-icon">
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="12" width="4" height="9"/><rect x="10" y="7" width="4" height="14"/><rect x="17" y="3" width="4" height="18"/></svg>
                            </div>
                            <p>No histogram data</p>
                            <span class="empty-hint">Enable --log-gradients or --log-weights during training to see parameter distribution histograms.</span>
                        </div>
                    </div>
                </div>

                <div id="configTab" class="tab-content" style="display: none;">
                    <div class="config-panel" id="configPanel">
                        <div class="empty-state">
                            <div class="empty-icon">
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="3"/><path d="M12 1v6m0 6v6m-7-3.5l5.2-3m1.6-.9L17 3.5m5 8.5h-6m-6 0H4m13.5-7L12 8.5m-1.6.9L5 12.5"/></svg>
                            </div>
                            <p>No experiment selected</p>
                            <span class="empty-hint">Select an experiment to view its hyperparameters and training configuration.</span>
                        </div>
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
        let autoRefresh = true;
        let cachedScalarData = {};

        // Color palette
        const colors = [
            '#6c5ce7', '#00cec9', '#fd79a8', '#fdcb6e', '#e17055',
            '#55efc4', '#a29bfe', '#fab1a0', '#74b9ff', '#ffeaa7'
        ];

        const colorRGBA = [
            [108,92,231], [0,206,201], [253,121,168], [253,203,110], [225,112,85],
            [85,239,196], [162,155,254], [250,177,160], [116,185,255], [255,234,167]
        ];

        // Plotly layout
        const layoutDefaults = {
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: { color: '#8b8da3', family: 'Inter, sans-serif', size: 11 },
            margin: { t: 10, r: 16, b: 36, l: 48 },
            xaxis: {
                gridcolor: 'rgba(255,255,255,0.04)',
                zerolinecolor: 'rgba(255,255,255,0.06)',
                title: { text: 'Step', font: { size: 10, color: '#565874' } },
                tickfont: { size: 10 }
            },
            yaxis: {
                gridcolor: 'rgba(255,255,255,0.04)',
                zerolinecolor: 'rgba(255,255,255,0.06)',
                tickfont: { size: 10 }
            },
            legend: {
                orientation: 'h',
                y: 1.12,
                x: 0,
                bgcolor: 'rgba(0,0,0,0)',
                font: { size: 10 }
            },
            hovermode: 'x unified',
            hoverlabel: {
                bgcolor: '#1e2233',
                bordercolor: 'rgba(255,255,255,0.1)',
                font: { family: 'JetBrains Mono, monospace', size: 11, color: '#e8e8ef' }
            }
        };

        const plotConfig = {
            responsive: true,
            displayModeBar: false
        };

        function smoothData(data, factor) {
            if (factor === 0 || data.length === 0) return data;
            const smoothed = [data[0]];
            for (let i = 1; i < data.length; i++) {
                smoothed.push(factor * smoothed[i-1] + (1 - factor) * data[i]);
            }
            return smoothed;
        }

        function formatNumber(n) {
            if (n === undefined || n === null) return '--';
            const abs = Math.abs(n);
            if (abs === 0) return '0';
            if (abs >= 1000) return n.toFixed(0);
            if (abs >= 1) return n.toFixed(3);
            if (abs >= 0.001) return n.toFixed(4);
            return n.toExponential(2);
        }

        // Fetch experiments
        async function fetchExperiments() {
            try {
                const response = await fetch('/api/experiments');
                experiments = await response.json();
                renderExperimentList();
            } catch (error) {
                console.error('Error fetching experiments:', error);
            }
        }

        function renderExperimentList() {
            const list = document.getElementById('experimentList');
            if (experiments.length === 0) {
                list.innerHTML = '<li style="padding: 1.5rem; color: var(--text-muted); font-size: 0.8rem; text-align: center;">No experiments found</li>';
                return;
            }

            list.innerHTML = experiments.map((exp, i) => `
                <li class="experiment-item ${selectedExperiments.has(exp) ? 'active' : ''}"
                    data-experiment="${exp}">
                    <input type="checkbox" class="experiment-checkbox"
                           ${selectedExperiments.has(exp) ? 'checked' : ''}
                           onchange="toggleExperiment('${exp}')">
                    <span class="experiment-color-dot" style="background: ${colors[i % colors.length]};"></span>
                    <span class="experiment-name">${exp}</span>
                </li>
            `).join('');

            list.querySelectorAll('.experiment-item').forEach(item => {
                item.addEventListener('click', (e) => {
                    if (e.target.type !== 'checkbox') {
                        toggleExperiment(item.dataset.experiment);
                    }
                });
            });
        }

        function toggleExperiment(exp) {
            if (selectedExperiments.has(exp)) {
                selectedExperiments.delete(exp);
            } else {
                selectedExperiments.add(exp);
            }
            renderExperimentList();
            loadData();
        }

        async function loadData() {
            if (selectedExperiments.size === 0) {
                document.getElementById('summaryStrip').style.display = 'none';
                document.getElementById('scalarCharts').innerHTML = `
                    <div class="empty-state" style="grid-column: 1/-1;">
                        <div class="empty-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg></div>
                        <p>No experiments selected</p>
                        <span class="empty-hint">Select one or more experiments from the sidebar to visualize training metrics.</span>
                    </div>`;
                document.getElementById('histogramCharts').innerHTML = `
                    <div class="empty-state" style="grid-column: 1/-1;">
                        <div class="empty-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="12" width="4" height="9"/><rect x="10" y="7" width="4" height="14"/><rect x="17" y="3" width="4" height="18"/></svg></div>
                        <p>No histogram data</p>
                        <span class="empty-hint">Enable --log-gradients or --log-weights during training.</span>
                    </div>`;
                document.getElementById('configPanel').innerHTML = `
                    <div class="empty-state">
                        <div class="empty-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="3"/><path d="M12 1v6m0 6v6"/></svg></div>
                        <p>No experiment selected</p>
                        <span class="empty-hint">Select an experiment to view configuration.</span>
                    </div>`;
                document.getElementById('tagsSection').style.display = 'none';
                return;
            }

            const scalarData = {};
            const configData = {};
            const histogramData = {};
            const allTags = new Set();

            for (const exp of selectedExperiments) {
                try {
                    const [scalarResp, configResp, histResp] = await Promise.all([
                        fetch(`/api/scalars/${exp}`),
                        fetch(`/api/config/${exp}`),
                        fetch(`/api/histograms/${exp}`)
                    ]);
                    scalarData[exp] = await scalarResp.json();
                    configData[exp] = await configResp.json();
                    histogramData[exp] = await histResp.json();
                    Object.keys(scalarData[exp]).forEach(tag => allTags.add(tag));
                } catch (error) {
                    console.error(`Error loading ${exp}:`, error);
                }
            }

            cachedScalarData = scalarData;
            renderTags(allTags);
            renderSummary(scalarData);
            renderScalars(scalarData);
            renderConfig(configData);
            renderHistograms(histogramData);
        }

        function renderTags(tags) {
            const section = document.getElementById('tagsSection');
            const list = document.getElementById('tagList');

            if (tags.size === 0) {
                section.style.display = 'none';
                return;
            }
            section.style.display = 'block';

            const groups = {};
            for (const tag of tags) {
                const parts = tag.split('/');
                const prefix = parts.length > 1 ? parts[0] : 'other';
                if (!groups[prefix]) groups[prefix] = [];
                groups[prefix].push(tag);
            }

            list.innerHTML = Object.entries(groups).map(([prefix, tags]) => `
                <div class="metric-group">
                    <div class="metric-group-header" onclick="this.classList.toggle('collapsed'); this.nextElementSibling.classList.toggle('hidden');">
                        <span class="arrow">&#9660;</span>
                        ${prefix}
                        <span style="color: var(--text-muted); font-weight: 400; font-size: 0.6rem;">(${tags.length})</span>
                    </div>
                    <div class="metric-group-tags">
                        ${tags.map(tag => {
                            const shortName = tag.split('/').pop();
                            return `<span class="tag-item" data-tag="${tag}" onclick="scrollToChart('${tag}')">${shortName}</span>`;
                        }).join('')}
                    </div>
                </div>
            `).join('');
        }

        function scrollToChart(tag) {
            const chartId = `chart-${tag.replace(/\\//g, '-')}`;
            const el = document.getElementById(chartId);
            if (el) {
                el.scrollIntoView({ behavior: 'smooth', block: 'center' });
                el.parentElement.style.borderColor = 'var(--accent)';
                setTimeout(() => { el.parentElement.style.borderColor = ''; }, 1500);
            }
        }

        function renderSummary(data) {
            const strip = document.getElementById('summaryStrip');
            const expList = Array.from(selectedExperiments);

            const keyMetrics = ['train/loss', 'train/accuracy', 'train/reward_mean', 'train/gradient_norm', 'train/lr'];
            const displayNames = { 'train/loss': 'Loss', 'train/accuracy': 'Accuracy', 'train/reward_mean': 'Reward', 'train/gradient_norm': 'Grad Norm', 'train/lr': 'Learning Rate' };
            const metricColors = { 'train/loss': '#fd79a8', 'train/accuracy': '#00cec9', 'train/reward_mean': '#fdcb6e', 'train/gradient_norm': '#e17055', 'train/lr': '#a29bfe' };

            const cards = [];
            for (const metric of keyMetrics) {
                for (const exp of expList) {
                    if (data[exp] && data[exp][metric]) {
                        const values = data[exp][metric];
                        if (values.length === 0) continue;
                        const latest = values[values.length - 1].value;
                        const first = values[0].value;
                        const change = latest - first;
                        const changeSign = change > 0 ? '+' : '';
                        const changeClass = metric.includes('loss') ? (change < 0 ? 'positive' : 'negative') : (change > 0 ? 'positive' : change < 0 ? 'negative' : 'neutral');

                        const sparkVals = values.map(v => v.value);
                        const label = expList.length > 1 ? `${displayNames[metric] || metric} (${exp})` : (displayNames[metric] || metric);

                        cards.push(`
                            <div class="summary-card fade-in">
                                <span class="summary-label">${label}</span>
                                <span class="summary-value" style="color: ${metricColors[metric] || 'var(--text-primary)'};">${formatNumber(latest)}</span>
                                <span class="summary-change ${changeClass}">${changeSign}${formatNumber(change)} from start</span>
                            </div>
                        `);
                    }
                }
            }

            if (cards.length > 0) {
                strip.style.display = 'flex';
                strip.innerHTML = cards.join('');
            } else {
                strip.style.display = 'none';
            }
        }

        function renderScalars(data) {
            const container = document.getElementById('scalarCharts');
            const tagData = {};
            const expList = Array.from(selectedExperiments);

            for (const [exp, scalars] of Object.entries(data)) {
                for (const [tag, values] of Object.entries(scalars)) {
                    if (!tagData[tag]) tagData[tag] = {};
                    tagData[tag][exp] = values;
                }
            }

            if (Object.keys(tagData).length === 0) {
                container.innerHTML = '<div class="empty-state" style="grid-column:1/-1;"><p>No scalar data available</p></div>';
                return;
            }

            container.innerHTML = Object.keys(tagData).map(tag => {
                const chartId = tag.replace(/\\//g, '-');
                return `
                <div class="chart-card fade-in">
                    <div class="chart-header">
                        <span class="chart-title">${tag}</span>
                        <div class="chart-actions">
                            <button class="chart-action-btn" onclick="downloadChart('chart-${chartId}')" title="Download PNG">PNG</button>
                        </div>
                    </div>
                    <div class="chart" id="chart-${chartId}"></div>
                </div>`;
            }).join('');

            for (const [tag, expData] of Object.entries(tagData)) {
                const traces = [];
                let colorIdx = 0;

                for (const exp of expList) {
                    if (expData[exp]) {
                        const values = expData[exp];
                        const steps = values.map(v => v.step);
                        const rawValues = values.map(v => v.value);
                        const smoothedValues = smoothData(rawValues, smoothing);
                        const ci = experiments.indexOf(exp) % colors.length;
                        const rgb = colorRGBA[ci];

                        // Gradient fill under smoothed line
                        traces.push({
                            x: steps,
                            y: smoothedValues,
                            name: exp,
                            type: 'scatter',
                            mode: 'lines',
                            line: { color: colors[ci], width: 2.5, shape: 'spline' },
                            fill: 'tozeroy',
                            fillcolor: `rgba(${rgb[0]},${rgb[1]},${rgb[2]},0.06)`,
                            hovertemplate: '%{y:.4f}<extra></extra>'
                        });

                        if (smoothing > 0) {
                            traces.push({
                                x: steps,
                                y: rawValues,
                                name: `${exp} (raw)`,
                                type: 'scatter',
                                mode: 'markers',
                                marker: { color: `rgba(${rgb[0]},${rgb[1]},${rgb[2]},0.25)`, size: 3 },
                                showlegend: false,
                                hoverinfo: 'skip'
                            });
                        }
                        colorIdx++;
                    }
                }

                const chartId = `chart-${tag.replace(/\\//g, '-')}`;
                Plotly.newPlot(chartId, traces, {
                    ...layoutDefaults
                }, plotConfig);
            }
        }

        function renderHistograms(data) {
            const container = document.getElementById('histogramCharts');
            const allTags = new Set();
            for (const [exp, histograms] of Object.entries(data)) {
                Object.keys(histograms).forEach(tag => allTags.add(tag));
            }

            if (allTags.size === 0) {
                container.innerHTML = `
                    <div class="empty-state" style="grid-column: 1/-1;">
                        <div class="empty-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="12" width="4" height="9"/><rect x="10" y="7" width="4" height="14"/><rect x="17" y="3" width="4" height="18"/></svg></div>
                        <p>No histogram data available</p>
                        <span class="empty-hint">Enable --log-gradients or --log-weights during training to see parameter distribution histograms.</span>
                    </div>`;
                return;
            }

            container.innerHTML = Array.from(allTags).map(tag => `
                <div class="chart-card fade-in">
                    <div class="chart-header">
                        <span class="chart-title">${tag}</span>
                    </div>
                    <div class="chart" id="hist-${tag.replace(/\\//g, '-')}"></div>
                </div>
            `).join('');

            for (const tag of allTags) {
                const traces = [];
                let colorIdx = 0;
                for (const [exp, histograms] of Object.entries(data)) {
                    if (histograms[tag] && histograms[tag].length > 0) {
                        const latest = histograms[tag][histograms[tag].length - 1];
                        const ci = experiments.indexOf(exp) % colors.length;
                        const rgb = colorRGBA[ci];
                        traces.push({
                            x: latest.bin_edges.slice(0, -1),
                            y: latest.histogram,
                            name: `${exp} (step ${latest.step})`,
                            type: 'bar',
                            marker: {
                                color: `rgba(${rgb[0]},${rgb[1]},${rgb[2]},0.6)`,
                                line: { color: colors[ci], width: 1 }
                            }
                        });
                        colorIdx++;
                    }
                }

                Plotly.newPlot(`hist-${tag.replace(/\\//g, '-')}`, traces, {
                    ...layoutDefaults,
                    barmode: 'overlay',
                    bargap: 0.05,
                    xaxis: { ...layoutDefaults.xaxis, title: { text: 'Value', font: { size: 10, color: '#565874' } } },
                    yaxis: { ...layoutDefaults.yaxis, title: { text: 'Count', font: { size: 10, color: '#565874' } } }
                }, plotConfig);
            }
        }

        function renderConfig(data) {
            const panel = document.getElementById('configPanel');
            const expList = Array.from(selectedExperiments);

            if (expList.length === 0) {
                panel.innerHTML = '<div class="empty-state"><p>No experiment selected</p></div>';
                return;
            }

            panel.innerHTML = expList.map((exp, i) => {
                const config = data[exp] || {};
                const ci = experiments.indexOf(exp) % colors.length;
                const rows = Object.entries(config).map(([key, value]) =>
                    `<tr><td>${key}</td><td>${JSON.stringify(value)}</td></tr>`
                ).join('');

                return `
                    <div class="config-card fade-in">
                        <div class="config-card-header">
                            <span class="config-card-dot" style="background: ${colors[ci]};"></span>
                            <span class="config-card-name">${exp}</span>
                        </div>
                        <table class="config-table">${rows}</table>
                    </div>
                `;
            }).join('');
        }

        function downloadChart(chartId) {
            Plotly.downloadImage(chartId, { format: 'png', width: 1200, height: 600, filename: chartId });
        }

        // Tab switching
        document.querySelectorAll('.tab').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                currentTab = tab.dataset.tab;
                document.querySelectorAll('.tab-content').forEach(c => c.style.display = 'none');
                document.getElementById(`${currentTab}Tab`).style.display = 'block';

                const sg = document.getElementById('smoothingGroup');
                sg.style.display = currentTab === 'scalars' ? 'flex' : 'none';
            });
        });

        // Smoothing
        document.getElementById('smoothingSlider').addEventListener('input', (e) => {
            smoothing = parseFloat(e.target.value);
            document.getElementById('smoothingValue').textContent = smoothing.toFixed(2);
            if (Object.keys(cachedScalarData).length > 0) {
                renderScalars(cachedScalarData);
                renderSummary(cachedScalarData);
            }
        });

        // Auto-refresh
        document.getElementById('autoRefreshBtn').addEventListener('click', () => {
            autoRefresh = !autoRefresh;
            const btn = document.getElementById('autoRefreshBtn');
            if (autoRefresh) {
                btn.classList.add('active');
                btn.innerHTML = '<span class="pulse-dot"></span> Live';
                refreshInterval = setInterval(refreshData, 5000);
            } else {
                btn.classList.remove('active');
                btn.innerHTML = 'Paused';
                clearInterval(refreshInterval);
            }
        });

        // Sidebar toggle
        document.getElementById('toggleSidebar').addEventListener('click', () => {
            document.getElementById('sidebar').classList.toggle('collapsed');
            setTimeout(() => window.dispatchEvent(new Event('resize')), 350);
        });

        function refreshData() {
            fetchExperiments();
            if (selectedExperiments.size > 0) loadData();
        }

        // Init
        fetchExperiments();
        refreshInterval = setInterval(refreshData, 5000);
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
