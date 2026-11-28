"""
Interactive Demo & Animated Shockwave/Quarantine Visualizer (Capstone Presentation)
Generates:
  1. Animated GIFs showing live network topology, shocked/faulty node status, dynamic
     BayesG/GAT edge pruning & un-quarantining, and synchronized return curves.
  2. Self-contained offline HTML5/Canvas Interactive Shock Explorer for classroom/thesis demos.
"""
import io
import json
import os
from typing import Dict, Any, List, Optional
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from PIL import Image

from src.environments.graphs import compute_quarantine_spectral_metrics


def _compute_layout(G: nx.Graph, topology: str) -> Dict[int, List[float]]:
    top = (topology or "ring").lower()
    if top == "ring":
        raw = nx.circular_layout(G)
    else:
        raw = nx.spring_layout(G, seed=42, k=1.4 / max(1.0, np.sqrt(G.number_of_nodes())))
    # Normalize coordinates cleanly into [0.08, 0.92]
    coords = np.array([raw[i] for i in range(G.number_of_nodes())], dtype=float)
    mins = coords.min(axis=0)
    spans = np.maximum(coords.max(axis=0) - mins, 1e-6)
    normed = 0.1 + 0.8 * (coords - mins) / spans
    return {i: [float(normed[i, 0]), float(normed[i, 1])] for i in range(G.number_of_nodes())}


def _subsample_indices(n_frames: int, max_frames: int, shock_step: Optional[int], shock_end_step: Optional[int]) -> List[int]:
    if n_frames <= max_frames:
        return list(range(n_frames))
    key_indices = {0, n_frames - 1}
    if shock_step is not None and 1 <= shock_step <= n_frames:
        for d in (-3, -1, 0, 1, 2, 4, 8):
            idx = shock_step - 1 + d
            if 0 <= idx < n_frames:
                key_indices.add(idx)
    if shock_end_step is not None and 1 <= shock_end_step <= n_frames:
        for d in (-1, 0, 2, 5, 10):
            idx = shock_end_step - 1 + d
            if 0 <= idx < n_frames:
                key_indices.add(idx)
    uniform = set(np.linspace(0, n_frames - 1, max_frames, dtype=int).tolist())
    combined = sorted(key_indices | uniform)
    # Trim gently if slightly above max_frames while preserving key events
    if len(combined) > max_frames:
        extras = [x for x in combined if x not in key_indices]
        keep_n = max(0, max_frames - len(key_indices))
        sampled_extras = [extras[i] for i in np.linspace(0, len(extras) - 1, keep_n, dtype=int)] if keep_n > 0 and extras else []
        combined = sorted(key_indices | set(sampled_extras))
    return combined


def generate_shockwave_gif(
    metrics: Dict[str, Any],
    save_path: str,
    max_frames: int = 42,
    fps: int = 4,
    title: Optional[str] = None,
) -> str:
    """
    Render an animated GIF visualizing graph topology, shocked nodes, dynamic edge weights,
    and synchronized episodic returns.
    """
    frames_data = metrics.get("trajectory_frames", [])
    if not frames_data:
        raise ValueError("metrics dict must contain 'trajectory_frames' (run with record_trajectory=True).")

    adj = np.array(metrics["adj_matrix"], dtype=np.float64)
    np.fill_diagonal(adj, 0.0)
    G = nx.from_numpy_array(adj)
    N = G.number_of_nodes()
    topology = metrics.get("topology", "ring")
    pos = _compute_layout(G, topology)

    shock_step = metrics.get("shock_step")
    shock_end_step = metrics.get("shock_end_step")
    algo = str(metrics.get("algorithm", "bayesg")).upper()
    regime = str(metrics.get("shock_regime", "sensor_spoofing")).replace("_", " ").title()
    env_name = str(metrics.get("env_name", "consensus"))

    all_eps = [f["episode"] for f in frames_data]
    all_rets = [f["return"] for f in frames_data]
    y_min = min(all_rets) - 2.0
    y_max = max(all_rets) + 2.0

    indices = _subsample_indices(len(frames_data), max_frames, shock_step, shock_end_step)
    pil_frames: List[np.ndarray] = []

    for idx in indices:
        fr = frames_data[idx]
        ep = fr["episode"]
        shocked = set(fr.get("shocked_nodes", []))
        mask = np.array(fr.get("edge_mask", adj), dtype=np.float64)
        spec = compute_quarantine_spectral_metrics(G, mask, list(shocked), threshold=0.5)

        fig, (ax_g, ax_c) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=105)

        # Left panel: Network & Quarantine Status
        node_colors = ["#d62728" if i in shocked else "#2b5c8f" for i in range(N)]
        nx.draw_networkx_nodes(
            G,
            pos,
            ax=ax_g,
            node_color=node_colors,
            node_size=420,
            edgecolors="black",
            linewidths=1.4,
        )
        nx.draw_networkx_labels(
            G, pos, ax=ax_g, font_color="white", font_size=8.5, font_weight="bold"
        )

        for u, v in G.edges():
            w = float(0.5 * (mask[u, v] + mask[v, u]))
            is_shock_edge = (u in shocked) or (v in shocked)
            if is_shock_edge:
                color = "#d62728" if w < 0.45 else "#ff7f0e"
            else:
                color = "#2ca02c" if w >= 0.45 else "#999999"
            style = "dotted" if w < 0.4 else "solid"
            nx.draw_networkx_edges(
                G,
                pos,
                edgelist=[(u, v)],
                ax=ax_g,
                width=max(0.6, w * 4.0),
                alpha=max(0.20, min(0.95, w)),
                edge_color=color,
                style=style,
            )

        status_str = "SHOCK ACTIVE" if fr.get("shock_active") else "HEALTHY / RECOVERED"
        ax_g.set_title(
            f"Ep {ep} | {status_str} | Comm={fr.get('comm_cost', 1.0):.2f} | λ₂(H)={spec['healthy_subgraph_lambda2']:.2f}",
            fontsize=10.5,
            fontweight="bold",
            color="#b22222" if fr.get("shock_active") else "#1b5e20",
        )
        ax_g.set_xlim(0.0, 1.0)
        ax_g.set_ylim(0.0, 1.0)
        ax_g.axis("off")

        # Right panel: Synchronized Return Curve
        ax_c.plot(all_eps[: idx + 1], all_rets[: idx + 1], color="#1f77b4", linewidth=2.2, label="Episode Return")
        ax_c.scatter([ep], [fr["return"]], color="#d62728" if fr.get("shock_active") else "#2ca02c", s=70, zorder=5)
        if shock_step is not None and shock_step > 0:
            if shock_end_step is not None and shock_end_step > shock_step:
                ax_c.axvspan(shock_step, shock_end_step, color="crimson", alpha=0.12, label=f"Shock ({shock_step}-{shock_end_step})")
            else:
                ax_c.axvline(x=shock_step, color="crimson", linestyle="--", linewidth=1.8, label=f"Shock (t_c={shock_step})")
        ax_c.set_xlim(1, max(all_eps))
        ax_c.set_ylim(y_min, y_max)
        ax_c.set_xlabel("Episode")
        ax_c.set_ylabel("Cooperative Return")
        ax_c.set_title(title or f"{algo} — {env_name} ({topology}, {regime})", fontsize=10.5, fontweight="bold")
        ax_c.grid(True, alpha=0.35)
        ax_c.legend(loc="lower left", fontsize=8.5, frameon=True)

        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        pil_frames.append(np.array(Image.open(buf).convert("RGB")))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    imageio.mimsave(save_path, pil_frames, duration=int(1000 / max(1, fps)), loop=0)
    return save_path


def generate_interactive_html(
    scenarios: Dict[str, Dict[str, Any]],
    save_path: str,
) -> str:
    """
    Generate a self-contained offline HTML5 + Canvas interactive shockwave & quarantine explorer.
    `scenarios` maps scenario_key -> {
        "label": str,
        "algorithms": { algo_key: metrics_dict_with_trajectory }
    }
    """
    payload: Dict[str, Any] = {}
    for skey, sdata in scenarios.items():
        algos_out: Dict[str, Any] = {}
        first_m = next(iter(sdata["algorithms"].values()))
        adj = np.array(first_m["adj_matrix"], dtype=float)
        np.fill_diagonal(adj, 0.0)
        G = nx.from_numpy_array(adj)
        pos = _compute_layout(G, first_m.get("topology", "ring"))
        edges = [[int(u), int(v)] for u, v in G.edges()]
        degrees = [int(G.degree(i)) for i in range(G.number_of_nodes())]

        for akey, m in sdata["algorithms"].items():
            frames = m.get("trajectory_frames", [])
            enriched_frames = []
            for fr in frames:
                mask = np.array(fr.get("edge_mask", adj), dtype=float)
                shocked = fr.get("shocked_nodes", [])
                spec = compute_quarantine_spectral_metrics(G, mask, shocked, threshold=0.5)
                edge_weights = [
                    round(float(0.5 * (mask[u, v] + mask[v, u])), 3) for u, v in edges
                ]
                enriched_frames.append(
                    {
                        "episode": fr["episode"],
                        "return": fr["return"],
                        "success": fr.get("success", False),
                        "shock_active": fr.get("shock_active", False),
                        "shocked_nodes": shocked,
                        "node_states": fr.get("node_states", [0.0] * G.number_of_nodes()),
                        "comm_cost": fr.get("comm_cost", 1.0),
                        "edge_weights": edge_weights,
                        "lambda2_healthy": round(spec["healthy_subgraph_lambda2"], 3),
                        "giant_cc": round(spec["giant_healthy_component_ratio"], 3),
                        "shock_suppr": round(spec["shocked_edge_suppression_ratio"], 3),
                        "healthy_ret": round(spec["healthy_edge_retention_ratio"], 3),
                    }
                )
            algos_out[akey] = {
                "label": akey.upper(),
                "mean_return": round(float(m.get("mean_return", 0.0)), 3),
                "post_shock_mean": round(float(m.get("post_shock_mean", 0.0)), 3),
                "instability": round(float(m.get("instability_index", 0.0)), 3),
                "adapt_latency": int(m.get("adaptation_latency", 0)),
                "frames": enriched_frames,
            }

        payload[skey] = {
            "label": sdata["label"],
            "topology": first_m.get("topology", "ring"),
            "env_name": first_m.get("env_name", "consensus"),
            "shock_regime": first_m.get("shock_regime", "sensor_spoofing"),
            "shock_step": first_m.get("shock_step"),
            "shock_end_step": first_m.get("shock_end_step"),
            "num_nodes": G.number_of_nodes(),
            "pos": [pos[i] for i in range(G.number_of_nodes())],
            "edges": edges,
            "degrees": degrees,
            "algorithms": algos_out,
        }

    data_json = json.dumps(payload)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Decentralized Networked MARL — Interactive Shockwave & Quarantine Explorer</title>
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --danger: #ef4444;
      --ok: #22c55e;
      --warn: #f59e0b;
    }}
    * {{ box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }}
    body {{ margin: 0; padding: 18px 24px; background: var(--bg); color: var(--text); }}
    header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; }}
    h1 {{ font-size: 1.3rem; margin: 0; }}
    .sub {{ font-size: 0.86rem; color: var(--muted); margin-top: 3px; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; background: var(--panel); padding: 12px 14px; border-radius: 10px; border: 1px solid var(--border); margin-bottom: 14px; }}
    select, button, input[type=range] {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 0.9rem; }}
    button {{ cursor: pointer; background: #0284c7; border-color: #0284c7; font-weight: 600; }}
    button:hover {{ background: #0369a1; }}
    .grid {{ display: grid; grid-template-columns: 1.1fr 1fr; gap: 14px; }}
    @media (max-width: 960px) {{ .grid {{ grid-template-columns: 1fr; }} }}
    .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }}
    .card h2 {{ font-size: 1rem; margin: 0 0 10px 0; display: flex; justify-content: space-between; align-items: center; }}
    canvas {{ width: 100%; height: auto; background: #0b1220; border-radius: 8px; display: block; }}
    .stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 12px; }}
    .stat {{ background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }}
    .stat .k {{ font-size: 0.74rem; color: var(--muted); text-transform: uppercase; }}
    .stat .v {{ font-size: 1.05rem; font-weight: 700; margin-top: 2px; }}
    .badge {{ padding: 3px 8px; border-radius: 999px; font-size: 0.76rem; font-weight: 700; }}
    .badge-ok {{ background: rgba(34,197,94,0.18); color: #4ade80; }}
    .badge-bad {{ background: rgba(239,68,68,0.2); color: #f87171; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 0.8rem; color: var(--muted); margin-top: 8px; }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Decentralized Networked MARL — Shockwave & Quarantine Explorer</h1>
      <div class="sub">Interactive visualization of adaptive ego-graph pruning, non-stationarity shocks, and spectral connectivity</div>
    </div>
    <div id="scenarioMeta" class="sub"></div>
  </header>

  <div class="controls">
    <label>Scenario:
      <select id="scenarioSel"></select>
    </label>
    <label>Algorithm:
      <select id="algoSel"></select>
    </label>
    <button id="playBtn">Play</button>
    <label>Episode:
      <input id="epSlider" type="range" min="0" max="0" value="0" style="width:210px; vertical-align: middle;" />
      <span id="epLabel" style="font-weight:700; min-width:58px; display:inline-block;">Ep 1</span>
    </label>
    <label>Speed:
      <select id="speedSel">
        <option value="260">1x</option>
        <option value="130" selected>2x</option>
        <option value="65">4x</option>
      </select>
    </label>
  </div>

  <div class="grid">
    <div class="card">
      <h2>
        <span>Communication Graph & Edge Quarantine</span>
        <span id="shockBadge" class="badge badge-ok">HEALTHY</span>
      </h2>
      <canvas id="graphCanvas" width="600" height="420"></canvas>
      <div class="legend">
        <span><i class="dot" style="background:#38bdf8;"></i>Healthy Agent</span>
        <span><i class="dot" style="background:#ef4444;"></i>Shocked Agent</span>
        <span><i class="dot" style="background:#22c55e;"></i>Healthy Link (Z ≥ 0.45)</span>
        <span><i class="dot" style="background:#f87171;"></i>Quarantined Link (Z &lt; 0.45)</span>
      </div>
    </div>

    <div class="card">
      <h2><span>Learning Curve & Spectral Telemetry</span><span id="retLabel" class="sub"></span></h2>
      <canvas id="chartCanvas" width="560" height="300"></canvas>
      <div class="stats">
        <div class="stat"><div class="k">Active Comm</div><div class="v" id="stComm">-</div></div>
        <div class="stat"><div class="k">Healthy λ₂(G_eff)</div><div class="v" id="stLambda">-</div></div>
        <div class="stat"><div class="k">Giant Healthy CC</div><div class="v" id="stCC">-</div></div>
        <div class="stat"><div class="k">Shocked Suppr.</div><div class="v" id="stSuppr">-</div></div>
        <div class="stat"><div class="k">Healthy Kept</div><div class="v" id="stKept">-</div></div>
        <div class="stat"><div class="k">Post-Shock Mean</div><div class="v" id="stPost">-</div></div>
      </div>
    </div>
  </div>

  <script>
    const DATA = {data_json};
    const scenSel = document.getElementById('scenarioSel');
    const algoSel = document.getElementById('algoSel');
    const epSlider = document.getElementById('epSlider');
    const epLabel = document.getElementById('epLabel');
    const playBtn = document.getElementById('playBtn');
    const speedSel = document.getElementById('speedSel');
    const graphCanvas = document.getElementById('graphCanvas');
    const chartCanvas = document.getElementById('chartCanvas');
    const gCtx = graphCanvas.getContext('2d');
    const cCtx = chartCanvas.getContext('2d');

    let timer = null;
    let curIdx = 0;

    function populateScenarios() {{
      scenSel.innerHTML = '';
      for (const [k, s] of Object.entries(DATA)) {{
        const opt = document.createElement('option');
        opt.value = k;
        opt.textContent = s.label;
        scenSel.appendChild(opt);
      }}
      populateAlgos();
    }}

    function populateAlgos() {{
      const s = DATA[scenSel.value];
      const prev = algoSel.value;
      algoSel.innerHTML = '';
      for (const [k, a] of Object.entries(s.algorithms)) {{
        const opt = document.createElement('option');
        opt.value = k;
        opt.textContent = `${{a.label}} (Post-Shock: ${{a.post_shock_mean}})`;
        algoSel.appendChild(opt);
      }}
      if (prev && s.algorithms[prev]) algoSel.value = prev;
      onAlgoChange();
    }}

    function onAlgoChange() {{
      const s = DATA[scenSel.value];
      const a = s.algorithms[algoSel.value];
      epSlider.max = Math.max(0, a.frames.length - 1);
      curIdx = Math.min(curIdx, a.frames.length - 1);
      epSlider.value = curIdx;
      document.getElementById('scenarioMeta').textContent =
        `Env: ${{s.env_name}} | Topology: ${{s.topology}} (N=${{s.num_nodes}}) | Regime: ${{s.shock_regime}}`;
      render();
    }}

    function render() {{
      const s = DATA[scenSel.value];
      const a = s.algorithms[algoSel.value];
      if (!a || a.frames.length === 0) return;
      const fr = a.frames[curIdx];
      const shockedSet = new Set(fr.shocked_nodes || []);

      epLabel.textContent = `Ep ${{fr.episode}}`;
      const badge = document.getElementById('shockBadge');
      badge.textContent = fr.shock_active ? `SHOCK ACTIVE (${{shockedSet.size}} nodes)` : 'HEALTHY / RECOVERED';
      badge.className = 'badge ' + (fr.shock_active ? 'badge-bad' : 'badge-ok');

      document.getElementById('stComm').textContent = (fr.comm_cost * 100).toFixed(1) + '%';
      document.getElementById('stLambda').textContent = fr.lambda2_healthy.toFixed(3);
      document.getElementById('stCC').textContent = (fr.giant_cc * 100).toFixed(0) + '%';
      document.getElementById('stSuppr').textContent = (fr.shock_suppr * 100).toFixed(1) + '%';
      document.getElementById('stKept').textContent = (fr.healthy_ret * 100).toFixed(1) + '%';
      document.getElementById('stPost').textContent = a.post_shock_mean.toFixed(2);
      document.getElementById('retLabel').textContent = `Ep Return: ${{fr.return.toFixed(2)}} | Instability: ${{a.instability}}`;

      // Draw graph
      const W = graphCanvas.width, H = graphCanvas.height;
      gCtx.clearRect(0, 0, W, H);
      for (let eIdx = 0; eIdx < s.edges.length; eIdx++) {{
        const [u, v] = s.edges[eIdx];
        const w = fr.edge_weights[eIdx] ?? 1.0;
        const [x1, y1] = [s.pos[u][0] * W, (1 - s.pos[u][1]) * H];
        const [x2, y2] = [s.pos[v][0] * W, (1 - s.pos[v][1]) * H];
        const isShockEdge = shockedSet.has(u) || shockedSet.has(v);

        gCtx.save();
        gCtx.beginPath();
        if (w < 0.42) gCtx.setLineDash([5, 5]);
        gCtx.lineWidth = Math.max(1.0, w * 5.2);
        if (isShockEdge) {{
          gCtx.strokeStyle = w < 0.45 ? `rgba(239,68,68,${{Math.max(0.28, w + 0.15)}})` : `rgba(245,158,11,${{Math.max(0.35, w)}})`;
        }} else {{
          gCtx.strokeStyle = w >= 0.45 ? `rgba(34,197,94,${{Math.max(0.35, w)}})` : `rgba(148,163,184,0.35)`;
        }}
        gCtx.moveTo(x1, y1);
        gCtx.lineTo(x2, y2);
        gCtx.stroke();

        // Draw weight label near midpoint if sparse enough
        if (s.edges.length <= 36) {{
          gCtx.fillStyle = '#cbd5e1';
          gCtx.font = '10px monospace';
          gCtx.fillText(w.toFixed(2), (x1 + x2) * 0.5 + 3, (y1 + y2) * 0.5 - 3);
        }}
        gCtx.restore();
      }}

      for (let i = 0; i < s.num_nodes; i++) {{
        const [x, y] = [s.pos[i][0] * W, (1 - s.pos[i][1]) * H];
        const isShock = shockedSet.has(i);
        gCtx.beginPath();
        gCtx.arc(x, y, 16, 0, Math.PI * 2);
        gCtx.fillStyle = isShock ? '#ef4444' : '#0284c7';
        gCtx.fill();
        gCtx.lineWidth = isShock ? 3 : 2;
        gCtx.strokeStyle = isShock ? '#fecaca' : '#e2e8f0';
        gCtx.stroke();

        gCtx.fillStyle = '#ffffff';
        gCtx.font = 'bold 12px sans-serif';
        gCtx.textAlign = 'center';
        gCtx.textBaseline = 'middle';
        gCtx.fillText(String(i), x, y);
      }}

      // Draw learning curve chart
      const CW = chartCanvas.width, CH = chartCanvas.height;
      cCtx.clearRect(0, 0, CW, CH);
      const padL = 48, padR = 16, padT = 18, padB = 30;
      const plotW = CW - padL - padR, plotH = CH - padT - padB;
      const rets = a.frames.map(f => f.return);
      const minR = Math.min(...rets) - 2, maxR = Math.max(...rets) + 2;
      const spanR = Math.max(1e-5, maxR - minR);
      const maxEp = a.frames[a.frames.length - 1].episode;

      const mapX = ep => padL + ((ep - 1) / Math.max(1, maxEp - 1)) * plotW;
      const mapY = val => padT + (1 - (val - minR) / spanR) * plotH;

      // Grid lines
      cCtx.strokeStyle = '#1e293b';
      cCtx.lineWidth = 1;
      for (let g = 0; g <= 4; g++) {{
        const yy = padT + (g / 4) * plotH;
        cCtx.beginPath(); cCtx.moveTo(padL, yy); cCtx.lineTo(CW - padR, yy); cCtx.stroke();
        const val = maxR - (g / 4) * spanR;
        cCtx.fillStyle = '#94a3b8'; cCtx.font = '11px monospace'; cCtx.textAlign = 'right';
        cCtx.fillText(val.toFixed(1), padL - 6, yy + 4);
      }}

      // Shock region / line
      if (s.shock_step) {{
        const sx = mapX(s.shock_step);
        if (s.shock_end_step) {{
          const ex = mapX(s.shock_end_step);
          cCtx.fillStyle = 'rgba(239,68,68,0.14)';
          cCtx.fillRect(sx, padT, Math.max(2, ex - sx), plotH);
        }}
        cCtx.save();
        cCtx.setLineDash([5, 5]);
        cCtx.strokeStyle = '#ef4444';
        cCtx.lineWidth = 1.8;
        cCtx.beginPath(); cCtx.moveTo(sx, padT); cCtx.lineTo(sx, padT + plotH); cCtx.stroke();
        cCtx.restore();
      }}

      // Future ghost curve
      cCtx.strokeStyle = 'rgba(148,163,184,0.28)';
      cCtx.lineWidth = 1.4;
      cCtx.beginPath();
      a.frames.forEach((f, idx) => {{
        const xx = mapX(f.episode), yy = mapY(f.return);
        if (idx === 0) cCtx.moveTo(xx, yy); else cCtx.lineTo(xx, yy);
      }});
      cCtx.stroke();

      // Active curve up to curIdx
      cCtx.strokeStyle = '#38bdf8';
      cCtx.lineWidth = 2.6;
      cCtx.beginPath();
      for (let i = 0; i <= curIdx; i++) {{
        const xx = mapX(a.frames[i].episode), yy = mapY(a.frames[i].return);
        if (i === 0) cCtx.moveTo(xx, yy); else cCtx.lineTo(xx, yy);
      }}
      cCtx.stroke();

      const cx = mapX(fr.episode), cy = mapY(fr.return);
      cCtx.beginPath(); cCtx.arc(cx, cy, 5.5, 0, Math.PI * 2);
      cCtx.fillStyle = fr.shock_active ? '#ef4444' : '#22c55e';
      cCtx.fill();
    }}

    function togglePlay() {{
      if (timer) {{
        clearInterval(timer);
        timer = null;
        playBtn.textContent = 'Play';
        return;
      }}
      playBtn.textContent = 'Pause';
      const stepMs = parseInt(speedSel.value, 10);
      timer = setInterval(() => {{
        const frames = DATA[scenSel.value].algorithms[algoSel.value].frames;
        curIdx = (curIdx + 1) % frames.length;
        epSlider.value = curIdx;
        render();
      }}, stepMs);
    }}

    scenSel.addEventListener('change', () => {{ curIdx = 0; populateAlgos(); }});
    algoSel.addEventListener('change', onAlgoChange);
    epSlider.addEventListener('input', () => {{ curIdx = parseInt(epSlider.value, 10); render(); }});
    playBtn.addEventListener('click', togglePlay);
    speedSel.addEventListener('change', () => {{ if (timer) {{ togglePlay(); togglePlay(); }} }});

    populateScenarios();
  </script>
</body>
</html>
"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        f.write(html)
    return save_path
