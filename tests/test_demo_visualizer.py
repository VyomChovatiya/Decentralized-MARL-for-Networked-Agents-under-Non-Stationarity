"""
Smoke Tests for Animated Shockwave GIF and Interactive HTML Demo Visualizer.
"""
import os
from src.experiments.run_experiment import run_single_experiment
from src.evaluation.visualize_demo import generate_shockwave_gif, generate_interactive_html


def test_gif_and_html_generation(tmp_path):
    res_net = run_single_experiment(
        topology="ring",
        num_agents=6,
        algorithm="networked_ppo",
        k_hops=1,
        hidden_dim=16,
        max_steps=8,
        total_episodes=6,
        shock_step=3,
        shock_regime="sensor_spoofing",
        seed=42,
        device="cpu",
        verbose=False,
        record_trajectory=True,
    )
    res_bg = run_single_experiment(
        topology="ring",
        num_agents=6,
        algorithm="bayesg_temporal",
        k_hops=1,
        hidden_dim=16,
        max_steps=8,
        total_episodes=6,
        shock_step=3,
        shock_regime="sensor_spoofing",
        seed=42,
        device="cpu",
        verbose=False,
        record_trajectory=True,
    )

    gif_path = str(tmp_path / "demo.gif")
    generate_shockwave_gif(res_bg, gif_path, max_frames=6, fps=2)
    assert os.path.exists(gif_path) and os.path.getsize(gif_path) > 1000

    html_path = str(tmp_path / "explorer.html")
    generate_interactive_html(
        {
            "ring_spoof": {
                "label": "Ring Spoofing",
                "algorithms": {"networked_ppo": res_net, "bayesg_temporal": res_bg},
            }
        },
        html_path,
    )
    assert os.path.exists(html_path)
    with open(html_path, "r") as f:
        html_text = f.read()
    assert "DATA =" in html_text
    assert "bayesg_temporal" in html_text
""" """ """ """ """ """ """ """ """ """ """  """ """ """ """ """ """ """ """ """ """ """
