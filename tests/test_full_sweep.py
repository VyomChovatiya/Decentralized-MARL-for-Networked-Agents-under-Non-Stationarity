import json

import pytest

from src.experiments.run_full_sweep import (
    ALGORITHMS, TOPOLOGIES, REGIMES, SELECTIONS, build_jobs, completed, source_hash,
)


def specification():
    return dict(topologies=TOPOLOGIES, algorithms=ALGORITHMS, regimes=REGIMES,
                selections=SELECTIONS, agents=[10, 20, 30, 40, 50],
                seeds=[69, 67, 420, 42, 50], episodes=100, max_steps=50,
                shock_step=50, transient_end=85, eval_interval=10)


def test_full_matrix_is_complete_and_unique():
    jobs = list(build_jobs(specification()))
    assert len(jobs) == 63700
    assert len({j['key'] for j in jobs}) == len(jobs)
    assert all(j['config']['max_steps'] == 50 for j in jobs)
    assert all(j['config']['total_episodes'] == 100 for j in jobs)
    assert {j['config']['seed'] for j in jobs} == {69, 67, 420, 42, 50}
    assert all(j['config']['shock_end_step'] == (85 if j['config']['shock_regime'] == 'transient' else None) for j in jobs)


def test_catalogs_and_graph_sizes():
    from src.demo.server import ALGORITHMS as registered_algorithms
    from src.environments.registry import TOPOLOGIES as registered_topologies
    from src.experiments.shock_protocol import VALID_SHOCK_REGIMES
    from src.environments.graphs import generate_topology
    assert set(ALGORITHMS) == set(registered_algorithms)
    assert set(TOPOLOGIES) == set(registered_topologies)
    assert set(REGIMES) == VALID_SHOCK_REGIMES
    for topology in TOPOLOGIES:
        for n in [10, 20, 30, 40, 50]:
            assert len(generate_topology(topology, n, seed=69)) == n


def test_team_ranges_cover_original_order_without_overlap():
    spec = specification()
    full = [job['key'] for job in build_jobs(spec)]
    combined = []
    for first, last in [(1, 37000), (37001, 52000), (52001, 63700)]:
        jobs = list(build_jobs(dict(spec, case_range=[first, last])))
        assert len(jobs) == last - first + 1
        assert all(job['config']['device'] == 'cpu' for job in jobs)
        combined.extend(job['key'] for job in jobs)
    assert combined == full


def test_focused_suite_preserves_seeds_sizes_and_removes_duplicates():
    from src.experiments.run_full_sweep import focused_case
    jobs = [j for j in build_jobs(specification()) if focused_case(j)]
    assert len(jobs) == 7650
    assert {j['config']['seed'] for j in jobs} == {69, 67, 420, 42, 50}
    assert {j['config']['num_agents'] for j in jobs} == {10, 20, 30, 40, 50}
    assert len({j['key'] for j in jobs}) == 7650
    assert {j['config']['shock_regime'] for j in jobs} == set(REGIMES)
    assert all(j['config']['algorithm'] not in {'ippo', 'independent_ppo'}
               for j in jobs if j['config']['shock_regime'] == 'topology_churn')


def test_resume_requires_complete_artifacts_and_matching_provenance(tmp_path):
    job = next(build_jobs(specification()))
    directory = tmp_path / 'runs' / job['key']
    directory.mkdir(parents=True)
    assert not completed(tmp_path, job, 'code')
    record = dict(state='completed', config_hash=job['config_hash'], source_hash='code')
    (directory / 'job.json').write_text(json.dumps(record))
    (directory / 'metrics.json').write_text(json.dumps(dict(returns=[0] * 99)))
    (directory / 'model.pt').touch()
    assert not completed(tmp_path, job, 'code')
    (directory / 'metrics.json').write_text(json.dumps(dict(returns=[0] * 100)))
    assert completed(tmp_path, job, 'code')
    with pytest.raises(ValueError, match='Provenance mismatch'):
        completed(tmp_path, job, 'other-code')


def test_source_digest_detects_edits(tmp_path):
    (tmp_path / 'src').mkdir()
    file = tmp_path / 'src' / 'example.py'
    file.write_text('x = 1\n')
    previous = source_hash(tmp_path)
    file.write_text('x = 2\n')
    assert source_hash(tmp_path) != previous
