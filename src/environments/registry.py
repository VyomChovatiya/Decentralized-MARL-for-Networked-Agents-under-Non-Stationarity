"""Environment capabilities shared by configuration validation and the research UI."""

from dataclasses import dataclass, asdict
import math
from typing import Optional
from .cognac_wrapper import COGNAC_AVAILABLE

TOPOLOGIES = (
    "ring",
    "grid",
    "erdos_renyi",
    "scale_free",
    "watts_strogatz",
    "sbm",
    "regular",
)


@dataclass(frozen=True)
class EnvironmentSpec:
    name: str
    observation_dim: Optional[int]
    action_dim: int
    metric: str
    node_state: str
    parameters: tuple = ()
    fixed_topology: Optional[str] = None
    optional_dependency: Optional[str] = "cognac"


SPECS = [
    EnvironmentSpec(
        "consensus",
        3,
        2,
        "agreement_ratio",
        "Signed vote",
        ("sensor_noise_std",),
        optional_dependency=None,
    ),
    EnvironmentSpec(
        "cognac_sysadmin",
        7,
        2,
        "working_ratio",
        "Machine status one-hot",
        (
            "base_arrival_rate",
            "base_fail_rate",
            "dead_rate_multiplier",
            "is_shared_reward",
        ),
    ),
    EnvironmentSpec(
        "cognac_consensus",
        2,
        2,
        "agreement_ratio",
        "Signed binary state",
        ("is_shared_reward",),
    ),
    EnvironmentSpec(
        "cognac_firefighting",
        4,
        2,
        "mean_fire_level",
        "Fire level",
        ("max_fire_level", "is_shared_reward"),
        "path",
    ),
    EnvironmentSpec(
        "cognac_firefighting_grid",
        6,
        4,
        "mean_fire_level",
        "Fire level",
        ("max_fire_level", "is_shared_reward"),
        "grid",
    ),
    EnvironmentSpec(
        "cognac_flow",
        None,
        4,
        "total_stock",
        "Normalized commodity stocks",
        ("n_commodities", "max_capacity", "is_shared_reward"),
    ),
]
REGISTRY = {s.name: s for s in SPECS}


def environment_metadata():
    return [
        dict(
            asdict(s),
            available=s.optional_dependency is None or COGNAC_AVAILABLE,
            topology_choices=(
                [s.fixed_topology] if s.fixed_topology else list(TOPOLOGIES)
            ),
        )
        for s in SPECS
    ]


def validate_environment(name, topology, num_agents, options=None):
    if name not in REGISTRY:
        raise ValueError("Unknown environment")
    s = REGISTRY[name]
    if s.optional_dependency and not COGNAC_AVAILABLE:
        raise ValueError("Install the optional cognac dependency for this environment")
    if s.fixed_topology and topology != s.fixed_topology:
        raise ValueError(f"{name} requires {s.fixed_topology} topology")
    if not s.fixed_topology and topology not in TOPOLOGIES:
        raise ValueError("Unknown topology")
    if not isinstance(num_agents, int) or not 2 <= num_agents <= 100:
        raise ValueError("num_agents must be an integer between 2 and 100")
    if options is not None and not isinstance(options, dict):
        raise ValueError("Environment options must be an object")
    unknown = set(options or {}) - set(s.parameters)
    if unknown:
        raise ValueError(f"Unsupported environment options: {sorted(unknown)}")
    for key, value in (options or {}).items():
        if key == "is_shared_reward":
            if type(value) is not bool:
                raise ValueError("is_shared_reward must be boolean")
        elif key in ("n_commodities", "max_capacity", "max_fire_level"):
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        else:
            if (
                not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{key} must be finite and nonnegative")
            if key in ("base_arrival_rate", "base_fail_rate") and value > 1:
                raise ValueError(f"{key} must be in [0,1]")
    return s
