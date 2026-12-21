"""Integrated pedestrian project with derivative reserves and saved speed replay."""

from __future__ import annotations

import json
import math
from importlib.resources import files
from pathlib import Path

import yaml

from thesisim.core.config import load_config
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.pedestrian.controls import (
    ControlConfig,
    ControlEvent,
    default_controls,
    schedule_controls,
)
from thesisim.pedestrian.device import DeviceProject, load_device_project, schedule_device
from thesisim.pedestrian.doors import DoorConfig
from thesisim.pedestrian.forward import ForwardConfig, default_forward, schedule_forward
from thesisim.pedestrian.gait import GaitConfig, GaitProject, plan_gait_motion
from thesisim.pedestrian.motion import MotionConfig
from thesisim.pedestrian.route import RouteConfig, Waypoint
from thesisim.pedestrian.trajectory import TrajectoryPlan, schedule_trajectory
from thesisim.world.composition import World


class PedestrianProject(DeviceProject):
    """Integrated headless pedestrian project; sensors/inference remain later stages."""

    forward: ForwardConfig
    controls: ControlConfig


def load_pedestrian_project(path: Path | None = None) -> PedestrianProject:
    """Load explicit YAML or compose the full seated tour with gait and control defaults."""
    if path is not None:
        return load_config(path, PedestrianProject)
    base = load_device_project()
    timings = yaml.safe_load(
        files("thesisim.presets").joinpath("tour_timing.yaml").read_text("utf-8")
    )
    initial = PhysicalParameter.model_validate_json(json.dumps(timings["initial_dwell"]))
    visit = PhysicalParameter.model_validate_json(json.dumps(timings["visit_dwell"]))
    route = RouteConfig(
        waypoints=tuple(
            Waypoint(**{**waypoint.model_dump(), "dwell": initial if i == 0 else visit})
            if waypoint.dwell is not None and waypoint.dwell.value > 0
            else waypoint
            for i, waypoint in enumerate(base.route.waypoints)
        )
    )
    return PedestrianProject(
        **{**base.model_dump(), "route": route},
        forward=default_forward(),
        controls=default_controls(),
    )


def append_speed_control(project: PedestrianProject, event: ControlEvent) -> PedestrianProject:
    """Return a new saved config with a strictly later command; never edit prior controls.

    Replanning this config preserves the previous trajectory through event.time.
    Horizon/speed compatibility is checked by plan_pedestrian before execution.
    """
    if project.controls.events and event.time.value <= project.controls.events[-1].time.value:
        raise ConfigError("Append a speed event after the last saved command")
    controls = ControlConfig(
        **{**project.controls.model_dump(), "events": (*project.controls.events, event)}
    )
    return PedestrianProject(**{**project.model_dump(), "controls": controls})


def _derived(parameter: PhysicalParameter, value: float) -> PhysicalParameter:
    if not math.isfinite(value) or value <= 0:
        raise ConfigError("Derived control safety reserve is not representable")
    return PhysicalParameter(
        value=value,
        unit=parameter.unit,
        provenance=Provenance(
            kind="declared_assumption",
            reference=None,
            verified=False,
            note="Derived control/gait safety reserve from the saved user bounds; not a measurement.",
        ),
    )


def plan_pedestrian(world: World, project: PedestrianProject) -> TrajectoryPlan:
    """Reserve speed/acceleration/turn bounds prospectively, then compose gait and replay.

    The source schedule depends on user limits, never future controls. Source
    acceleration receives half the available budget; the other half bounds
    clock-ramp acceleration. Curvature/door/yaw/vertical limits are scaled for
    the maximum admissible clock rate. No historical prefix is recomputed with
    different safety reserves when a control is appended.
    """
    motion, gait = project.motion, project.gait
    nominal = motion.nominal_speed.value
    minimum, maximum = motion.minimum_speed.value, motion.maximum_speed.value
    epsilon = (
        min(project.forward.speed_fraction.value, maximum / nominal - 1, 1 - minimum / nominal)
        if project.forward.enabled and project.forward.displacement.value > 0
        else 0.0
    )
    effective_minimum = minimum / (1 - epsilon)
    effective_maximum = maximum / (1 + epsilon)
    max_rate = max(1.0, effective_maximum / nominal)
    derived_motion = MotionConfig(
        **{
            **motion.model_dump(),
            "minimum_speed": _derived(motion.minimum_speed, minimum / max_rate),
            "maximum_speed": _derived(motion.maximum_speed, maximum / max_rate),
            "acceleration": _derived(
                motion.acceleration, motion.acceleration.value / (2 * max_rate**2)
            ),
            "deceleration": _derived(
                motion.deceleration, motion.deceleration.value / (2 * max_rate**2)
            ),
            "lateral_acceleration": _derived(
                motion.lateral_acceleration, motion.lateral_acceleration.value / max_rate**2
            ),
            "turn_rate": _derived(motion.turn_rate, motion.turn_rate.value / max_rate),
        }
    )
    derived_gait = GaitConfig(
        **{
            **gait.model_dump(),
            "vertical_speed_limit": _derived(
                gait.vertical_speed_limit, gait.vertical_speed_limit.value / max_rate
            ),
            "vertical_acceleration_limit": _derived(
                gait.vertical_acceleration_limit,
                gait.vertical_acceleration_limit.value / (2 * max_rate**2),
            ),
            "sway_rate_limit": _derived(
                gait.sway_rate_limit, gait.sway_rate_limit.value / max_rate
            ),
        }
    )
    derived_doors = DoorConfig(
        **{
            **project.doors.model_dump(),
            "speed_limit": _derived(
                project.doors.speed_limit, project.doors.speed_limit.value / max_rate
            ),
        }
    )
    prepared = GaitProject(
        **{
            **project.model_dump(exclude={"device", "forward", "controls"}),
            "motion": derived_motion,
            "gait": derived_gait,
            "doors": derived_doors,
        }
    )
    source = schedule_forward(plan_gait_motion(world, prepared), project.forward)
    max_source_speed = nominal * (1 + epsilon)
    clock_acceleration = min(
        min(motion.acceleration.value, motion.deceleration.value) / (2 * max_source_speed),
        gait.vertical_acceleration_limit.value * max_rate / (2 * gait.vertical_speed_limit.value),
    )
    controlled = schedule_controls(
        source,
        project.controls,
        nominal_speed=nominal,
        minimum_speed=minimum,
        maximum_speed=maximum,
        effective_minimum=effective_minimum,
        effective_maximum=effective_maximum,
        clock_acceleration_limit=clock_acceleration,
        seed=project.run_seed,
    )
    return schedule_trajectory(world, schedule_device(controlled, project.device))
