"""Continuous collision-certified centerline survey paths and analytic scan ticks."""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely import Point

from thesisim.core.errors import ConfigError, PlanningError
from thesisim.core.provenance import Provenance
from thesisim.core.rng import RandomStreams
from thesisim.pedestrian.motion import MotionPlan, schedule_motion
from thesisim.pedestrian.route import RouteConfig, Waypoint
from thesisim.pedestrian.smoothing import plan_smooth_route
from thesisim.radiomap.project import RadioMapProject
from thesisim.truth.kinematics import KinematicSample
from thesisim.world.composition import World
from thesisim.world.geometry import polygon_components


@dataclass(frozen=True)
class WalkSurvey:
    """Resolved route, bounded analytic schedule and chronological captures."""

    motion: MotionPlan
    captures: tuple[KinematicSample, ...]
    planning_attempt: int


def plan_walk(world: World, project: RadioMapProject) -> WalkSurvey:
    """Plan a seeded feasible route; never replace failed paths with position jumps.

    Random waypoints are uniform in the largest extra-clearance component,
    conditional on successful route certification. This is not uniform sampling
    over paths or the whole map. Failed attempts are bounded and reported.
    Scan times are k*interval through duration, without accumulated rounding or
    forcing a non-grid terminal observation. This schedules ideal full-channel
    scans; advertising contention and sensor motion remain M4 work.
    """
    config = project.walking
    if config is None:
        raise ConfigError("Walking configuration is required")
    domain = world.free_space().buffer(-config.smoothing.clearance.value)
    components = polygon_components(domain)
    if not components:
        raise PlanningError("No extra-clearance space for a survey walk")
    eligible = max(components, key=lambda p: (p.area, p.bounds))
    xmin, ymin, xmax, ymax = eligible.bounds
    streams = RandomStreams(project.survey_seed)
    provenance = Provenance(
        kind="declared_assumption",
        note="Seeded synthetic random survey waypoints in largest clearance component; conditional on feasible planning",
    )
    last_error = "No feasible route"
    for attempt in range(1, (1 if config.route is not None else config.max_attempts) + 1):
        route = config.route
        if route is None:
            rng = streams.generator(f"survey/walk_attempt_{attempt}")
            waypoints: list[Waypoint] = []
            for _ in range(100000):
                x, y = rng.uniform((xmin, ymin), (xmax, ymax))
                if eligible.contains(Point(x, y)):
                    waypoints.append(
                        Waypoint(
                            id=f"walk_{len(waypoints):03d}",
                            position=(float(x), float(y)),
                            provenance=provenance,
                        )
                    )
                if len(waypoints) == config.waypoint_count:
                    break
            if len(waypoints) != config.waypoint_count:
                raise PlanningError("Walking waypoint sampler exhausted its draw budget")
            route = RouteConfig(waypoints=tuple(waypoints))
        try:
            path = plan_smooth_route(world, route, config.smoothing)
            motion = schedule_motion(path, world.free_space(), config.motion)
        except PlanningError as exc:
            last_error = str(exc)
            continue
        ticks = motion.duration_s / project.collection.interval.value
        if not math.isfinite(ticks) or ticks > 9999:
            raise ConfigError("Walking survey exceeds 10000 scan guard; increase interval")
        captures = tuple(
            motion.at(i * project.collection.interval.value) for i in range(math.floor(ticks) + 1)
        )
        if len(captures) < 2:
            raise ConfigError(
                "Walking survey needs at least two scans; reduce interval or lengthen route"
            )
        return WalkSurvey(motion, captures, attempt)
    raise PlanningError(f"Survey walk failed after {attempt} attempt(s): {last_error}")
