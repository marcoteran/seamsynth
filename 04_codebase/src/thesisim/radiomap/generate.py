"""Static and continuously walking fingerprints with non-overwriting E0 bundles."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
from shapely import Point

from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams
from thesisim.core.provenance import Provenance
from thesisim.gnss.receiver import GnssConfig, GnssReceiver
from thesisim.radiomap.walk import plan_walk
from thesisim.radiomap.variants import power_shift, realize_sessions, validate_captures
from thesisim.io.bundle import EngineeringBundle
from thesisim.io.preview import _json
from thesisim.io.trajectory import _write_table
from thesisim.magnetic.field import MagneticField
from thesisim.pedestrian.device import _rotation
from thesisim.radiomap.design import SurveyPoint, group_key, reference_points, split_groups
from thesisim.radiomap.project import RadioMapProject
from thesisim.rf.itu import ITUIndoorMean
from thesisim.rf.placement import place_transmitters
from thesisim.rf.propagation import NativePropagation, make_propagation
from thesisim.rf.config import PropagationConfig
from thesisim.rf.stochastic import RadioLink, ShadowGrid
from thesisim.world.composition import World, compose_world


def _schema(fields: list[tuple[str, Any]], product: str) -> Any:
    return pa.schema(
        fields,
        metadata={
            b"thesisim.schema_version": b"1",
            b"thesisim.synthetic": b"true",
            b"thesisim.evidence_label": b"E0",
            b"thesisim.product": product.encode(),
            b"thesisim.units": b"ENU m; rad; elapsed s; RSS dBm; magnetic uT",
        },
    )


def _labels(world: World, point: SurveyPoint) -> dict[str, Any]:
    shape = Point(point.position_enu_m[:2])
    building = next(
        (
            b
            for b in sorted(world.buildings, key=lambda b: b.id)
            if b.footprint.shape().covers(shape)
        ),
        None,
    )
    room = (
        next(
            (
                r.id
                for r in sorted(building.rooms, key=lambda r: r.id)
                if r.footprint.shape().covers(shape)
            ),
            None,
        )
        if building
        else None
    )
    zones = [
        *world.outdoor.zones,
        *world.transition_zones,
        *(z for b in world.buildings for z in b.zones),
    ]
    zone_ids = sorted({z.id for z in zones if z.footprint.shape().covers(shape)})
    transition = next(
        (
            tag
            for z in sorted(world.transition_zones, key=lambda z: z.id)
            if z.id in zone_ids
            for tag in z.tags
            if tag.startswith("transition_")
        ),
        None,
    )
    return dict(
        building_id=building.id if building else None,
        room_id=room,
        zone_ids=zone_ids,
        segment_label=transition or (f"indoor_{building.id}" if building else "outdoor"),
    )


GNSS_COLUMNS: tuple[tuple[str, Any], ...] = (
    ("gnss_regime", pa.string()),
    ("gnss_availability", pa.float64()),
    ("gnss_sigma_scale", pa.float64()),
    ("gnss_horizontal_sigma_m", pa.float64()),
)
"""Optional REQ-RMP-019 fingerprint columns, written only when ``gnss_quality`` is set."""


def gnss_quality_columns(
    world: World, config: GnssConfig, points: tuple[SurveyPoint, ...]
) -> list[dict[str, Any]]:
    """Deterministic GNSS availability/quality proxies at each capture position (no draws).

    Uses ``GnssReceiver.environment`` (regime from building footprints and outer-aperture
    penetration, aggregated world and custom quality zones), so the proxy is largest near
    entrances and in the street canyon zones. ``gnss_availability`` is the per-attempt
    reception probability (unit 1), ``gnss_sigma_scale`` the dimensionless error scale and
    ``gnss_horizontal_sigma_m`` the scaled 1-sigma horizontal error (m) of a locked fix. No
    satellite geometry, acquisition dwell or sampled fix is modelled: synthetic E0 proxies.
    The receiver gets its own fresh stream set and draws nothing, so the RF and magnetic
    columns are unchanged whether or not these columns are requested.
    """
    receiver = GnssReceiver(world, config, (), RandomStreams(0))
    columns = []
    for point in points:
        env = receiver.environment(point.position_enu_m)
        columns.append(
            dict(
                gnss_regime=env.regime,
                gnss_availability=float(env.availability),
                gnss_sigma_scale=float(env.sigma_scale),
                gnss_horizontal_sigma_m=float(config.horizontal_sigma.value * env.sigma_scale),
            )
        )
    return columns


def write_radiomap(
    project: RadioMapProject,
    *,
    output_root: Path | None = None,
    run_id: str | None = None,
    max_rows: int = 2_000_000,
) -> Path:
    """Generate independent stationary bursts or a certified continuous survey walk.

    Each burst is one point/device/mode/heading/session combination. Its temporal
    process starts stationary and advances at collection.interval. Shadow is a
    static per-transmitter/session field shared by every receiver and channel.
    A scan attempts each configured channel once; the fingerprint aggregates
    detected channel RSS by arithmetic mean in dBm. This is not an RF scheduler.
    Walking instead preserves each physical link throughout the trajectory,
    uses analytic scan positions/headings and exports contiguous split fragments.
    """
    if type(max_rows) is not int or max_rows < 1:
        raise ConfigError("max_rows must be a positive integer")
    if project.device_attitudes.events:
        raise ConfigError("Radio-map surveys use fixed carrying poses, not timed mode transitions")
    world = compose_world(project.world)
    streams = RandomStreams(project.survey_seed)
    walk = plan_walk(world, project) if project.walking is not None else None
    points = (
        tuple(
            SurveyPoint(
                id=f"walk_rp_{i:05d}",
                position_enu_m=(*sample.position_enu_m, project.survey.height.value),
                provenance=Provenance(
                    kind="declared_assumption",
                    note="Analytic bounded centerline walk capture; synthetic ENU meters",
                ),
            )
            for i, sample in enumerate(walk.captures)
        )
        if walk is not None
        else reference_points(world, project.survey, streams)
    )
    collection = project.collection
    total = (
        len(points)
        * collection.samples_per_point
        * len(collection.headings)
        * len(collection.carrying_modes)
        * len(collection.devices)
        * len(collection.sessions)
    )
    if total > max_rows:
        raise ConfigError(f"Survey requires {total} rows, exceeding max_rows={max_rows}")
    model = make_propagation(project.propagation)
    baseline_radios = place_transmitters(world, project.radios, model)
    if not baseline_radios:
        raise ConfigError("Radio-map collection requires at least one transmitter")
    radios, variants = realize_sessions(world, baseline_radios, collection.sessions)
    maximum_elapsed = (
        walk.captures[-1].time_s
        if walk is not None
        else (collection.samples_per_point - 1) * collection.interval.value
    )
    for variant in variants:
        validate_captures(variant, points, walk.motion.path if walk is not None else None)
        for identifier in variant.active_ids:
            power_shift(variant.config, identifier, maximum_elapsed)
    groups = split_groups(
        tuple(
            group_key(p, project.split, d.id, s.id)
            for p in points
            for d in collection.devices
            for s in collection.sessions
        ),
        project.split,
        streams,
    )
    xyz = np.array([p.position_enu_m for p in points])
    labels = [_labels(world, p) for p in points]
    gnss = (
        gnss_quality_columns(world, project.gnss_quality, points)
        if project.gnss_quality is not None
        else None
    )
    indoor = np.array([float(label["building_id"] is not None) for label in labels])
    native = NativePropagation(
        PropagationConfig(**(project.propagation.model_dump() | {"model": "multi_wall"}))
    )
    means = np.empty((len(points), len(baseline_radios)))
    regimes: list[tuple[str, ...]] = []
    for j, tx in enumerate(baseline_radios):
        if isinstance(model, ITUIndoorMean):
            means[:, j], regime = model.predict_with_regime(tx, xyz, world, tx.band)
        else:
            means[:, j] = model.mean_rss_dbm(tx, xyz, world, tx.band)
            regime = (project.propagation.model,) * len(points)
        regimes.append(regime)
    los = np.array(
        [
            [
                not native.obstructions(tx, p.position_enu_m, world, tx.band)
                for tx in baseline_radios
            ]
            for p in points
        ]
    )
    magnetic = MagneticField(world, project.magnetic, streams)
    dynamic = any(
        any(source.velocity_enu_mps) or source.modulation_fraction.value > 0
        for source in magnetic.sources
    )
    static_mag = None if dynamic else magnetic.at(xyz, 0.0, indoor)
    session_fields = {}
    for variant in variants:
        field_means = np.full((len(points), len(radios)), np.nan)
        field_los = np.zeros((len(points), len(radios)), dtype=bool)
        field_regimes = []
        for j, tx in enumerate(radios):
            if tx.id not in variant.active_ids:
                field_regimes.append(("inactive",) * len(points))
                continue
            if variant.world is world and j < len(baseline_radios):
                field_means[:, j], field_los[:, j] = means[:, j], los[:, j]
                field_regimes.append(regimes[j])
                continue
            if isinstance(model, ITUIndoorMean):
                field_means[:, j], regime = model.predict_with_regime(
                    tx, xyz, variant.world, tx.band
                )
            else:
                field_means[:, j] = model.mean_rss_dbm(tx, xyz, variant.world, tx.band)
                regime = (project.propagation.model,) * len(points)
            field_regimes.append(regime)
            field_los[:, j] = [
                not native.obstructions(tx, p.position_enu_m, variant.world, tx.band)
                for p in points
            ]
        field_model = (
            magnetic
            if variant.world is world
            else MagneticField(variant.world, project.magnetic, streams)
        )
        field_dynamic = any(
            any(source.velocity_enu_mps) or source.modulation_fraction.value > 0
            for source in field_model.sources
        )
        field_static = (
            None
            if field_dynamic
            else (static_mag if field_model is magnetic else field_model.at(xyz, 0.0, indoor))
        )
        session_fields[variant.config.id] = (
            field_means,
            field_los,
            field_regimes,
            field_model,
            field_static,
        )
    poses = {
        pose.mode: _rotation(pose.attitude.rpy_rad)
        @ _rotation(project.device_attitudes.mounting_misalignment.rpy_rad)
        for pose in project.device_attitudes.poses
    }
    noise = project.rf_noise
    shadows: dict[tuple[str, str], tuple[ShadowGrid | None, ShadowGrid | None]] = {}
    shadow_bounds = world.free_space().bounds
    for session in collection.sessions:
        session_streams = RandomStreams(streams.seed(f"survey/{session.id}"))
        for tx in radios:
            shadow_fields: list[ShadowGrid | None] = []
            for environment, length in (
                ("indoor", noise.indoor_correlation_length.value),
                ("outdoor", noise.outdoor_correlation_length.value),
            ):
                shadow_fields.append(
                    ShadowGrid(
                        shadow_bounds,
                        noise.shadow_grid_spacing.value,
                        length,
                        session_streams.generator(f"shadow/{tx.id}/{environment}"),
                    )
                    if noise.shadowing_enabled
                    else None
                )
            shadows[session.id, tx.id] = shadow_fields[0], shadow_fields[1]
    bundle = EngineeringBundle(
        project,
        "walking synthetic radio map" if walk is not None else "static synthetic radio map",
        output_root=output_root,
        run_id=run_id,
        command="thesisim radiomap generate (resolved config stored in bundle)",
    )
    if walk is not None:
        _json(
            bundle.path / "walk_plan.json",
            dict(
                route=walk.motion.path.route.model_dump(mode="json"),
                duration_s=walk.motion.duration_s,
                planning_attempt=walk.planning_attempt,
                captures=len(walk.captures),
                interval_s=collection.interval.value,
                motion=walk.motion.config.model_dump(mode="json"),
                evidence_label="E0",
            ),
        )
    vector = pa.list_(pa.float64(), 3)
    fields = [
        (name, pa.string())
        for name in (
            "reference_id",
            "burst_id",
            "device_id",
            "session_id",
            "carrying_mode",
            "split",
            "split_group",
            "building_id",
            "room_id",
            "segment_label",
        )
    ]
    fields += [
        ("zone_ids", pa.list_(pa.string())),
        ("sample_index", pa.int64()),
        ("time_s", pa.float64()),
        ("report_time_s", pa.float64()),
        ("position_enu_m", vector),
        ("heading_rad", pa.float64()),
        ("rotation_device_to_enu", pa.list_(pa.float64(), 9)),
        ("magnetic_enu_ut", vector),
        ("magnetic_device_ut", vector),
        ("magnetic_magnitude_ut", pa.float64()),
    ]
    fields += [(f"rss_{tx.id}", pa.float64()) for tx in radios]
    if walk is not None:
        fields += [
            ("trajectory_id", pa.string()),
            ("trajectory_time_s", pa.float64()),
            ("velocity_enu_mps", vector),
            ("motion_phase", pa.string()),
        ]
    if gnss is not None:
        fields += list(GNSS_COLUMNS)  # appended last: the default schema prefix is unchanged
    counts: Counter[str] = Counter()
    detected: Counter[str] = Counter()

    def rows() -> Iterator[dict[str, Any]]:
        walking_links: dict[str, list[list[RadioLink]]] = {}
        fragments: dict[str, tuple[str, int]] = {}
        for variant in variants:
            session = variant.config
            session_means, session_los, _, session_magnetic, session_static_mag = session_fields[
                session.id
            ]
            session_streams = RandomStreams(streams.seed(f"survey/{session.id}"))
            for index, point in enumerate(points):
                for device in collection.devices:
                    for mode in collection.carrying_modes:
                        for h, heading in enumerate(collection.headings):
                            burst = f"{session.id}/{point.id}/{device.id}/{mode}/heading_{h}"
                            trajectory_id = f"{session.id}/walk/{device.id}/{mode}"
                            if walk is not None:
                                burst = trajectory_id
                            links = walking_links.get(trajectory_id) if walk is not None else None
                            if links is None:
                                links = [
                                    [
                                        RadioLink(
                                            tx,
                                            burst,
                                            channel,
                                            noise,
                                            device.receiver,
                                            session_streams,
                                            *shadows[session.id, tx.id],
                                        )
                                        for channel in tx.channels
                                    ]
                                    for tx in radios
                                ]
                            if walk is not None:
                                walking_links[trajectory_id] = links
                            yaw = (
                                walk.captures[index].heading_rad
                                if walk is not None
                                else heading.value
                            )
                            rotation = _rotation((0.0, 0.0, yaw)) @ poses[mode]
                            group = group_key(point, project.split, device.id, session.id)
                            if walk is not None:
                                previous, fragment = fragments.get(
                                    trajectory_id, (groups[group], 0)
                                )
                                fragment += previous != groups[group]
                                fragments[trajectory_id] = groups[group], fragment
                                burst = f"{trajectory_id}/fragment_{fragment:05d}"
                            for repeat in range(collection.samples_per_point):
                                elapsed = (
                                    walk.captures[index].time_s
                                    if walk is not None
                                    else repeat * collection.interval.value
                                )
                                time = session.start_time.value + elapsed
                                field = (
                                    session_magnetic.at(
                                        xyz[index : index + 1], time, indoor[index : index + 1]
                                    )[0]
                                    if session_static_mag is None
                                    else session_static_mag[index]
                                )
                                row = dict(
                                    reference_id=point.id,
                                    burst_id=burst,
                                    device_id=device.id,
                                    session_id=session.id,
                                    carrying_mode=mode,
                                    split=groups[group],
                                    split_group=group,
                                    sample_index=index if walk is not None else repeat,
                                    time_s=time,
                                    report_time_s=time + device.receiver.latency.value,
                                    position_enu_m=point.position_enu_m,
                                    heading_rad=yaw,
                                    rotation_device_to_enu=rotation.ravel().tolist(),
                                    magnetic_enu_ut=field.tolist(),
                                    magnetic_device_ut=(rotation.T @ field).tolist(),
                                    magnetic_magnitude_ut=float(np.linalg.norm(field)),
                                    **labels[index],
                                )
                                if walk is not None:
                                    capture = walk.captures[index]
                                    row.update(
                                        trajectory_id=trajectory_id,
                                        trajectory_time_s=capture.time_s,
                                        velocity_enu_mps=(*capture.velocity_enu_mps, 0.0),
                                        motion_phase=capture.phase,
                                    )
                                if gnss is not None:
                                    row.update(gnss[index])
                                for j, tx in enumerate(radios):
                                    values = []
                                    if tx.id in variant.active_ids:
                                        shift = power_shift(session, tx.id, elapsed)
                                        for link in links[j]:
                                            report = link.sample(
                                                time,
                                                float(session_means[index, j] + shift),
                                                point.position_enu_m,
                                                yaw,
                                                mode,
                                                los=bool(session_los[index, j]),
                                                indoor=bool(indoor[index]),
                                            )
                                            if report.rssi_dbm is not None:
                                                values.append(report.rssi_dbm)
                                    row[f"rss_{tx.id}"] = float(np.mean(values)) if values else None
                                    detected[tx.id] += bool(values)
                                counts[groups[group]] += 1
                                yield row

    count = _write_table(
        bundle.path / "fingerprints.parquet",
        _schema(fields, "walking fingerprints" if walk is not None else "static fingerprints"),
        rows(),
    )
    reference_schema = _schema(
        [
            ("reference_id", pa.string()),
            ("position_enu_m", vector),
            ("building_id", pa.string()),
            ("room_id", pa.string()),
            ("zone_ids", pa.list_(pa.string())),
            ("segment_label", pa.string()),
        ],
        "survey reference points",
    )
    _write_table(
        bundle.path / "reference_points.parquet",
        reference_schema,
        (
            dict(reference_id=p.id, position_enu_m=p.position_enu_m, **label)
            for p, label in zip(points, labels, strict=True)
        ),
    )
    _write_table(
        bundle.path / "transmitters.parquet",
        _schema(
            [
                ("id", pa.string()),
                ("technology", pa.string()),
                ("band", pa.string()),
                ("position_enu_m", vector),
                ("channels", pa.list_(pa.int64())),
                ("config_json", pa.string()),
            ],
            "synthetic transmitters",
        ),
        (
            dict(
                id=tx.id,
                technology=tx.technology,
                band=tx.band,
                position_enu_m=tx.position_enu_m,
                channels=tx.channels,
                config_json=tx.model_dump_json(),
            )
            for tx in radios
        ),
    )
    (bundle.path / "mean_fields").mkdir()
    for j, tx in enumerate(baseline_radios):
        np.savez_compressed(
            bundle.path / "mean_fields" / f"{tx.id}.npz",
            reference_id=np.array([p.id for p in points]),
            position_enu_m=xyz,
            mean_rss_dbm=means[:, j],
            regime=np.asarray(regimes[j]),
        )
    np.savez_compressed(
        bundle.path / "magnetic_map.npz",
        position_enu_m=xyz,
        magnetic_enu_ut=magnetic.at(xyz, 0.0, indoor),
        time_s=np.array(0.0),
    )
    session_index = []
    (bundle.path / "sessions").mkdir()
    for variant in variants:
        session = variant.config
        folder = bundle.path / "sessions" / session.id
        folder.mkdir()
        session_means, _, session_regimes, session_magnetic, _ = session_fields[session.id]
        shifts = np.array([power_shift(session, tx.id, 0.0) for tx in radios])
        rates = np.array(
            [
                session.power_drift_rates[tx.id].value
                if tx.id in session.power_drift_rates
                else 0.0
                for tx in radios
            ]
        )
        np.savez_compressed(
            folder / "mean_fields.npz",
            transmitter_ids=np.array([tx.id for tx in radios]),
            reference_ids=np.array([p.id for p in points]),
            position_enu_m=xyz,
            geometry_mean_rss_dbm=session_means,
            mean_rss_dbm_at_start=session_means + shifts,
            drift_rate_db_per_s=rates,
            regime=np.array(session_regimes).T,
            active=np.array([tx.id in variant.active_ids for tx in radios]),
            start_time_s=np.array(session.start_time.value),
        )
        np.savez_compressed(
            folder / "magnetic_map.npz",
            position_enu_m=xyz,
            magnetic_enu_ut=session_magnetic.at(xyz, session.start_time.value, indoor),
            time_s=np.array(session.start_time.value),
        )
        _json(folder / "world.json", variant.world.model_dump(mode="json"))
        entry = dict(
            session_id=session.id,
            world_hash=hashlib.sha256(variant.world.model_dump_json().encode()).hexdigest(),
            deployed_ids=sorted(variant.deployed_ids),
            active_ids=sorted(variant.active_ids),
            config=session.model_dump(mode="json"),
        )
        _json(folder / "session.json", entry)
        session_index.append(entry)
    _json(bundle.path / "sessions.json", session_index)
    _json(bundle.path / "splits.json", {"method": project.split.method, "groups": groups})
    _json(
        bundle.path / "summary.json",
        dict(
            rows=count,
            reference_points=len(points),
            transmitters=len(radios),
            split_counts=dict(counts),
            detected_counts=dict(detected),
            evidence_label="E0",
        ),
    )
    _json(bundle.path / "propagation.json", model.describe())
    from thesisim.radiomap.export import export_compatibility

    export_compatibility(bundle.path, radios)
    from thesisim.radiomap.qa import write_qa

    write_qa(
        bundle.path / "qa",
        world,
        xyz,
        means,
        magnetic.at(xyz, 0.0, indoor),
        baseline_radios,
        collection.devices[0].receiver,
    )
    from thesisim.radiomap.raster import write_field_rasters
    from thesisim.radiomap.diagnostics import write_recovery_qa

    write_field_rasters(bundle.path / "rasters", world, project, baseline_radios)
    write_recovery_qa(bundle.path / "qa", world, project, baseline_radios[0], xyz, means[:, 0])
    card: dict[str, object] = dict(
        world_hash=hashlib.sha256(world.model_dump_json().encode()).hexdigest(),
        transmitter_hash=hashlib.sha256(
            json.dumps([tx.model_dump(mode="json") for tx in radios], sort_keys=True).encode()
        ).hexdigest(),
        survey_seed=project.survey_seed,
        run_seed=project.run_seed,
        rows=count,
        reference_points=len(points),
        modalities=["BLE RSSI", "Wi-Fi RSSI", "ideal magnetic field"],
        units="ENU m; rad; elapsed s; RSS dBm; magnetic uT",
        missing_values="Arrow null; failed or undetected radio",
        split=dict(
            method=project.split.method,
            group_file="splits.json",
            fractions=project.split.fractions,
            counts=dict(counts),
        ),
        intended_use="Synthetic material for external model development; no training performed",
        scope="Independent stationary bursts, not continuous trajectories. Each channel attempted once per scan; detected channels averaged in dBm. Magnetic values are field truth without sensor noise. Point-sampled mean fields are not interpolated rasters.",
        limitations="Uncalibrated E0. Spatial blocks have no edge guard distance. Device/session splits reuse locations. Session drift/replacement/furniture variants are declared scenarios, not validated ageing models; GNSS quality is not generated. RQ2-003 remains unanswered; not S3-R1.",
        sessions="sessions.json lists resolved activity, variants and world hashes; sessions/<id>/ stores full world snapshots and time-labeled fields. Root field maps/QA remain the unmodified S1 baseline, excluding all session changes. Inactive session fields use NaN plus an active mask; fingerprints retain Arrow nulls. Drift is linear dB/s relative to each session start; stationary bursts share the same relative clock. Furniture variants preserve original capture positions and must not block the certified walk.",
        rasters="rasters/ contains separate regular ENU axes, body-clear masks and deterministic baseline RF/magnetic fields at survey spacing/height; no interpolation. Scope is saved in rasters/scope.json.",
        parameter_recovery="qa/recovery.json and recovery.npz record a separate native log-distance iid Gaussian control and its engineering gate. rss_distance.png separates recovery from descriptive world RSS/range. This is not empirical calibration or validation of the full RF pipeline.",
        provenance_summary="Full parameter provenance in saved config; transmitter configs in Parquet; propagation.json records model scope",
    )
    if gnss is not None:
        card["modalities"] = [
            "BLE RSSI",
            "Wi-Fi RSSI",
            "ideal magnetic field",
            "GNSS availability/quality proxy",
        ]
        card["limitations"] = str(card["limitations"]).replace(
            "GNSS quality is not generated",
            "GNSS columns are deterministic quality-zone proxies, not sampled fixes",
        )
        card["gnss_quality"] = dict(
            columns=[name for name, _ in GNSS_COLUMNS],
            units="regime label; availability probability 1; sigma scale 1; horizontal sigma m",
            model="thesisim.gnss.receiver.GnssReceiver.environment at each capture position",
            regime_counts=dict(sorted(Counter(str(c["gnss_regime"]) for c in gnss).items())),
            scope="Deterministic regime, reception probability and error scale from the declared GNSS quality-zone model (outer-aperture penetration near entrances, world and custom zones); no satellite geometry, acquisition dwell or sampled fix. Synthetic E0 proxy, not a GNSS measurement.",
            provenance="Full GNSS parameter provenance in the saved config (gnss_quality)",
        )
    if walk is not None:
        card["scope"] = (
            "Continuous bounded centerline walk, fixed reference height and carrying pose; no gait/IMU synthesis. RF links persist across the full trajectory. trajectory_id identifies the full physical walk; burst_id identifies contiguous same-split fragments. Channel scans are ideal simultaneous attempts, not advertising/scan contention."
        )
        card["walking"] = dict(
            plan="walk_plan.json",
            scans=len(walk.captures),
            duration_s=walk.motion.duration_s,
            endpoint_policy="integer interval ticks only; no forced terminal sample",
            split_warning="Never join separate fragments or different splits into one model input sequence. Spatial correlation can persist across block edges.",
        )
    return bundle.finish(summary="summary.json", dataset="fingerprints.parquet", card=card)
