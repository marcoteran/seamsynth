"""Partial S3 vector-sensor bundle with separate observations, truth and fault audit."""

from collections import Counter, deque
from collections.abc import Iterator
from contextlib import ExitStack
from itertools import chain, takewhile
import math
from pathlib import Path
from typing import Any, cast

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from thesisim.core.errors import ConfigError
from thesisim.core.measurements import (
    GnssObservation,
    PdrObservation,
    RadioObservation,
    StepObservation,
    VectorObservation,
)
from thesisim.core.registry import Registry
from thesisim.core.rng import RandomStreams
from thesisim.io.bundle import EngineeringBundle
from thesisim.io.preview import _json, repository_root
from thesisim.io.trajectory import _row, _schema, _write_table, truth_schema
from thesisim.magnetic.field import MagneticField
from thesisim.pedestrian.project import PedestrianProject, plan_pedestrian
from thesisim.sensors.clock import acquisition_schedule
from thesisim.sensors.derived import DerivedOutput
from thesisim.sensors.project import InertialProject
from thesisim.sensors.plugins import (
    PdrPlugin,
    SensorContext,
    SensorPlugin,
    StepPlugin,
    build_extension,
    build_sensor,
    extension_sources,
    sensor_registry,
)
from thesisim.sensors.step_audit import match_steps
from thesisim.world.composition import compose_world


RADIO_IDENTITY = pa.struct(
    [
        ("technology", pa.string()),
        ("transmitter_id", pa.string()),
        ("channel", pa.int64()),
        ("frequency_mhz", pa.float64()),
        ("bssid", pa.string()),
        ("ssid", pa.string()),
        ("uuid", pa.string()),
        ("major", pa.int64()),
        ("minor", pa.int64()),
        ("tx_power_dbm", pa.float64()),
    ]
)


def radio_audit_schema(readout_noise: bool = False) -> Any:
    """Every Wi-Fi beacon/BLE packet attempt with hidden mean, LOS and loss causes."""
    schema = _schema(
        [
            ("sensor", pa.string()),
            ("scan_index", pa.int64()),
            ("transmitter_id", pa.string()),
            ("channel", pa.int64()),
            ("acquisition_time_s", pa.float64()),
            ("mean_rss_dbm", pa.float64()),
            ("los", pa.bool_()),
            ("indoor", pa.bool_()),
            ("zone_ids", pa.list_(pa.string())),
            ("detection_probability", pa.float64()),
            ("detected", pa.bool_()),
            ("packet_lost", pa.bool_()),
            ("rate_limited", pa.bool_()),
            ("scan_status", pa.string()),
            ("active_fault_ids", pa.list_(pa.string())),
            ("reported", pa.bool_()),
        ],
        "radio synthesis audit - forbidden for ordinary inference",
    )
    if readout_noise:
        schema = (
            schema.append(pa.field("receiver_white_sigma_db", pa.float64()))
            .append(pa.field("receiver_noise_sigma_scale", pa.float64()))
            .with_metadata(dict(schema.metadata or {}) | {b"thesisim.schema_version": b"2"})
        )
    return schema.with_metadata(
        dict(schema.metadata or {})
        | {
            b"thesisim.units": b"acquisition seconds; mean RSS dBm before shadowing/fading/body/receiver; probability dimensionless"
            + (
                b"; receiver white sigma dB; noise sigma scale dimensionless"
                if readout_noise
                else b""
            )
        }
    )


def observation_schema(
    gnss: bool = False,
    radio: bool = False,
    steps: bool = False,
    pdr: bool = False,
    optional: bool = False,
    plugins: bool = False,
) -> Any:
    """Only observed vector values/clocks and ADC clipping; no truth or fault labels."""
    optional = optional or plugins
    schema = pa.schema(
        [
            ("sensor", pa.string()),
            ("index", pa.int64()),
            ("timestamp_s", pa.float64()),
            ("report_time_s", pa.float64()),
            ("value", pa.list_(pa.float64(), 3)),
            ("unit", pa.string()),
            ("clipped", pa.list_(pa.bool_(), 3)),
        ],
        metadata={
            b"thesisim.schema_version": b"1",
            b"thesisim.synthetic": b"true",
            b"thesisim.evidence_label": b"E0",
            b"thesisim.product": b"vector sensor observations; device axes; per-row units",
        },
    )
    if gnss or radio or steps or pdr or optional:
        quality = pa.struct(
            [
                ("valid", pa.bool_()),
                ("fix_type", pa.string()),
                ("latitude_deg", pa.float64()),
                ("longitude_deg", pa.float64()),
                ("altitude_m", pa.float64()),
                ("horizontal_sigma_m", pa.float64()),
                ("satellites_in_view", pa.int64()),
                ("satellites_in_use", pa.int64()),
                ("mean_cn0_dbhz", pa.float64()),
            ]
        )
        # Nullable fixed-size lists do not round-trip reliably in all supported
        # Arrow versions; schema 2 uses variable lists, validated by typed records.
        schema = schema.set(
            schema.get_field_index("value"), pa.field("value", pa.list_(pa.float64()))
        )
        schema = schema.set(
            schema.get_field_index("clipped"), pa.field("clipped", pa.list_(pa.bool_()))
        )
        schema = schema.append(pa.field("gnss", quality)).with_metadata(
            dict(schema.metadata or {})
            | {
                b"thesisim.schema_version": b"2",
                b"thesisim.product": b"vector device observations and estimated GNSS ENU fixes; per-row units",
            }
        )
    if radio or steps or pdr or optional:
        # Schema 3 is a superset: the GNSS structure stays (null without GNSS).
        schema = schema.append(pa.field("radio", RADIO_IDENTITY)).with_metadata(
            dict(schema.metadata or {})
            | {
                b"thesisim.schema_version": b"3",
                b"thesisim.product": b"vector, GNSS and Wi-Fi/BLE RSSI observations; per-row units",
            }
        )
    if steps or pdr or optional:
        schema = schema.append(
            pa.field("step", pa.struct([("count", pa.int64()), ("prominence_mps2", pa.float64())]))
        ).with_metadata(
            dict(schema.metadata or {})
            | {
                b"thesisim.schema_version": b"4",
                b"thesisim.product": b"vector, GNSS, radio and detected steps; per-row units",
            }
        )
    if pdr or optional:
        schema = schema.append(
            pa.field(
                "odometry",
                pa.struct(
                    [
                        ("heading_rad", pa.float64()),
                        ("step_length_m", pa.float64()),
                        ("step_count", pa.int64()),
                    ]
                ),
            )
        ).with_metadata(
            dict(schema.metadata or {})
            | {
                b"thesisim.schema_version": b"5",
                b"thesisim.product": b"vector, GNSS, radio, detected steps and PDR ENU increments; per-row units",
            }
        )
    if optional:
        schema = (
            schema.append(pa.field("channel_id", pa.string()))
            .append(
                pa.field(
                    "relative_pose",
                    pa.struct(
                        [
                            ("start_timestamp_s", pa.float64()),
                            ("start_index", pa.int64()),
                        ]
                    ),
                )
            )
            .with_metadata(
                dict(schema.metadata or {})
                | {
                    b"thesisim.schema_version": b"6",
                    b"thesisim.product": b"sensor observations including optional scalar and relative-pose reports; per-row units",
                }
            )
        )
    if plugins:
        schema = schema.with_metadata(
            dict(schema.metadata or {})
            | {
                b"thesisim.schema_version": b"7",
                b"thesisim.product": b"typed native and explicit plugin sensor observations; per-row units and declared channel dimensions",
            }
        )
    return schema


def optional_audit_schema() -> Any:
    """Hidden synthesis values; excluded from the ordinary inference interface."""
    schema = _schema(
        [
            ("sensor", pa.string()),
            ("channel_id", pa.string()),
            ("index", pa.int64()),
            ("acquisition_time_s", pa.float64()),
            ("ideal", pa.list_(pa.float64())),
            ("hidden_error", pa.list_(pa.float64())),
            ("unit", pa.string()),
            ("indoor", pa.bool_()),
            ("zone_ids", pa.list_(pa.string())),
            ("nlos", pa.bool_()),
            ("available", pa.bool_()),
            ("clock_dropped", pa.bool_()),
            ("active_fault_ids", pa.list_(pa.string())),
            ("noise_sigma_scale", pa.float64()),
            ("reported", pa.bool_()),
        ],
        "optional synthesis audit - forbidden for ordinary inference",
    )
    return schema.with_metadata(
        dict(schema.metadata or {})
        | {
            b"thesisim.units": b"acquisition seconds; ideal/hidden_error in per-row unit; sigma scale dimensionless",
        }
    )


def derived_audit_schema() -> Any:
    """Output candidates and losses; source report times are not acquisition timestamps."""
    schema = _schema(
        [
            ("sensor", pa.string()),
            ("channel_id", pa.string()),
            ("index", pa.int64()),
            ("source_report_time_s", pa.float64()),
            ("source_timestamp_s", pa.float64()),
            ("ideal_value", pa.list_(pa.float64())),
            ("unit", pa.string()),
            ("zone_ids", pa.list_(pa.string())),
            ("active_fault_ids", pa.list_(pa.string())),
            ("noise_sigma_scale", pa.float64()),
            ("eligible", pa.bool_()),
            ("clock_dropped", pa.bool_()),
            ("rate_limited", pa.bool_()),
            ("status", pa.string()),
            ("reported", pa.bool_()),
            ("clipped", pa.list_(pa.bool_())),
        ],
        "derived output audit - forbidden for ordinary inference",
    )
    return schema.with_metadata(
        dict(schema.metadata or {})
        | {
            b"thesisim.units": b"source report/device timestamp seconds; candidate measured values in per-row unit; sigma scale dimensionless",
        }
    )


def write_inertial(
    project: InertialProject,
    *,
    output_root: Path | None = None,
    run_id: str | None = None,
    max_attempts: int = 2_000_000,
    registry: Registry[SensorPlugin] | None = None,
) -> Path:
    """Synthesize a saved-duration prefix, retaining reports delivered after its end."""
    world = compose_world(project.world)
    pedestrian = PedestrianProject(
        **project.model_dump(include=set(PedestrianProject.model_fields))
    )
    plan = plan_pedestrian(world, pedestrian)
    duration = (
        project.acquisition_duration.value if project.acquisition_duration else plan.duration_s
    )
    if duration > plan.duration_s:
        raise ConfigError("Acquisition duration exceeds the planned trajectory")
    zones = (
        {z.id for z in world.outdoor.zones}
        | {z.id for z in world.transition_zones}
        | {z.id for b in world.buildings for z in b.zones}
    )
    gnss_zones = {z.zone.id for z in project.gnss.quality_zones} if project.gnss else set()
    if any(
        set(rule.zones) - (zones | gnss_zones if rule.sensor_id == "gnss" else zones)
        for rule in project.faults
    ):
        raise ConfigError("Fault references an unknown world zone")
    streams = RandomStreams(project.run_seed)
    registry = registry or sensor_registry()
    magnetic = MagneticField(world, project.magnetic, RandomStreams(project.survey_seed))
    context = SensorContext(
        world,
        project.faults,
        streams,
        magnetic,
        project.gravity,
        project.radio,
        project.optional_sensors,
    )
    optional = context.optional() if project.optional_sensors is not None else None
    if optional is not None and not optional.kinds:
        optional = None
    if optional is not None:
        optional.validate_budget(duration, max_attempts)
    optional_audit: list[dict[str, Any]] = []
    optional_counts: Counter[str] = Counter()
    receiver = (
        build_sensor(registry, "gnss", project.gnss, context)
        if project.gnss is not None and project.gnss.clock.enabled
        else None
    )
    instruments: dict[str, SensorPlugin] = {
        c.kind: build_sensor(registry, c.kind, c, context) for c in project.instruments
    }
    clocked: dict[str, SensorPlugin] = dict(instruments)
    if receiver is not None:
        clocked["gnss"] = receiver
    if optional is not None and project.optional_sensors is not None:
        clocked.update(
            {
                k: build_sensor(registry, k, project.optional_sensors, context)
                for k in optional.kinds
            }
        )
    extensions = {
        p.sensor_id: build_extension(registry, p, context) for p in project.plugin_sensors or ()
    }
    for rule in project.faults:
        if (
            rule.sensor_id in extensions
            and rule.channel_id is not None
            and rule.channel_id not in extensions[rule.sensor_id].channels
        ):
            raise ConfigError("Extension fault channel is not declared by the selected plugin")
    expanded = sum(p.validate_budget(duration, max_attempts) for p in extensions.values())
    if expanded > max_attempts:
        raise ConfigError("Combined plugin expanded attempts exceed max_attempts")
    extra_sources = tuple(
        sorted(
            {
                source
                for plugin in extensions.values()
                for source in extension_sources(plugin, repository_root())
            }
        )
    )
    extensions = {k: p for k, p in extensions.items() if p.settings.clock.enabled}
    clocked.update(extensions)
    plugin_audit: list[dict[str, Any]] = []
    plugin_counts: Counter[str] = Counter()
    step_plugin = (
        cast(StepPlugin, build_sensor(registry, "step_detector", project.steps, context))
        if project.steps and project.steps.enabled
        else None
    )
    detector = step_plugin.runtime if step_plugin else None
    detected_receipts: list[float] = []
    step_pending: deque[StepObservation] = deque()
    pdr_plugin = (
        cast(PdrPlugin, build_sensor(registry, "pdr", project.pdr, context))
        if project.pdr and project.pdr.enabled
        else None
    )
    odometer = pdr_plugin.runtime if pdr_plugin else None
    step_output = (
        DerivedOutput(project.steps.output, project.faults, streams)
        if (detector is not None and project.steps and project.steps.output is not None)
        else None
    )
    pdr_output = (
        DerivedOutput(project.pdr.output, project.faults, streams)
        if (odometer is not None and project.pdr and project.pdr.output is not None)
        else None
    )
    derived_audit: list[dict[str, Any]] = []

    def deliver_derived(
        observation: StepObservation | PdrObservation,
        output: DerivedOutput | None,
    ) -> StepObservation | PdrObservation | None:
        if output is None:
            return observation
        if len(derived_audit) >= max_attempts:
            raise ConfigError("Derived output audit exceeds max_attempts")
        zones_at_report = frozenset(plan.at(min(observation.report_time_s, duration)).zone_ids)
        delivered, audit = output.sample(observation, zones_at_report)
        derived_audit.append(audit)
        return delivered

    pdr_pending: deque[PdrObservation] = deque()
    radio_observations: list[RadioObservation] = []
    radio_audit: list[dict[str, Any]] = []
    radio_kinds: tuple[str, ...] = ()
    if project.radio is not None:
        for kind in ("wifi", "ble"):
            emission = build_sensor(registry, kind, project.radio, context).prepare(
                duration, plan.at, max_attempts
            )
            for observation in emission.observations:
                if not isinstance(observation, RadioObservation):
                    raise ConfigError("Radio plugin must emit typed radio observations")
                radio_observations.append(observation)
            radio_audit.extend(emission.audit)
            if project.radio.wifi.clock.enabled if kind == "wifi" else project.radio.ble.enabled:
                radio_kinds += (kind,)
        if len(radio_audit) > max_attempts:
            raise ConfigError("Radio packet attempts exceed max_attempts")
        radio_observations.sort(
            key=lambda o: (o.report_time_s, o.sensor, o.index, o.radio.transmitter_id)
        )
    schedule = acquisition_schedule(
        tuple(c for plugin in clocked.values() for c in plugin.clocks),
        duration,
        streams,
        max_attempts=max_attempts,
    )
    first = next(schedule, None)  # Validate counts before creating a bundle.
    if first is None:
        raise ConfigError("Sensor run requires at least one acquisition attempt")
    truth_ticks = duration * project.motion.sample_rate.value
    if not math.isfinite(truth_ticks) or math.floor(truth_ticks) + 1 > max_attempts:
        raise ConfigError("Regular truth grid exceeds max_attempts")
    bundle = EngineeringBundle(
        project,
        "partial S3 inertial/magnetic"
        + ("/GNSS" if receiver is not None else "")
        + ("/radio" if project.radio is not None else "")
        + " sensors",
        output_root=output_root,
        run_id=run_id,
        command="thesisim sensors generate (resolved config and duration stored in bundle)",
        extra_sources=extra_sources,
    )
    counts: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    quality_counts: Counter[str] = Counter()
    radio_counts: Counter[str] = Counter()
    schema = observation_schema(
        receiver is not None,
        project.radio is not None,
        detector is not None,
        odometer is not None,
        optional is not None,
        bool(extensions),
    )
    kinds = (
        *instruments.keys(),
        *(("gnss",) if receiver is not None else ()),
        *radio_kinds,
        *(("step_detector",) if detector is not None else ()),
        *(("pdr",) if odometer is not None else ()),
        *(optional.kinds if optional else ()),
        *extensions.keys(),
    )
    audit_schema = _schema(
        [
            ("sensor", pa.string()),
            ("index", pa.int64()),
            ("acquisition_time_s", pa.float64()),
            ("ideal_device_value", pa.list_(pa.float64(), 3)),
            ("instrument_bias", pa.list_(pa.float64(), 3)),
            ("unit", pa.string()),
            ("active_fault_ids", pa.list_(pa.string())),
            ("noise_sigma_scale", pa.float64()),
            ("dropped", pa.bool_()),
        ],
        "synthesis audit - forbidden for ordinary inference",
    )
    audit_schema = audit_schema.with_metadata(
        dict(audit_schema.metadata or {})
        | {
            b"thesisim.units": b"acquisition seconds; device-frame values/bias in per-row unit; sigma scale dimensionless"
        }
    )
    if receiver is not None:
        audit_schema = (
            audit_schema.append(pa.field("gnss_regime", pa.string()))
            .append(pa.field("gnss_locked", pa.bool_()))
            .append(pa.field("gnss_quality_zone_ids", pa.list_(pa.string())))
        )
    with ExitStack() as stack:
        writers = {
            name: stack.enter_context(
                pq.ParquetWriter(bundle.path / name, schema, compression="zstd")
            )
            for name in ("sensor_log.parquet", *(f"{kind}.parquet" for kind in kinds))
        }
        buffer: list[dict[str, Any]] = []

        def flush() -> None:
            if not buffer:
                return
            writers["sensor_log.parquet"].write_table(pa.Table.from_pylist(buffer, schema=schema))
            for kind in kinds:
                selected = [row for row in buffer if row["sensor"] == kind]
                if selected:
                    writers[f"{kind}.parquet"].write_table(
                        pa.Table.from_pylist(selected, schema=schema)
                    )
            buffer.clear()

        pending = iter(radio_observations)
        upcoming = next(pending, None)

        def emit_radio(until: tuple[float, str, int] | None) -> None:
            """Merge radio and causally confirmed steps by (report time, sensor, index)."""
            nonlocal upcoming
            while upcoming is not None or step_pending or pdr_pending:
                candidates: list[RadioObservation | StepObservation | PdrObservation] = []
                if upcoming is not None:
                    candidates.append(upcoming)
                if step_pending:
                    candidates.append(step_pending[0])
                if pdr_pending:
                    candidates.append(pdr_pending[0])
                selected = min(candidates, key=lambda o: (o.report_time_s, o.sensor, o.index))
                key = (selected.report_time_s, selected.sensor, selected.index)
                if until is not None and key >= until:
                    break
                buffer.append(selected.model_dump(mode="json"))
                if len(buffer) >= 4096:
                    flush()
                if isinstance(selected, StepObservation):
                    step_pending.popleft()
                    if pdr_plugin is not None:
                        for increment in pdr_plugin.observe(selected).observations:
                            if not isinstance(increment, PdrObservation):
                                raise ConfigError("PDR plugin must emit typed PDR increments")
                            delivered_pdr = deliver_derived(increment, pdr_output)
                            if delivered_pdr is not None:
                                assert isinstance(delivered_pdr, PdrObservation)
                                pdr_pending.append(delivered_pdr)
                elif isinstance(selected, PdrObservation):
                    pdr_pending.popleft()
                else:
                    radio_counts[selected.sensor] += 1
                    upcoming = next(pending, None)

        def audit_rows() -> Iterator[dict[str, Any]]:
            for event in chain((first,), schedule):
                emit_radio((event.report_time_s, event.sensor_id, event.index))
                state = plan.at(event.acquisition_time_s)
                emission = clocked[event.sensor_id].capture(event, state)
                if emission.archive == "optional":
                    optional_audit.extend(emission.audit)
                elif emission.archive == "plugin":
                    plugin_audit.extend(emission.audit)
                else:
                    counts[event.sensor_id] += 1
                    dropped[event.sensor_id] += not emission.observations
                for observation in emission.observations:
                    if emission.archive == "optional":
                        optional_counts[observation.sensor] += 1
                    elif emission.archive == "plugin":
                        plugin_counts[observation.sensor] += 1
                    if isinstance(observation, GnssObservation):
                        quality_counts["valid" if observation.gnss.valid else "invalid"] += 1
                    buffer.append(observation.model_dump(mode="json"))
                    if len(buffer) >= 4096:
                        flush()
                    if isinstance(observation, VectorObservation):
                        if pdr_plugin is not None:
                            pdr_plugin.observe(observation)
                        if step_plugin is not None:
                            for step in step_plugin.observe(observation).observations:
                                if not isinstance(step, StepObservation):
                                    raise ConfigError("Step plugin must emit typed detected steps")
                                delivered_step = deliver_derived(step, step_output)
                                if delivered_step is None:
                                    continue
                                assert isinstance(delivered_step, StepObservation)
                                step_pending.append(delivered_step)
                                assert (
                                    detector is not None
                                    and detector.last_peak_receipt_s is not None
                                )
                                detected_receipts.append(detector.last_peak_receipt_s)
                if emission.archive == "synthesis":
                    yield from emission.audit
            emit_radio(None)
            flush()

        _write_table(bundle.path / "synthesis_audit.parquet", audit_schema, audit_rows())
    if project.radio is not None:
        _write_table(
            bundle.path / "radio_audit.parquet",
            radio_audit_schema(project.radio.receiver_white_sigma is not None),
            iter(radio_audit),
        )
    if optional is not None:
        _write_table(
            bundle.path / "optional_audit.parquet", optional_audit_schema(), iter(optional_audit)
        )
    if extensions:
        plugin_schema = optional_audit_schema()
        plugin_schema = plugin_schema.with_metadata(
            dict(plugin_schema.metadata or {})
            | {
                b"thesisim.product": b"plugin synthesis audit - forbidden for ordinary inference",
            }
        )
        _write_table(bundle.path / "plugin_audit.parquet", plugin_schema, iter(plugin_audit))
    step_summary: dict[str, int] = {}
    if step_output is not None or pdr_output is not None:
        _write_table(
            bundle.path / "derived_output_audit.parquet",
            derived_audit_schema(),
            iter(derived_audit),
        )
    if detector is not None:
        audit_steps = match_steps(
            detected_receipts,
            [s.time_s for s in plan.device.gait.steps if s.time_s <= duration],
            detector.config.matching_tolerance.value,
        )
        step_summary = {
            s: sum(r["status"] == s for r in audit_steps) for s in ("matched", "false", "missed")
        }
        _write_table(
            bundle.path / "step_audit.parquet",
            _schema(
                [
                    ("status", pa.string()),
                    ("detected_index", pa.int64()),
                    ("truth_index", pa.int64()),
                    ("peak_receipt_s", pa.float64()),
                    ("truth_time_s", pa.float64()),
                    ("residual_s", pa.float64()),
                ],
                "step matching audit - forbidden for ordinary inference; seconds",
            ),
            iter(audit_steps),
        )
    truth_count = _write_table(
        bundle.path / "truth_log.parquet",
        truth_schema(),
        (
            _row(i, state)
            for i, state in enumerate(
                takewhile(lambda s: s.device.body.time_s <= duration, plan.samples())
            )
        ),
    )
    summary = dict(
        attempts=dict(counts),
        dropped=dict(dropped),
        # Radio reports are rows, not clocked attempts; zero without scanners.
        observations=sum(counts.values())
        - sum(dropped.values())
        + sum(radio_counts.values())
        + len(detected_receipts)
        + (pdr_output.emitted if pdr_output else odometer.count if odometer else 0)
        + sum(optional_counts.values())
        + sum(plugin_counts.values()),
        truth_rows=truth_count,
        acquisition_duration_s=duration,
        trajectory_duration_s=plan.duration_s,
        evidence_label="E0",
    )
    if receiver is not None:
        summary["gnss_reports"] = dict(quality_counts)
    card: dict[str, Any] = dict(
        frames="Vectors: device right/top/screen-outward; GNSS: estimated ENU and ellipsoidal WGS84; truth ENU",
        scope="Partial S3: vector instruments and optional GNSS. Exact acquisition/fault/bias/regime/lock data are restricted to truth_log and synthesis_audit. Sensor timestamps may be nonmonotone; rows ordered by receipt. GNSS invalid reports have null position, not stale coordinates; clock loss produces no row.",
        limitations="Uncalibrated E0. Phone translation co-located with body reference; attitude includes carrying motion. Vector noise uses white averaging and Brownian bias, no flicker/OU instability. GNSS is a declared stochastic scenario: no satellite geometry, no atmospheric propagation or rain attenuation; reported sigma excludes hidden bias/outliers. Radio/step/PDR/optional sensors and in-bundle exports remain absent; IPIN-style, CSV and NMEA-like files are separate E0 products of thesisim sensors export.",
    )
    if project.radio is not None:
        summary["radio_reports"] = {kind: radio_counts[kind] for kind in radio_kinds}
        summary["radio_attempts"] = dict(Counter(row["sensor"] for row in radio_audit))
        card.update(
            frames=card["frames"] + "; radio: RSSI dBm with over-the-air identity, no position",
            scope="Partial S3: vector instruments, optional GNSS and Wi-Fi/BLE scanners. Exact acquisition/fault/bias/regime/lock data are restricted to truth_log, synthesis_audit and radio_audit. Sensor timestamps may be nonmonotone; rows ordered by receipt. Wi-Fi rows of one scan share index and report time; undetected transmitters produce no row.",
            limitations="Uncalibrated E0. Phone translation co-located with body reference; attitude includes carrying motion. Vector noise uses white averaging and Brownian bias, no flicker/OU instability. GNSS is a declared stochastic scenario. Radio scanners reuse the uncalibrated M3 link model; passive beacon dwell only, no probe/response, collision or chipset filtering model; Android throttle provenance unverified. Step/PDR/optional sensors and in-bundle exports remain absent; IPIN-style, CSV and NMEA-like files are separate E0 products of thesisim sensors export.",
        )
    if detector is not None:
        summary["detected_steps"] = detector.count
        summary["step_audit"] = step_summary
        card["scope"] += (
            " Schema 4 adds accelerometer-derived step reports and a separate step_audit."
        )
        card["limitations"] = (
            str(card["limitations"])
            .replace("Step/PDR/", "PDR/")
            .replace("Radio/step/PDR/", "Radio/PDR/")
        )
        card["limitations"] += (
            " Step detection is an uncalibrated causal magnitude heuristic. Audit aligns receipt peaks to planned arclength completions, not foot strikes; counts depend on the saved tolerance and source latency. Optional ADR-044 step/PDR output transport was not selected."
        )
    if odometer is not None:
        summary["pdr_reports"] = pdr_output.emitted if pdr_output else odometer.count
        summary["pdr_steps_without_fresh_heading"] = len(detected_receipts) - odometer.count
        card["scope"] += (
            " Schema 5 adds gyro-heading PDR displacement increments, never absolute truth position."
        )
        card["limitations"] = str(card["limitations"]).replace("PDR/optional", "optional")
        card["limitations"] += (
            " PDR uses approximate specific-force tilt, declared initial yaw and fourth-root measured prominence, without empirical stride calibration or magnetic aiding. Unobserved gyro intervals hold heading and stale inputs suppress increments."
        )
    if optional is not None:
        summary["optional_reports"] = {k: optional_counts[k] for k in optional.kinds}
        summary["optional_channel_attempts"] = dict(Counter(r["sensor"] for r in optional_audit))
        card["scope"] += (
            " Schema 6 adds optional pressure/range/context/relative-pose reports; hidden synthesis is restricted to optional_audit."
        )
        card["limitations"] = str(card["limitations"]).replace("optional sensors and ", "")
        card["limitations"] += (
            " Optional instruments are declared E0 surrogates: fixed-floor pressure, relative VIO errors without camera features, geometric UWB NLOS and noisy context exposure proxies. All require calibration before physical interpretation."
        )
    if step_output is not None or pdr_output is not None:
        summary["step_output_reports"] = len(detected_receipts)
        card["limitations"] = str(card["limitations"]).replace(
            " Optional ADR-044 step/PDR output transport was not selected.", ""
        )
        summary["derived_output_status"] = {
            kind: dict(Counter(r["status"] for r in derived_audit if r["sensor"] == kind))
            for kind in ("step_detector", "pdr")
        }
        card["scope"] += (
            " Optional derived-output transport has rate/offset/latency/jitter/dropout and per-channel noise/faults; hidden candidate/loss data are restricted to derived_output_audit."
        )
        card["limitations"] += (
            " Step output faults affect prominence, not counter corruption. PDR output metadata follows altered displacements; zero increments are suppressed. Zone faults use source-report time, held at the acquisition horizon for late reports. Step truth matching audits delivered detections only."
        )
    if extensions:
        summary["plugin_reports"] = {k: plugin_counts[k] for k in extensions}
        summary["plugin_channel_attempts"] = dict(Counter(r["sensor"] for r in plugin_audit))
        card["scope"] += (
            " Schema 7 includes explicit clocked plugins and separate plugin_audit; custom implementations and configs require the supplied registry for replay."
        )
        card["limitations"] += (
            " Plugin contracts validate structure, units and clocks; third-party model semantics require independent review."
        )
    if any(
        c.bias_instability is not None or c.g_sensitivity is not None for c in project.instruments
    ):
        card["limitations"] = str(card["limitations"]).replace(
            "no flicker/OU instability",
            "plus selected opt-in first-order Gauss-Markov instability or gyroscope "
            "g-sensitivity (declared, uncalibrated; no flicker process)",
        )
    _json(bundle.path / "summary.json", summary)
    return bundle.finish(
        summary="summary.json",
        dataset="sensor_log.parquet",
        card=dict(
            **summary,
            modalities=[c.kind for c in project.instruments if c.clock.enabled]
            + (["gnss"] if receiver is not None else [])
            + list(radio_kinds)
            + (["step_detector"] if detector is not None else [])
            + (["pdr"] if odometer is not None else [])
            + (list(optional.kinds) if optional else [])
            + list(extensions),
            **card,
            intended_use="Engineering sensor synthesis; not E3/E4, no calibrated performance claim",
        ),
    )
