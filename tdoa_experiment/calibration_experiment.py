"""Paired four-gateway reference-calibration sensitivity experiment.

Clock offsets are seconds and rates are dimensionless seconds/second. The
first-order model neglects rate error times propagation delay. Calibration
uses reference observations and known geometry, never device ground truth.
"""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.constants import c

from .model import LAYOUTS, REFERENCE_NODE_M, difference_matrix
from .solver import SolverConfig, estimate_position

DIFFERENCES = difference_matrix(4)
COVARIANCE_SHAPE = DIFFERENCES @ DIFFERENCES.T
ARCHIVE_DIR = Path(__file__).resolve().parent / 'results/fresh_batch_clock_sweep_2026-11-20'
REFERENCE_GRID_S = .1
MODES = ('periodic', 'initial_only')


def _finite_array(value, shape, name):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f'{name} must be finite with shape {shape}.')
    return array


def _nonnegative(*values):
    if not np.all(np.isfinite(values)) or np.any(np.asarray(values) < 0):
        raise ValueError('Standard deviations and ages must be finite and nonnegative.')


def _geometry_tdoa(positions_m, gateways_m):
    distances = np.linalg.norm(positions_m[:, None, :] - gateways_m[None, :, :], axis=2)
    return (distances[:, 1:] - distances[:, [0]]) / c


def observe_tdoa(positions_m, gateways_m, times_s, offsets_s, rates, noise_s):
    """Difference directly, avoiding subtraction of large absolute timestamps."""
    times = np.asarray(times_s, dtype=float)
    if times.ndim != 1 or not np.all(np.isfinite(times)) or np.any(times < 0):
        raise ValueError('Observation times must be a finite nonnegative vector.')
    positions = _finite_array(positions_m, (len(times), 2), 'Positions')
    gateways = _finite_array(gateways_m, (4, 2), 'Gateways')
    offsets = _finite_array(offsets_s, (4,), 'Signed offsets')
    rates = _finite_array(rates, (4,), 'Signed rates')
    noise = _finite_array(noise_s, (len(times), 4), 'Timestamp noise')
    return (_geometry_tdoa(positions, gateways) + offsets @ DIFFERENCES.T
            + times[:, None] * (rates @ DIFFERENCES.T) + noise @ DIFFERENCES.T)


def estimate_relative_offsets(reference_tdoa_s: np.ndarray, gateways_m: np.ndarray,
                              reference_position_m: np.ndarray) -> np.ndarray:
    observations = np.asarray(reference_tdoa_s, dtype=float)
    if observations.ndim != 2 or observations.shape[1] != 3 or not np.all(np.isfinite(observations)):
        raise ValueError('Reference observations must have finite shape (updates, 3).')
    gateways = _finite_array(gateways_m, (4, 2), 'Gateways')
    position = _finite_array(reference_position_m, (2,), 'Reference position')
    return observations - _geometry_tdoa(position[None], gateways)


def update_grid(horizon_s, interval_s):
    if (not np.isfinite(horizon_s) or horizon_s <= 0 or
            not np.isfinite(interval_s) or interval_s <= 0):
        raise ValueError('Horizon and update interval must be finite and positive.')
    count = int(np.ceil(horizon_s / interval_s))
    # Canonical decimal tenths keep e.g. 0.3 distinct from its nextafter neighbors.
    ticks = round(interval_s * 10)
    if ticks >= 1 and np.isclose(interval_s * 10, ticks, rtol=0, atol=1e-10):
        grid = np.arange(count) * ticks / 10
    else:
        grid = np.arange(count) * interval_s
    return grid[grid < horizon_s]


def correction_indices(times_s, update_times_s):
    times, updates = np.asarray(times_s, dtype=float), np.asarray(update_times_s, dtype=float)
    if (times.ndim != 1 or updates.ndim != 1 or not len(updates) or
            not np.all(np.isfinite(times)) or not np.all(np.isfinite(updates)) or
            np.any(times < 0) or np.any(updates < 0) or np.any(np.diff(updates) <= 0)):
        raise ValueError('Times and sorted unique updates must be finite nonnegative vectors.')
    # right makes the new correction available at the exact update boundary.
    indices = np.searchsorted(updates, times, side='right') - 1
    if np.any(indices < 0):
        raise ValueError('Every observation needs a preceding reference update.')
    return indices


def tdoa_covariance(device_sd_ns, reference_sd_ns, rate_sd_ppm, age_s):
    _nonnegative(device_sd_ns, reference_sd_ns, rate_sd_ppm, age_s)
    variance = ((device_sd_ns * 1e-9)**2 + (reference_sd_ns * 1e-9)**2
                + (rate_sd_ppm * 1e-6 * age_s)**2)
    return variance * COVARIANCE_SHAPE


def _read_config(path):
    config = json.loads(Path(path).read_text())
    config.setdefault('layouts', list(LAYOUTS))
    required = {'run_label', 'seed', 'batch_ids', 'realizations', 'rate_sd_ppm', 'intervals_s',
                'device_sd_ns', 'reference_sd_ns', 'horizon_s', 'initial_offset_sd_ns', 'layouts'}
    if set(config) != required:
        raise ValueError(f'Configuration requires exactly these keys: {sorted(required)}.')
    if not isinstance(config['run_label'], str) or not config['run_label'].strip():
        raise ValueError('A nonempty run_label is required.')
    if type(config['seed']) is not int or config['seed'] < 0:
        raise ValueError('Seed must be a nonnegative integer.')
    if type(config['realizations']) is not int or not 1 <= config['realizations'] <= 100:
        raise ValueError('Select between 1 and 100 archived realizations.')
    batches = config['batch_ids']
    if (not isinstance(batches, list) or not batches or
            any(type(b) is not int or not 1 <= b <= 10 for b in batches) or len(set(batches)) != len(batches)):
        raise ValueError('Select unique archived batch_ids in 1..10.')
    layouts = config['layouts']
    if (not isinstance(layouts, list) or not layouts or any(l not in LAYOUTS for l in layouts)
            or len(set(layouts)) != len(layouts)):
        raise ValueError('Select unique existing layouts.')
    _nonnegative(config['device_sd_ns'], config['reference_sd_ns'], config['initial_offset_sd_ns'])
    update_grid(config['horizon_s'], REFERENCE_GRID_S)
    for key in ('rate_sd_ppm', 'intervals_s'):
        values = config[key]
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f'{key} requires a nonempty unique list.')
        _nonnegative(*values)
    for interval in config['intervals_s']:
        stride = interval / REFERENCE_GRID_S
        if round(stride) < 1 or not np.isclose(stride, round(stride), rtol=0, atol=1e-10):
            raise ValueError('Intervals must be positive multiples of the common 0.1 s grid.')
    return config


def load_inputs(config):
    """Read only the archived inputs, leaving old results untouched."""
    rows = []
    count = config['realizations']
    layout_ids = [list(LAYOUTS).index(name) for name in config['layouts']]
    for batch in config['batch_ids']:
        with np.load(ARCHIVE_DIR / f'batch_{batch:02d}.npz', allow_pickle=False) as archive:
            positions = _finite_array(archive['positions_m'], (100, 2), 'Archived positions')
            clock = _finite_array(archive['clock_z'], (100, 4), 'Archived offset draws')
            device = _finite_array(archive['receiver_z'], (100, 100, 4), 'Archived device draws')
            decoded = archive['decoded']
            if decoded.shape != (2, 100, 4) or decoded.dtype != bool:
                raise ValueError('Archived reception masks must be boolean with shape (2,100,4).')
            if np.any(positions < 0) or np.any(positions > 1000):
                raise ValueError('Archived positions must lie in the study area.')
            rows.append(dict(positions_m=positions, clock_z=clock[:count], device_z=device[:count],
                             decoded=decoded[layout_ids]))
    # Archived clocks are a single realization shared across batches.
    if any(not np.array_equal(rows[0]['clock_z'], row['clock_z']) for row in rows[1:]):
        raise ValueError('Archived batches must share the same clock realizations.')
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


def _rng(seed, stream, *indices):
    return np.random.default_rng(np.random.SeedSequence([seed, stream, *indices]))


def paired_observations(config, inputs):
    """Make all observations before fitting, with stable independently indexed streams.

    Result axes for corrected observations are batch, realization, layout, rate,
    interval, mode, position, relative gateway. Reference noise is independent
    per layout, shared across batches/packets within a realization's timeline.
    """
    data = dict(inputs)
    seed = config['seed']
    batches, realizations, positions = data['device_z'].shape[:3]
    layouts, rates, intervals = len(config['layouts']), len(config['rate_sd_ppm']), len(config['intervals_s'])
    grid = update_grid(config['horizon_s'], REFERENCE_GRID_S)
    times = np.stack([_rng(seed, 0, batch).uniform(0, config['horizon_s'], positions)
                      for batch in config['batch_ids']])
    rate_z = np.stack([_rng(seed, 1, r).standard_normal(4) for r in range(realizations)])
    reference_z = np.stack([
        np.stack([_rng(seed, 2, r, list(LAYOUTS).index(name)).standard_normal((len(grid), 4))
                  for name in config['layouts']]) for r in range(realizations)])
    index = np.zeros((batches, intervals, 2, positions), dtype=int)
    for b in range(batches):
        for i, interval in enumerate(config['intervals_s']):
            available = np.arange(0, len(grid), round(interval / REFERENCE_GRID_S))
            index[b, i, 0] = available[correction_indices(times[b], grid[available])]
    ages = times[:, None, None, :] - grid[index]
    device = np.empty((batches, realizations, layouts, rates, positions, 3))
    reference = np.empty((batches, realizations, layouts, rates, len(grid), 3))
    corrected = np.empty((batches, realizations, layouts, rates, intervals, 2, positions, 3))
    residual = np.empty_like(corrected)
    for b in range(batches):
        for r in range(realizations):
            offsets = data['clock_z'][b, r] * config['initial_offset_sd_ns'] * 1e-9
            for l, name in enumerate(config['layouts']):
                gateways = LAYOUTS[name]
                for s, rate_sd in enumerate(config['rate_sd_ppm']):
                    # These rates stay fixed across all update cycles and both modes.
                    clock_rates = rate_z[r] * rate_sd * 1e-6
                    device[b, r, l, s] = observe_tdoa(
                        data['positions_m'][b], gateways, times[b], offsets, clock_rates,
                        data['device_z'][b, r] * config['device_sd_ns'] * 1e-9)
                    reference[b, r, l, s] = observe_tdoa(
                        np.tile(REFERENCE_NODE_M, (len(grid), 1)), gateways, grid, offsets,
                        clock_rates, reference_z[r, l] * config['reference_sd_ns'] * 1e-9)
                    correction = estimate_relative_offsets(reference[b, r, l, s], gateways, REFERENCE_NODE_M)
                    for i in range(intervals):
                        for m in range(2):
                            # One noisy reference correction is reused until its next update.
                            selected = index[b, i, m]
                            corrected[b, r, l, s, i, m] = device[b, r, l, s] - correction[selected]
                            residual[b, r, l, s, i, m] = (
                                ages[b, i, m, :, None] * (clock_rates @ DIFFERENCES.T)
                                - reference_z[r, l, selected] @ DIFFERENCES.T * config['reference_sd_ns'] * 1e-9)
    data.update(times_s=times, rate_z=rate_z, reference_z=reference_z, update_times_s=grid,
                correction_index=index, age_s=ages, device_tdoa_s=device, reference_tdoa_s=reference,
                corrected_tdoa_s=corrected, relative_clock_error_s=residual,
                batch_ids=np.array(config['batch_ids']), realization_ids=np.arange(realizations),
                position_ids=np.arange(positions), layouts=np.array(config['layouts']), modes=np.array(MODES),
                rate_sd_ppm=np.array(config['rate_sd_ppm']), intervals_s=np.array(config['intervals_s']))
    return data


def fit_observations(config, data):
    shape = data['corrected_tdoa_s'].shape[:-1]
    positions = np.full(shape + (2,), np.nan)
    errors = np.full(shape, np.nan)
    valid = np.zeros(shape, dtype=bool)
    fit_count = 0
    for b in range(shape[0]):
        for r in range(shape[1]):
            for l, name in enumerate(config['layouts']):
                eligible = np.flatnonzero(data['decoded'][b, l].all(axis=-1))
                for s, rate_sd in enumerate(config['rate_sd_ppm']):
                    for i in range(shape[4]):
                        for m in range(2):
                            if m == 1 and i > 0:
                                # Initial-only observations/fits do not depend on comparison interval.
                                positions[b, r, l, s, i, m] = positions[b, r, l, s, 0, m]
                                errors[b, r, l, s, i, m] = errors[b, r, l, s, 0, m]
                                valid[b, r, l, s, i, m] = valid[b, r, l, s, 0, m]
                                continue
                            for p in eligible:
                                covariance = tdoa_covariance(config['device_sd_ns'], config['reference_sd_ns'],
                                                             rate_sd, data['age_s'][b, i, m, p])
                                estimate = estimate_position(LAYOUTS[name], data['corrected_tdoa_s'][b, r, l, s, i, m, p],
                                                             covariance)
                                fit_count += 1
                                if estimate.valid:
                                    positions[b, r, l, s, i, m, p] = estimate.position_m
                                    errors[b, r, l, s, i, m, p] = np.linalg.norm(estimate.position_m - data['positions_m'][b, p])
                                    valid[b, r, l, s, i, m, p] = True
    return dict(position_m=positions, errors_m=errors, valid=valid, fit_count=np.array(fit_count))


def run(config_path: Path, output_dir: Path) -> None:
    started = perf_counter()
    config = _read_config(config_path)
    output_dir = Path(output_dir)
    if output_dir.resolve().is_relative_to(ARCHIVE_DIR.resolve()):
        raise ValueError('Outputs must be outside the source archive.')
    if output_dir.exists():
        raise FileExistsError(f'Refusing existing output directory: {output_dir}')
    inputs = load_inputs(config)
    output_dir.mkdir(parents=True, exist_ok=False)
    metadata = dict(config, schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                    source_archive=str(ARCHIVE_DIR), realization_ids=list(range(config['realizations'])),
                    position_ids=list(range(100)), solver=asdict(SolverConfig()),
                    versions=dict(python=sys.version.split()[0], numpy=version('numpy'),
                                  scipy=version('scipy'), matplotlib=version('matplotlib')))
    (output_dir / 'config.json').write_text(json.dumps(metadata, indent=2) + '\n')
    data = paired_observations(config, inputs)
    data.update(timing_diagnostics(config, data))
    fit_started = perf_counter()
    data.update(fit_observations(config, data))
    data['fit_elapsed_s'] = np.array(perf_counter() - fit_started)
    data['elapsed_s'] = np.array(perf_counter() - started)
    np.savez_compressed(output_dir / 'raw_results.npz', **data)
    # This marker certifies raw-data completion; reports can be regenerated independently.
    (output_dir / 'complete.json').write_text(json.dumps(dict(
        schema_version=1, run_label=config['run_label'], elapsed_s=perf_counter() - started,
        fit_count=int(data['fit_count'])), indent=2) + '\n')
    write_report(output_dir)


def timing_diagnostics(config, data):
    """Clock-only diagnostics at five phases, retaining each signed relative error.

    RMS and absolute p95 pool the shared realization/update samples, without
    treating repetitions across positions or batches as independent clocks.
    Arrays use layout, rate, interval, mode, phase, relative-gateway axes.
    """
    phases = np.array([0., .25, .5, .75, np.nextafter(1., 0.)])
    shape = (len(config['layouts']), len(config['rate_sd_ppm']), len(config['intervals_s']), 2, 5, 3)
    rms, p95 = np.empty(shape), np.empty(shape)
    ages = np.empty((len(config['intervals_s']), 2, 5))
    grid = data['update_times_s']
    for i, interval in enumerate(config['intervals_s']):
        for m in range(2):
            ages[i, m] = phases * (interval if m == 0 else config['horizon_s'])
            events = np.arange(0, len(grid), round(interval / REFERENCE_GRID_S)) if m == 0 else np.array([0])
            for l in range(len(config['layouts'])):
                reference = data['reference_z'][:, l, events] @ DIFFERENCES.T * config['reference_sd_ns'] * 1e-9
                for s, rate_sd in enumerate(config['rate_sd_ppm']):
                    relative_rate = data['rate_z'] @ DIFFERENCES.T * rate_sd * 1e-6
                    for phase, age in enumerate(ages[i, m]):
                        # Work in grid ticks so subtraction in seconds cannot drop a full final cycle.
                        horizon_ticks = config['horizon_s'] * 10
                        age_ticks = phases[phase] * (round(interval * 10) if m == 0 else horizon_ticks)
                        available = age_ticks < horizon_ticks - events
                        if not np.any(available):
                            rms[l, s, i, m, phase] = np.nan
                            p95[l, s, i, m, phase] = np.nan
                            continue
                        samples = relative_rate[:, None, :] * age - reference[:, available]
                        rms[l, s, i, m, phase] = np.sqrt(np.mean(samples**2, axis=(0, 1)))
                        p95[l, s, i, m, phase] = np.percentile(np.abs(samples), 95, axis=(0, 1))
    return dict(timing_phase=phases, timing_age_s=ages, timing_rms_s=rms, timing_p95_abs_s=p95)


def summarize_results(config, data):
    """Pool counts before dividing; failed eligible fits remain in denominators."""
    errors, valid = data['errors_m'], data['valid']
    eligible = data['decoded'].all(axis=-1)
    if np.any(valid & ~eligible[:, None, :, None, None, None, :]):
        raise ValueError('A reception-ineligible observation cannot have a valid fit.')
    if np.any(~np.isfinite(errors[valid])) or np.any(errors[valid] < 0):
        raise ValueError('Valid fits must have finite nonnegative position errors.')
    rows = []
    realizations = errors.shape[1]
    for l, layout in enumerate(config['layouts']):
        for s, rate_sd in enumerate(config['rate_sd_ppm']):
            for i, interval in enumerate(config['intervals_s']):
                # Both modes use the PERIODIC phase mask, including initial-only comparisons.
                ticks = round(interval * 10)
                event = data['correction_index'][:, i, 0]
                times = data['times_s']
                # Integer hundredths give the inclusive decimal cutoff without age/interval rounding.
                cutoff = (event * 10 + 9 * ticks) / 100
                next_update = (event + ticks) / 10
                for window, mask in (('whole_interval', np.ones_like(times, dtype=bool)),
                                     ('final_tenth', (times >= cutoff) & (times < next_update))):
                    all_attempts = int(mask.sum()) * realizations
                    eligible_attempts = int((mask & eligible[:, l]).sum()) * realizations
                    for m, mode in enumerate(MODES):
                        case_valid = valid[:, :, l, s, i, m] & mask[:, None, :]
                        failures = eligible_attempts - int(case_valid.sum())
                        for target in (100, 500):
                            hits = int(np.count_nonzero(case_valid & (errors[:, :, l, s, i, m] <= target)))
                            for population, attempts in (('all_uplinks', all_attempts),
                                                         ('four_gateway_uplinks', eligible_attempts)):
                                rows.append(dict(run_label=config['run_label'], batches=errors.shape[0],
                                    unique_positions=int(np.prod((errors.shape[0], errors.shape[-1]))),
                                    realizations=realizations, layout=layout, rate_sd_ppm=rate_sd,
                                    interval_s=interval, mode=mode, target_m=target, time_window=window,
                                    population=population, attempts=attempts, successes=hits,
                                    reception_ineligible=all_attempts - eligible_attempts,
                                    eligible_solver_failures=failures,
                                    success_pct=100 * hits / attempts if attempts else None))
    return rows


def _plot_reports(output_dir, config, data, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    exploratory = 'Exploratory ' if config['run_label'] != 'research' else ''
    sample = (f"{config['run_label']}: {len(config['batch_ids'])} batch(es), "
              f"{config['realizations']} realizations; descriptive reused samples")
    styles = ('-', '--', '-.', ':')
    colors = ('#0072B2', '#D55E00', '#009E73')
    nrates, nlayouts = len(config['rate_sd_ppm']), len(config['layouts'])
    # Narrow stability configs still need room for the descriptive title and shared legend.
    fig, axes = plt.subplots(2 * nlayouts, nrates, squeeze=False, figsize=(max(12, 5 * nrates), 3.2 * 2 * nlayouts))
    for l, layout in enumerate(config['layouts']):
        for s, rate in enumerate(config['rate_sd_ppm']):
            for metric, key in enumerate(('timing_rms_s', 'timing_p95_abs_s')):
                ax = axes[2 * l + metric, s]
                for i, interval in enumerate(config['intervals_s']):
                    for gateway in range(3):
                        ax.plot(data['timing_age_s'][i, 0], data[key][l, s, i, 0, :, gateway] * 1e9,
                                color=colors[gateway], linestyle=styles[i % len(styles)], linewidth=1.5)
                for gateway in range(3):
                    ax.plot(data['timing_age_s'][0, 1], data[key][l, s, 0, 1, :, gateway] * 1e9,
                            color=colors[gateway], linestyle=':', linewidth=1.7)
                ax.set_xscale('symlog', linthresh=.025)
                # Linear ticks make the narrow zero-rate noise range readable in ns.
                if rate > 0:
                    ax.set_yscale('symlog', linthresh=1.)
                ax.set_title(f'{layout.replace("_", " ")} · rate SD {rate:g} ppm')
                ax.set_ylabel(('RMS' if metric == 0 else '95th percentile |error|') + ' (ns)')
                ax.set_xlabel('Age since selected calibration (s)')
                ax.grid(alpha=.25)
    handles = [Line2D([], [], color=colors[g], label=f'gateway {g+1} − gateway 0') for g in range(3)]
    handles += [Line2D([], [], color='0.25', linestyle=styles[i % len(styles)], label=f'periodic {interval:g} s')
                for i, interval in enumerate(config['intervals_s'])]
    handles += [Line2D([], [], color='0.25', linestyle=':', label='initial only: age since time zero')]
    fig.suptitle(f'{exploratory}relative clock error (excludes device noise)\n{sample}', y=.998)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .955), ncol=3 if nrates < 3 else 4)
    fig.tight_layout(rect=(0, 0, 1, .90))
    for suffix in ('png', 'pdf'):
        fig.savefig(output_dir / f'timing_vs_age.{suffix}', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2 * nlayouts, 2, squeeze=False, figsize=(12, 3.3 * 2 * nlayouts))
    rate_colors = plt.get_cmap('tab10')
    # Distinct markers also identify modes when a narrowed config has only one interval.
    markers = {('periodic', 'whole_interval'): 'o', ('periodic', 'final_tenth'): 'x',
               ('initial_only', 'whole_interval'): 's', ('initial_only', 'final_tenth'): '+'}
    for l, layout in enumerate(config['layouts']):
        for target_index, target in enumerate((100, 500)):
            for population_index, population in enumerate(('all_uplinks', 'four_gateway_uplinks')):
                ax = axes[2 * l + target_index, population_index]
                for s, rate in enumerate(config['rate_sd_ppm']):
                    for mode in MODES:
                        for window in ('whole_interval', 'final_tenth'):
                            selected = [r for r in rows if r['layout'] == layout and r['target_m'] == target
                                        and r['population'] == population and r['rate_sd_ppm'] == rate
                                        and r['mode'] == mode and r['time_window'] == window]
                            selected.sort(key=lambda r: r['interval_s'])
                            ax.plot([r['interval_s'] for r in selected],
                                    [np.nan if r['success_pct'] is None else r['success_pct'] for r in selected],
                                    color=rate_colors(s), linestyle='-' if mode == 'periodic' else '--',
                                    marker=markers[mode, window],
                                    alpha=1. if window == 'whole_interval' else .55)
                ax.axhline(95, color='.6', linestyle=':', linewidth=.8)
                ax.set_xscale('log')
                # Empty conditional populations have no finite y data to autoscale x.
                ax.set_xlim(min(config['intervals_s']) / 1.25, max(config['intervals_s']) * 1.25)
                ax.set_ylim(-2, 102)
                ax.set_xticks(config['intervals_s'], [f'{v:g}' for v in config['intervals_s']])
                ax.set_title(f'{layout.replace("_", " ")} · ≤{target} m · ' +
                             ('all uplinks' if population_index == 0 else 'four-gateway uplinks'))
                ax.set_xlabel('Periodic comparison interval (s)')
                ax.set_ylabel('Success (%)')
                ax.grid(alpha=.25)
    handles = [Line2D([], [], color=rate_colors(s), label=f'{rate:g} ppm')
               for s, rate in enumerate(config['rate_sd_ppm'])]
    handles += [Line2D([], [], color='.25', linestyle='-' if mode == 'periodic' else '--',
                      marker=markers[mode, window],
                      label=f'{mode.replace("_", " ")} · {"whole interval" if window == "whole_interval" else "final tenth"}')
                for mode in MODES for window in ('whole_interval', 'final_tenth')]
    fig.suptitle(f'{exploratory}localization success\n{sample}', y=.998)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .955), ncol=4)
    fig.tight_layout(rect=(0, 0, 1, .90))
    for suffix in ('png', 'pdf'):
        fig.savefig(output_dir / f'success_vs_interval.{suffix}', dpi=160)
    plt.close(fig)


def write_report(output_dir: Path) -> None:
    output_dir = Path(output_dir)
    if not all((output_dir / name).is_file() for name in ('complete.json', 'config.json', 'raw_results.npz')):
        raise ValueError('Reports require complete raw outputs and their completion marker.')
    marker = json.loads((output_dir / 'complete.json').read_text())
    config = json.loads((output_dir / 'config.json').read_text())
    if marker.get('schema_version') != 1 or marker.get('run_label') != config['run_label']:
        raise ValueError('Invalid completion marker.')
    with np.load(output_dir / 'raw_results.npz', allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    rows = summarize_results(config, data)
    with (output_dir / 'results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _plot_reports(output_dir, config, data, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.report_only:
        if args.config is not None:
            parser.error('--report-only reads the saved config; omit --config.')
        write_report(args.out)
    else:
        if args.config is None:
            parser.error('--config is required for a new run.')
        run(args.config, args.out)


if __name__ == '__main__':
    main()
