from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

SCHEMA_VERSION = "v1"

SPECTRAL_BANDS: list[str] = [
    'Blue', 'Green', 'Red', 'RE1', 'RE2', 'RE3', 'NIR', 'RE4', 'SWIR1', 'SWIR2',
]
N_TIME = 36
TIME_STEPS: list[str] = [f't{i:02d}' for i in range(1, N_TIME + 1)]

STATIC_COLS:  list[str] = ['elevation', 'landform_class',
                            'soil_ph', 'soil_oc', 'soil_texture']
CLIMATE_VARS: list[str] = ['mean_air_temp', 'total_precip', 'surface_solar_rad']

CLIMATE_COLS:  list[str] = [f'{v}_{t}' for v in CLIMATE_VARS for t in TIME_STEPS]
SPECTRAL_COLS: list[str] = [f'{b}_{t}' for b in SPECTRAL_BANDS for t in TIME_STEPS]
VALID_COLS:    list[str] = [f'valid_{t}' for t in TIME_STEPS]

META_COLS_KEPT:    list[str] = ['sample_id', 'label', '.geo']
META_COLS_DROP:    list[str] = ['system:index', 'dummy', 'rand']

CLASS_MAPS: dict[str, dict[int, str]] = {
    'Arkansas':   {0: 'Soybeans', 1: 'Rice',  2: 'Corn', 3: 'Cotton',     4: 'Others'},
    'California': {0: 'Grapes',   1: 'Rice',  2: 'Alfalfa', 3: 'Almonds',
                   4: 'Pistachios', 5: 'Others'},
}

CHUNK_RANGES: dict[int, tuple[int, int]] = {1: (1, 12), 2: (13, 24), 3: (25, 36)}

EXPECTED_ROWS_PER_FILE = 10_000

def chunk_time_steps(chunk_id: int) -> list[str]:
    a, b = CHUNK_RANGES[chunk_id]
    return [f't{i:02d}' for i in range(a, b + 1)]

def chunk_expected_data_cols(chunk_id: int) -> list[str]:
    ts = chunk_time_steps(chunk_id)
    spec = [f'{b}_{t}' for b in SPECTRAL_BANDS for t in ts]
    val  = [f'valid_{t}' for t in ts]
    return spec + val

def setup_logging(verbose: bool = True) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = '%(asctime)s | %(levelname)-7s | %(message)s'
    logging.basicConfig(level=level, format=fmt, datefmt='%H:%M:%S',
                         handlers=[logging.StreamHandler(sys.stdout)],
                         force=True)

log = logging.getLogger('anis')

@dataclass
class ValidationIssue:
    severity: str
    location: str
    message:  str

    def __str__(self) -> str:
        return f'[{self.severity.upper():7s}] {self.location}: {self.message}'

@dataclass
class StateReport:
    state: str
    n_chunk1: int = 0
    n_chunk2: int = 0
    n_chunk3: int = 0
    n_env:    int = 0
    n_merged: int = 0
    class_counts: dict[int, int] = field(default_factory=dict)
    output_files: list[str] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)

    def add_issue(self, severity: str, location: str, message: str) -> None:
        issue = ValidationIssue(severity=severity, location=location, message=message)
        self.issues.append(issue)
        getattr(log, 'warning' if severity == 'warning' else 'error')(str(issue))

    @property
    def has_errors(self) -> bool:
        return any(i.severity == 'error' for i in self.issues)

def validate_columns(df: pd.DataFrame, required: Iterable[str],
                       location: str, report: StateReport) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        report.add_issue('error', location,
                          f'missing {len(missing)} required column(s): '
                          f'{missing[:6]}{" ..." if len(missing) > 6 else ""}')

def validate_sample_id(df: pd.DataFrame, location: str,
                        report: StateReport) -> None:
    if 'sample_id' not in df.columns:
        report.add_issue('error', location, "no 'sample_id' column")
        return
    n_null = df['sample_id'].isna().sum()
    if n_null:
        report.add_issue('error', location, f"{n_null} null sample_id")
    n_dup = int(df['sample_id'].duplicated().sum())
    if n_dup:
        report.add_issue('error', location, f"{n_dup} duplicated sample_id")

def validate_row_count(df: pd.DataFrame, expected: int,
                         location: str, report: StateReport,
                         strict: bool = True) -> None:
    actual = len(df)
    if actual == expected:
        return
    sev = 'error' if strict else 'warning'
    report.add_issue(sev, location, f'{actual} rows, expected {expected}')

def validate_spectral_ranges(df: pd.DataFrame, location: str,
                                report: StateReport) -> None:
    spec_cols_in_df = [c for c in df.columns
                        if any(c.startswith(b + '_') for b in SPECTRAL_BANDS)]
    if not spec_cols_in_df:
        return
    arr  = df[spec_cols_in_df].values
    valid = ~np.isnan(arr)
    if valid.sum() == 0:
        report.add_issue('error', location, 'all spectral values are NaN')
        return
    n_neg     = int((arr[valid] < -0.01).sum())
    n_extreme = int((arr[valid] >  3.00).sum())
    if n_neg:
        report.add_issue('error', location, f'{n_neg} negative spectral values')
    if n_extreme:
        report.add_issue('warning', location,
                         f'{n_extreme} spectral values > 3.0 (possible saturation)')

def validate_class_distribution(df: pd.DataFrame, state: str,
                                   report: StateReport,
                                   tol_min: float = 0.05) -> None:
    expected_classes = set(CLASS_MAPS[state].keys())
    present_classes  = set(df['label'].unique().tolist())
    missing = expected_classes - present_classes
    if missing:
        report.add_issue('error', f'{state}/labels',
                          f'missing class(es): {sorted(missing)}')

    counts = df['label'].value_counts().sort_index().to_dict()
    report.class_counts = {int(k): int(v) for k, v in counts.items()}
    n = len(df)
    for cls in present_classes:
        share = counts.get(cls, 0) / n
        if share < tol_min:
            name = CLASS_MAPS[state].get(int(cls), '??')
            report.add_issue(
                'warning', f'{state}/labels',
                f'class {cls} ({name}) heavily under-represented '
                f'({counts[cls]}/{n} = {100*share:.1f}%)')

def load_csv(path: Path, location: str, report: StateReport) -> pd.DataFrame:
    if not path.exists():
        report.add_issue('error', location, f'file not found: {path}')
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        log.debug(f'loaded {path.name}: {df.shape}')
        return df
    except Exception as e:
        report.add_issue('error', location, f'read failure: {e}')
        return pd.DataFrame()

def drop_housekeeping(df: pd.DataFrame, drop_label_geo: bool) -> pd.DataFrame:
    cols = list(META_COLS_DROP)
    if drop_label_geo:
        cols += ['.geo', 'label']
    to_drop = [c for c in cols if c in df.columns]
    return df.drop(columns=to_drop)

def merge_chunks(df_c1: pd.DataFrame, df_c2: pd.DataFrame, df_c3: pd.DataFrame,
                  state: str, report: StateReport) -> pd.DataFrame:

    c1 = drop_housekeeping(df_c1, drop_label_geo=False)
    c2 = drop_housekeeping(df_c2, drop_label_geo=True)
    c3 = drop_housekeeping(df_c3, drop_label_geo=True)

    merged = c1.merge(c2, on='sample_id', how='inner') \
                .merge(c3, on='sample_id', how='inner')
    log.info(f'  merged 3 S2 chunks: {merged.shape[0]} rows x {merged.shape[1]} cols')

    expected = set(META_COLS_KEPT) | set(SPECTRAL_COLS) | set(VALID_COLS)
    actual = set(merged.columns)
    missing = expected - actual
    if missing:
        report.add_issue('error', f'{state}/merged-s2',
                          f'missing {len(missing)} expected column(s) '
                          f'after S2 merge: {sorted(missing)[:6]}')
    return merged

def build_env_output(df_env: pd.DataFrame, df_c1: pd.DataFrame) -> pd.DataFrame:
    env_clean = drop_housekeeping(df_env, drop_label_geo=True)
    meta = df_c1[['sample_id', '.geo', 'label']]
    return env_clean.merge(meta, on='sample_id', how='inner')

def process_state(state: str, input_dir: Path, output_dir: Path,
                    strict: bool) -> StateReport:
    log.info(f'--- {state.upper()} ---')
    report = StateReport(state=state)

    chunk_paths = {
        i: input_dir / f'MCTNet_{state}_2021_t'
                       f'{CHUNK_RANGES[i][0]:02d}_t{CHUNK_RANGES[i][1]:02d}'
                       f'_Final10k.csv'
        for i in CHUNK_RANGES
    }
    env_path = input_dir / f'MCTNet_{state}_2021_Env_Covariates_Final10k.csv'

    dfs = {i: load_csv(chunk_paths[i], f'{state}/chunk{i}', report)
            for i in CHUNK_RANGES}
    df_env = load_csv(env_path, f'{state}/env', report)

    if report.has_errors:
        log.error(f'{state}: aborting due to load failure')
        return report

    report.n_chunk1 = len(dfs[1])
    report.n_chunk2 = len(dfs[2])
    report.n_chunk3 = len(dfs[3])
    report.n_env    = len(df_env)
    log.info(f'  loaded chunk1={report.n_chunk1}  chunk2={report.n_chunk2}  '
              f'chunk3={report.n_chunk3}  env={report.n_env} rows')

    for i, df in dfs.items():
        loc = f'{state}/chunk{i}'
        validate_row_count(df, EXPECTED_ROWS_PER_FILE, loc, report, strict=strict)
        validate_sample_id(df, loc, report)
        required = ['sample_id'] + chunk_expected_data_cols(i)
        if i == 1:
            required += ['label', '.geo']
        validate_columns(df, required, loc, report)

    validate_row_count(df_env, EXPECTED_ROWS_PER_FILE, f'{state}/env', report,
                          strict=strict)
    validate_sample_id(df_env, f'{state}/env', report)
    validate_columns(df_env, ['sample_id'] + STATIC_COLS + CLIMATE_COLS,
                      f'{state}/env', report)

    if report.has_errors and strict:
        log.error(f'{state}: aborting due to validation errors (strict mode)')
        return report

    df_s2 = merge_chunks(dfs[1], dfs[2], dfs[3], state, report)
    report.n_merged = len(df_s2)

    validate_spectral_ranges(df_s2, f'{state}/merged-s2', report)

    df_full = df_s2.merge(drop_housekeeping(df_env, drop_label_geo=True),
                          on='sample_id', how='inner')
    if len(df_full) != EXPECTED_ROWS_PER_FILE:
        report.add_issue(
            'error' if strict else 'warning', f'{state}/full-join',
            f'{len(df_full)} rows after S2+env join, '
            f'expected {EXPECTED_ROWS_PER_FILE}')

    validate_class_distribution(df_s2, state, report)

    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = output_dir / f'MCTNet_{state}_2021_Base_Merged.csv'
    env_path_out = output_dir / f'MCTNet_{state}_2021_Env_Merged.csv'
    df_env_out = build_env_output(df_env, dfs[1])

    df_s2.to_csv(base_path, index=False)
    df_env_out.to_csv(env_path_out, index=False)
    report.output_files = [str(base_path.name), str(env_path_out.name)]

    log.info(f'  wrote {base_path.name}  ({df_s2.shape[0]} rows x '
              f'{df_s2.shape[1]} cols)')
    log.info(f'  wrote {env_path_out.name}  ({df_env_out.shape[0]} rows x '
              f'{df_env_out.shape[1]} cols)')

    log.info('  class distribution:')
    for cid, cname in CLASS_MAPS[state].items():
        n = report.class_counts.get(int(cid), 0)
        log.info(f'    {cid} {cname:<12s} {n:>5d} ({100*n/len(df_s2):.1f}%)')

    return report

def write_manifest(reports: list[StateReport], output_dir: Path,
                     args: argparse.Namespace) -> Path:
    manifest = {
        'schema_version': SCHEMA_VERSION,
        'pipeline_step':  '04_merge_validate.py (step 4 / 4)',
        'arguments':      {k: str(v) for k, v in vars(args).items()},
        'states':         [],
    }
    for r in reports:
        d = asdict(r)
        d['issues'] = [str(i) for i in r.issues]
        manifest['states'].append(d)

    out = output_dir / 'manifest.json'
    out.write_text(json.dumps(manifest, indent=2))
    log.info(f'wrote manifest -> {out}')
    return out

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='MCTNet pipeline step 4: merge GEE chunks, validate '
                     'against the pipeline schema, and export training-ready '
                     'CSVs with a JSON manifest.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--input-dir',   type=Path, default=Path('.'),
                   help='directory containing the 8 GEE-exported CSVs')
    p.add_argument('--output-dir',  type=Path, default=Path('.'),
                   help='directory where merged CSVs and manifest are written')
    p.add_argument('--states',      nargs='+', default=['Arkansas', 'California'],
                   choices=list(CLASS_MAPS.keys()),
                   help='states to process')
    p.add_argument('--strict', action='store_true',
                   help='treat row-count mismatches and join misalignments '
                        'as errors instead of warnings')
    p.add_argument('--quiet', action='store_true', help='reduce log verbosity')
    return p.parse_args()

def main() -> int:
    args = parse_args()
    setup_logging(verbose=not args.quiet)

    log.info(f'MCTNet preprocessing — schema {SCHEMA_VERSION}')
    log.info(f'input  : {args.input_dir.resolve()}')
    log.info(f'output : {args.output_dir.resolve()}')
    log.info(f'states : {args.states}')
    log.info(f'strict : {args.strict}\n')

    reports: list[StateReport] = []
    for state in args.states:
        reports.append(process_state(state, args.input_dir, args.output_dir,
                                       strict=args.strict))
        log.info('')

    write_manifest(reports, args.output_dir, args)

    n_err = sum(len([i for i in r.issues if i.severity == 'error'])
                  for r in reports)
    n_warn = sum(len([i for i in r.issues if i.severity == 'warning'])
                  for r in reports)
    log.info(f'done. {n_err} error(s), {n_warn} warning(s).')

    return 0 if n_err == 0 else 1

if __name__ == '__main__':
    sys.exit(main())
