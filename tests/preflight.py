"""Verify the release offline. No database calls, model loading or fitting."""
import argparse
import ast
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import compact_contract as web
from model_identity import validate_model_spec


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def parse(path):
    return json.loads(read(path))


def check(ok, label):
    if not ok:
        raise ValueError(f"Mismatch in {label}")


def assignments(path):
    values = {}
    for item in ast.parse(read(ROOT / 'scripts' / path)).body:
        if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name):
            try:
                values[item.targets[0].id] = ast.literal_eval(item.value)
            except (TypeError, ValueError):
                continue
    return values


def registry_names():
    module = ast.parse(read(ROOT / 'pipeline/modeling.py'))
    fn = next(x for x in module.body if getattr(x, 'name', '') == 'get_models_and_grid')
    grid = next(x.value for x in fn.body if isinstance(x, ast.Assign))
    names = set()
    for key, entry in zip(grid.keys, grid.values):
        ix = [k.value for k in entry.keys].index('param_grid')
        parameters = ast.literal_eval(entry.values[ix])
        fields = sorted(parameters)
        for values in itertools.product(*(parameters[k] for k in fields)):
            label = ','.join(f"{k}={v}" for k, v in zip(fields, values))
            names.add(key.value + (f"({label})" if label else ""))
    check(len(grid.keys) == 14 and len(names) == 211, 'algorithm registry')
    check(sum(math.comb(len(grid.keys), i) for i in [1, 2, 3]) == 469, 'combination count')
    return names


def check_release():
    for line in read(ROOT / 'SHA256SUMS').splitlines():
        digest, name = line.split('  ', 1)
        file = (ROOT / name).resolve()
        check(ROOT in file.parents, 'source path')
        check(hashlib.sha256(file.read_bytes()).hexdigest() == digest, name)
    for name, info in parse(ROOT / "config/provenance.json").items():
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == info["release_sha256"], name)
    for root in ['scripts', 'pipeline', 'tests']:
        for file in (ROOT / root).glob('*.py'):
            compile(read(file), str(file), 'exec')
    sqls = list((ROOT / 'sql').rglob('*.sql'))
    check(len(sqls) == 14, 'query count')
    for file in sqls:
        sql = re.sub(r'(?m)^\s*\\(?:set|if|else|endif)\b[^\n]*', '', read(file))
        sql = re.sub(r'--[^\n]*|/\*.*?\*/', '', sql, flags=re.S).strip()
        check(re.match(r'(?i)BEGIN(?:\s+TRANSACTION)?\s+READ\s+ONLY\b', sql), file)
        check(not re.search(r'(?im)^\s*(ALTER|CREATE|DROP|GRANT|REVOKE|TRUNCATE|INSERT|UPDATE|DELETE|COPY)\b', sql), file)
    print(f"PASS  Source checksums, syntax and {len(sqls)} read-only query declarations")


def static_models(spec, names):
    main = assignments('run_hypofibrinogenemia_acidemia_template.py')
    add = assignments('run_hypofibrinogenemia_additional_analyses.py')
    check([main[k] for k in ['SEED', 'FOLDS', 'LASSO_FOLDS', 'LASSO_LAMBDAS', 'COMPACT_N']] ==
          [42, 5, 10, 100, 13], 'development constants')
    check(len(set(main['ALL_FEATURES']) - {'temperature'}) == 26, 'candidate predictors')
    for size, n, field in [('compact', 13, 'MINI_FEATURES'), ('full', 24, 'FULL_FEATURES')]:
        ref = spec[size]
        check(len(set(ref['features'])) == n and ref['features'] == add[field], field)
        check(len(ref['locked_components']) == 3 and set(ref['locked_components']) <= names, size)
        check(0 < ref['locked_threshold'] < 1, size)
    c = spec['compact']
    check(set(c['features']) <= set(spec['full']['features']), 'nested selection')
    check(c['features'] == list(web.FEATURES) and c['locked_components'] == web.COMPONENTS, 'calculator')
    check(c['reference_sha256'] == web.MODEL_SHA and c['locked_threshold'] == web.THRESHOLD, 'model identity')
    web.check_ranges()
    js = read(ROOT / 'scripts/static/app.js')
    check(json.loads(re.search(r'const INPUT_ORDER = (.*?);', js).group(1)) == c['features'], 'input order')
    check(web.MODEL_SHA in js and web.MODEL_VERSION in js, 'web version')
    sites = assignments('audit_hospital_intake_20261125.py')
    check(len(sites['HEADER']) == 13, 'hospital input columns')
    tree = ast.parse(read(ROOT / 'scripts/audit_hospital_intake_20261125.py'))
    site_dict = next(x.value for x in tree.body if isinstance(x, ast.Assign) and x.targets[0].id == 'SITES')
    check(len(site_dict.keys) == 2, 'hospital layouts')
    for site in site_dict.values:
        fields = {k.value: ast.literal_eval(v) for k, v in zip(site.keys,site.values) if k.value != 'scales'}
        columns = set(fields['columns'])
        check(len(columns) == 13 and not columns.intersection(fields[k] for k in ('id','age','time','outcome')), 'hospital mapping')
    print("PASS  26 candidates, 211 configurations, 14 groups, 469 combinations per predictor set")
    print("PASS  13 and 24 predictors, selected components, both site maps and local calculator")


def check_rankings(root, spec, names):
    for size, ref in spec.items():
        folder = root / size
        for file in ('development_lock_metadata.json', 'locked_model_metadata.json'):
            current = parse(folder / file)
            validate_model_spec(size, current)
            for k, value in ref.items():
                if k == 'reference_sha256':
                    continue
                if k == 'locked_threshold':
                    check(math.isclose(current[k], value, rel_tol=0, abs_tol=1e-12), size + ' threshold')
                else:
                    check(current[k] == value, size + ' ' + k)
        def labels(suffix):
            with (folder / ('development_only_' + suffix + '.csv')).open(encoding='utf-8-sig', newline='') as f:
                return [r['name'] for r in csv.DictReader(f)]
        candidates = labels('candidate_ranking')
        winners = labels('family_winners')
        ensembles = labels('ensemble_ranking')
        check(len(candidates) == 211 and set(candidates) == names, size + ' candidates')
        check(len(winners) == 14 and set(winners) <= names, size + ' winners')
        check(len(set(ensembles)) == 469 and ensembles[0] == ' + '.join(ref['locked_components']), size + ' ranking')
        check(set(ref['locked_components']) <= set(winners), size + ' component selection')
    print("PASS  Both archived development rankings, specifications and thresholds")


def check_meta(file):
    from serve_legacy import feature_metadata, POLICY_HASH
    data = parse(file)
    for key, expected in parse(ROOT / "config/web_identity.json").items():
        check(data[key] == expected, key)
    check(data['features'] == feature_metadata(), '13 input definitions')
    check(data['threshold'] == web.THRESHOLD and data['components'] == web.COMPONENTS, 'deployed ensemble')
    check(data['source_model_sha256'] == web.MODEL_SHA, 'source digest')
    check(data['input_contract_sha256'] == web.RANGE_SHA, 'range digest')
    check(data['input_policy_sha256'] == POLICY_HASH, 'input policy digest')
    print("PASS  Public calculator metadata, input definitions and deployment fingerprints")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, help='Local directory containing compact and full aggregate outputs')
    parser.add_argument('--web-meta', type=Path, help='Locally saved public calculator metadata response')
    args = parser.parse_args()
    check_release()
    spec = parse(ROOT / 'config/reference.json')
    names = registry_names()
    static_models(spec, names)
    if args.development:
        check_rankings(args.development, spec, names)
    if args.web_meta:
        check_meta(args.web_meta)

