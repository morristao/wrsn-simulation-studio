"""Validation shared by HTTP and saved-profile startup (no database imports)."""
import math

FIELDS = ('name', 'description', 'seed', 'horizon', 'edge_budget', 'interval')
DEFAULTS = dict(description='', seed=603, horizon=30000.0, edge_budget=2048, interval=0.2)


def validate_settings(data, *, update=False):
    if not isinstance(data, dict):
        raise ValueError('設定必須是 JSON object')
    allowed = set(FIELDS) | ({'version'} if update else set())
    if set(data) - allowed:
        raise ValueError('含有不支援的欄位')
    required = set(FIELDS) | {'version'} if update else {'name'}
    if required - set(data):
        raise ValueError('缺少必要欄位：' + ', '.join(sorted(required - set(data))))
    result = {**DEFAULTS, **data}
    if not isinstance(result['name'], str) or not 1 <= len(result['name'].strip()) <= 100:
        raise ValueError('名稱必須為 1–100 字元')
    result['name'] = result['name'].strip()
    if not isinstance(result['description'], str) or len(result['description']) > 2000:
        raise ValueError('說明最多 2000 字元')
    for key, low, high in [('seed', 0, 4294967295), ('edge_budget', 1, 2147483647)]:
        value = result[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f'{key} 必須是 {low}–{high} 的整數')
    for key in ('horizon', 'interval'):
        value = result[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} 必須為有限正數')
        result[key] = float(value)
    if update and (type(result['version']) is not int or not 1 <= result['version'] <= 2147483647):
        raise ValueError('version 必須為正整數')
    return result
