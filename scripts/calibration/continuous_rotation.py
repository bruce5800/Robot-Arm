"""Pure offline modulo encoder tracking; no device access or physical braking.

Counts are relative to the first sample, NOT a measurement of pre-existing cable
winding. A powered executor must establish an unwound reference and validate its
actual cross-zero command path before using this helper.
"""
PERIOD = 4096
POLICY = {
    'period_ticks': PERIOD,
    'max_net_from_reference_ticks': PERIOD,
    'max_directional_excursion_ticks': PERIOD,
    'reversal_hysteresis_ticks': 32,
    'max_sample_step_ticks': 512,
    'max_sample_gap_ms': 250,
    'warning_ticks': 3072,
    'requires_manual_unwound_reference': True,
    'powered_cross_zero_execution_verified': False,
}


def shortest_delta(previous, current):
    if any(type(q) is not int or not 0 <= q < PERIOD for q in (previous, current)):
        raise ValueError('ID5模角读数无效')
    delta = (current - previous + PERIOD // 2) % PERIOD - PERIOD // 2
    if abs(delta) == PERIOD // 2:
        raise ValueError('ID5半圈跳变方向不确定，停止计数')
    return delta


class RotationTracker:
    def __init__(self):
        self.previous_raw = self.previous_ns = None
        self.reference_raw = None
        self.offset = self.minimum = self.maximum = 0
        self.direction = self.run_origin = self.extreme = 0
        self.directional_excursion = self.maximum_directional_excursion = 0
        self.wrap_events = 0
        self.fault = None

    def add(self, raw, timestamp_ns):
        if self.fault:
            raise ValueError('ID5计数已失效，不能通过继续读取恢复：' + self.fault)
        try:
            if type(raw) is not int or not 0 <= raw < PERIOD or type(timestamp_ns) is not int or timestamp_ns < 0:
                raise ValueError('ID5读数或时间戳无效')
            if self.previous_raw is None:
                self.reference_raw = self.previous_raw = raw
                self.previous_ns = timestamp_ns
                return
            gap = timestamp_ns - self.previous_ns
            if not 0 < gap <= POLICY['max_sample_gap_ms'] * 1e6:
                raise ValueError('ID5采样断档/时间异常，无法可靠推算转数')
            delta = shortest_delta(self.previous_raw, raw)
            if abs(delta) > POLICY['max_sample_step_ticks']:
                raise ValueError('ID5单帧角度变化过大，无法可靠推算转数')
            offset = self.offset + delta
            direction, origin, extreme = self.direction, self.run_origin, self.extreme
            if not direction and delta:
                direction = 1 if delta > 0 else -1
                origin, extreme = self.offset, offset
            elif direction == 1:
                extreme = max(extreme, offset)
                if extreme - offset >= POLICY['reversal_hysteresis_ticks']:
                    direction, origin, extreme = -1, extreme, offset
            elif direction == -1:
                extreme = min(extreme, offset)
                if offset - extreme >= POLICY['reversal_hysteresis_ticks']:
                    direction, origin, extreme = 1, extreme, offset
            excursion = abs(extreme - origin)
            if abs(offset) > POLICY['max_net_from_reference_ticks']:
                raise ValueError('ID5相对起点净绕线量超过一圈；停止并人工反向解绕，禁止重启清零代替解绕')
            if excursion > POLICY['max_directional_excursion_ticks']:
                raise ValueError('ID5连续同方向行程超过一圈；停止并人工反向解绕')
            self.wrap_events += int(abs(raw - self.previous_raw) > PERIOD // 2)
            self.previous_raw, self.previous_ns = raw, timestamp_ns
            self.offset = offset
            self.minimum, self.maximum = min(self.minimum, offset), max(self.maximum, offset)
            self.direction, self.run_origin, self.extreme = direction, origin, extreme
            self.directional_excursion = excursion
            self.maximum_directional_excursion = max(self.maximum_directional_excursion, excursion)
        except ValueError as exc:
            self.fault = str(exc)
            raise

    def summary(self):
        warning = max(abs(self.offset), self.directional_excursion) >= POLICY['warning_ticks']
        return {'reference_raw': self.reference_raw, 'reference_is_physical_unwound_verified': False,
                'offset_ticks': self.offset, 'offset_degrees': self.offset * 360 / PERIOD,
                'observed_offset_range': [self.minimum, self.maximum], 'wrap_events': self.wrap_events,
                'directional_excursion_ticks': self.directional_excursion,
                'maximum_directional_excursion_ticks': self.maximum_directional_excursion,
                'warning': '接近一圈：请停止同向转动并反向解绕，不要用重启清零代替解绕' if warning else None,
                'fault': self.fault}
