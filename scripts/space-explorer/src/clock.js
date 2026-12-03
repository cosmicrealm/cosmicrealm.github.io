export const SECONDS_PER_DAY = 86_400;

export const TIME_RANGES = [
  {id: 'hour', label: '1 小时', seconds: 3_600, defaultRate: 60},
  {id: 'day', label: '1 天', seconds: SECONDS_PER_DAY, defaultRate: 3_600},
  {id: 'month', label: '30 天', seconds: 30 * SECONDS_PER_DAY, defaultRate: SECONDS_PER_DAY},
  {id: 'year', label: '1 年', seconds: 365.25 * SECONDS_PER_DAY, defaultRate: 7 * SECONDS_PER_DAY},
  {id: 'century', label: '100 年', seconds: 36525 * SECONDS_PER_DAY, defaultRate: 365.25 * SECONDS_PER_DAY},
];

export const TIME_RATES = [
  {rate: 1, label: '1× 实时'},
  {rate: 60, label: '1 分钟 / 秒'},
  {rate: 600, label: '10 分钟 / 秒'},
  {rate: 3_600, label: '1 小时 / 秒'},
  {rate: SECONDS_PER_DAY, label: '1 天 / 秒'},
  {rate: 7 * SECONDS_PER_DAY, label: '7 天 / 秒'},
  {rate: 365.25 * SECONDS_PER_DAY, label: '1 年 / 秒'},
];

const ranges = new Map(TIME_RANGES.map((range) => [range.id, range]));

function readRange(id) {
  const range = ranges.get(id);
  if (!range) throw new RangeError('Unknown simulation time range: ' + id);
  return range;
}

function readRate(rate) {
  if (!Number.isFinite(rate) || rate <= 0) throw new RangeError('Playback rate must be finite and positive');
  return rate;
}

// Time is elapsed simulation seconds from the orbital models' reference pose.
// A year is the Julian-year interval of 365.25 days, independent of a calendar.
export function createClock({range = 'day', rate, elapsedSeconds = 0, playing = false} = {}) {
  let settings = readRange(range);
  let multiplier = readRate(rate ?? settings.defaultRate);
  if (!Number.isFinite(elapsedSeconds) || elapsedSeconds < 0) throw new RangeError('Invalid elapsed simulation time');
  let elapsed = elapsedSeconds;
  let active = Boolean(playing);
  let start = Math.floor(elapsed / settings.seconds) * settings.seconds;
  const end = () => start + settings.seconds;

  return {
    get days() { return elapsed / SECONDS_PER_DAY; },
    get elapsedSeconds() { return elapsed; },
    get windowStartSeconds() { return start; },
    get windowEndSeconds() { return end(); },
    get durationSeconds() { return settings.seconds; },
    get position() { return (elapsed - start) / settings.seconds; },
    get range() { return settings.id; },
    get rate() { return multiplier; },
    get playing() { return active; },

    setRange(id) {
      if (id === settings.id) return;
      settings = readRange(id);
      start = Math.floor(elapsed / settings.seconds) * settings.seconds;
    },
    setRate(rate) {
      multiplier = readRate(rate);
    },
    setPlaying(playing) {
      active = Boolean(playing);
      // Continue into the next window from the same instant after a stop.
      if (active && elapsed >= end()) start = elapsed;
    },
    seek(position) {
      if (!Number.isFinite(position)) throw new RangeError('Invalid simulation time position');
      active = false;
      elapsed = start + Math.min(1, Math.max(0, position)) * settings.seconds;
    },
    reset() {
      active = false;
      elapsed = start = 0;
    },
    advance(realDeltaSeconds) {
      if (!active || !Number.isFinite(realDeltaSeconds) || realDeltaSeconds <= 0) return;
      elapsed = Math.min(end(), elapsed + realDeltaSeconds * multiplier);
      if (elapsed >= end()) active = false;
    },
  };
}

export function formatElapsed(seconds) {
  const total = Math.max(0, Math.floor(seconds));
  const days = Math.floor(total / SECONDS_PER_DAY);
  const hours = Math.floor(total / 3_600) % 24;
  const minutes = Math.floor(total / 60) % 60;
  const remainder = total % 60;
  const parts = [];
  if (days) parts.push(days + ' 天');
  if (hours) parts.push(hours + ' 小时');
  if (minutes) parts.push(minutes + ' 分');
  if (remainder || !parts.length) parts.push(remainder + ' 秒');
  return parts.join(' ');
}
