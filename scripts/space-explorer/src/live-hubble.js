import {json2satrec, sgp4} from './live-hubble-sgp4.js';

export const HUBBLE_ELEMENTS_SOURCE = 'https://celestrak.org/NORAD/documentation/gp-data-formats.php';
export const HUBBLE_ELEMENTS_URL = 'https://celestrak.org/NORAD/elements/gp.php?CATNR=20580&FORMAT=CSV';
export const HUBBLE_MAX_AGE_MS = 3 * 24 * 60 * 60 * 1000;

const CACHE_KEY = 'solar-system-lab:hubble-elements:v1';
const MIN_INTERVAL_MS = 2 * 60 * 60 * 1000;
const MILLISECONDS_PER_DAY = 86400000;
const MILLISECONDS_PER_MINUTE = 60000;
const J2000 = Date.UTC(2000, 0, 1, 12);
const DEGREES_TO_RADIANS = Math.PI / 180;
const ARCSECONDS_TO_RADIANS = DEGREES_TO_RADIANS / 3600;
const J2000_OBLIQUITY = 84381.448 * ARCSECONDS_TO_RADIANS;
const OMM_NUMBERS = [
  'MEAN_MOTION', 'ECCENTRICITY', 'INCLINATION', 'RA_OF_ASC_NODE',
  'ARG_OF_PERICENTER', 'MEAN_ANOMALY', 'BSTAR', 'MEAN_MOTION_DOT', 'MEAN_MOTION_DDOT',
];

let cache;
let pending;

function getCache() {
  try {
    const stored = JSON.parse(globalThis.localStorage?.getItem(CACHE_KEY) ?? 'null');
    if (Number.isFinite(stored?.attemptedAtMs) && stored.attemptedAtMs > (cache?.attemptedAtMs ?? -Infinity)) {
      cache = stored;
    }
  } catch {
    // file:// or privacy settings can disable storage. The window retains its own cache.
  }
  return cache ?? {};
}

function setCache(value) {
  cache = value;
  try {
    globalThis.localStorage?.setItem(CACHE_KEY, JSON.stringify(value));
  } catch {
    // The in-memory entry also prevents repeated requests in this window.
  }
}

function decode(csv, fetchedAtMs, cached) {
  const [header, data, ...extra] = csv.trim().replace(/^\uFEFF/, '').split(/\r?\n/);
  const names = header.split(',');
  const values = data?.split(',');
  if (!values || values.length !== names.length || extra.length) {
    throw new Error('无法读取 CelesTrak 的哈勃轨道数据。');
  }

  const record = Object.fromEntries(names.map((name, index) => [name, values[index]]));
  const epochText = record.EPOCH ?? '';
  const epochMs = /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z?$/.test(epochText)
    ? Date.parse(epochText.endsWith('Z') ? epochText : epochText + 'Z') : NaN;
  const numbersPresent = OMM_NUMBERS.every(name => record[name]?.trim() && Number.isFinite(Number(record[name])));
  const inclinationDeg = Number(record.INCLINATION);
  const meanMotion = Number(record.MEAN_MOTION);
  const eccentricity = Number(record.ECCENTRICITY);
  if (record.NORAD_CAT_ID !== '20580' || Number(record.EPHEMERIS_TYPE) !== 0
    || !Number.isFinite(epochMs) || !numbersPresent || inclinationDeg < 0 || inclinationDeg > 180
    || meanMotion <= 0 || meanMotion > 32 || eccentricity < 0 || eccentricity >= 1) {
    throw new Error('哈勃轨道数据格式无效。');
  }

  const satrec = json2satrec(record);
  if (satrec.error !== 0) throw new Error('哈勃轨道数据无法用于 SGP4 推算。');
  const periodMinutes = 1440 / meanMotion;
  const elements = {epochMs, satrec, periodMinutes};
  return {elements, epochMs, fetchedAtMs, cached, inclinationDeg, periodMinutes};
}

function currentEntry(entry, now) {
  if (typeof entry.csv !== 'string' || !Number.isFinite(entry.fetchedAtMs)) return null;
  try {
    const decoded = decode(entry.csv, entry.fetchedAtMs, true);
    return Math.abs(now - decoded.epochMs) <= HUBBLE_MAX_AGE_MS ? decoded : null;
  } catch {
    return null;
  }
}

export async function fetchHubbleElements({signal} = {}) {
  signal?.throwIfAborted();
  if (pending) return pending;

  const now = Date.now();
  const entry = getCache();
  const cached = currentEntry(entry, now);
  if (globalThis.navigator?.onLine === false) {
    if (cached) return cached;
    throw new Error('离线时需要有效的哈勃轨道缓存。');
  }
  const sinceAttempt = now - entry.attemptedAtMs;
  if (sinceAttempt >= 0 && sinceAttempt < MIN_INTERVAL_MS) {
    if (cached) return cached;
    throw new Error('哈勃轨道数据暂不可用。' + (entry.error ? ' ' + entry.error : '数据源处于两小时更新间隔内。'));
  }

  // CelesTrak publishes GP data on a two-hour cadence, including after failed requests.
  // https://celestrak.org/usage-policy.php
  setCache({...entry, attemptedAtMs: now});
  pending = (async () => {
    try {
      const response = await fetch(HUBBLE_ELEMENTS_URL, {signal, cache: 'no-store'});
      if (!response.ok) throw new Error('CelesTrak 暂不可用（HTTP ' + response.status + '）。');
      const csv = await response.text();
      const fetchedAtMs = Date.now();
      const result = decode(csv, fetchedAtMs, false);
      if (Math.abs(fetchedAtMs - result.epochMs) > HUBBLE_MAX_AGE_MS) {
        throw new Error('最新轨道数据的历元与当前时间相差超过三天。');
      }
      setCache({csv, fetchedAtMs, attemptedAtMs: now});
      return result;
    } catch (error) {
      setCache({...entry, attemptedAtMs: now, error: error instanceof Error ? error.message : ''});
      if (!signal?.aborted && cached) return cached;
      throw error;
    }
  })();
  try {
    return await pending;
  } finally {
    pending = null;
  }
}

function rotateX([x, y, z], angle) {
  const sin = Math.sin(angle), cos = Math.cos(angle);
  return [x, y * cos - z * sin, y * sin + z * cos];
}

function rotateY([x, y, z], angle) {
  const sin = Math.sin(angle), cos = Math.cos(angle);
  return [x * cos + z * sin, y, -x * sin + z * cos];
}

function rotateZ([x, y, z], angle) {
  const sin = Math.sin(angle), cos = Math.cos(angle);
  return [x * cos - y * sin, x * sin + y * cos, z];
}

// Vallado et al., Revisiting Spacetrack Report #3, Appendix C (TEME of date).
// Use IAU 1976 precession and the four dominant IAU 1980 nutation terms.
function temeToScene(vector, epochMs) {
  const t = (epochMs - J2000) / (36525 * MILLISECONDS_PER_DAY);
  const node = (125.04452 - 1934.136261 * t) * DEGREES_TO_RADIANS;
  const sun = (280.4665 + 36000.7698 * t) * DEGREES_TO_RADIANS;
  const moon = (218.3165 + 481267.8813 * t) * DEGREES_TO_RADIANS;
  const longitude = (-17.20 * Math.sin(node) - 1.32 * Math.sin(2 * sun)
    - .23 * Math.sin(2 * moon) + .21 * Math.sin(2 * node)) * ARCSECONDS_TO_RADIANS;
  const obliquity = (9.20 * Math.cos(node) + .57 * Math.cos(2 * sun)
    + .10 * Math.cos(2 * moon) - .09 * Math.cos(2 * node)) * ARCSECONDS_TO_RADIANS;
  const meanTilt = (84381.448 - 46.8150 * t - .00059 * t * t + .001813 * t ** 3) * ARCSECONDS_TO_RADIANS;
  const apparentTilt = meanTilt + obliquity;

  const trueDate = rotateZ(vector, longitude * Math.cos(meanTilt));
  const meanDate = rotateX(rotateZ(rotateX(trueDate, -apparentTilt), -longitude), meanTilt);
  const zeta = (2306.2181 * t + .30188 * t * t + .017998 * t ** 3) * ARCSECONDS_TO_RADIANS;
  const theta = (2004.3109 * t - .42665 * t * t - .041833 * t ** 3) * ARCSECONDS_TO_RADIANS;
  const z = (2306.2181 * t + 1.09468 * t * t + .018203 * t ** 3) * ARCSECONDS_TO_RADIANS;
  const equatorial = rotateZ(rotateY(rotateZ(meanDate, -z), theta), -zeta);
  const [x, y, up] = rotateX(equatorial, -J2000_OBLIQUITY);
  return [x, up, -y];
}

function propagationAllowed(elements, epochMs) {
  return elements?.satrec && Number.isFinite(epochMs)
    && Math.abs(epochMs - elements.epochMs) <= HUBBLE_MAX_AGE_MS;
}

function positionUnchecked(elements, epochMs) {
  const position = sgp4(elements.satrec, (epochMs - elements.epochMs) / MILLISECONDS_PER_MINUTE)?.position;
  if (!position || ![position.x, position.y, position.z].every(Number.isFinite)) return null;
  return temeToScene([position.x, position.y, position.z], epochMs);
}

export function hubblePositionAt(elements, epochMs) {
  return propagationAllowed(elements, epochMs) ? positionUnchecked(elements, epochMs) : null;
}

export function hubbleSpeedAt(elements, epochMs) {
  if (!propagationAllowed(elements, epochMs)) return null;
  const velocity = sgp4(elements.satrec, (epochMs - elements.epochMs) / MILLISECONDS_PER_MINUTE)?.velocity;
  return velocity && [velocity.x, velocity.y, velocity.z].every(Number.isFinite)
    ? Math.hypot(velocity.x, velocity.y, velocity.z) : null;
}

export function hubbleOrbitAt(elements, epochMs, samples = 129) {
  if (!propagationAllowed(elements, epochMs) || !Number.isInteger(samples) || samples < 3 || samples > 361) return null;
  const stepMs = elements.periodMinutes * MILLISECONDS_PER_MINUTE / (samples - 1);
  const firstMs = epochMs - elements.periodMinutes * MILLISECONDS_PER_MINUTE / 2;
  const points = Array.from({length: samples}, (_, index) => positionUnchecked(elements, firstMs + index * stepMs));
  return points.every(Boolean) ? points : null;
}
