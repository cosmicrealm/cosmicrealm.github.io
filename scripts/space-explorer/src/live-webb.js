import {SUN_DISTANCE} from './dynamics.js';

export const WEBB_EPHEMERIS_SOURCE = 'https://ssp.imcce.fr/webservices/miriade/api/ephemcc/';
export const WEBB_EPHEMERIS_KERNELS = 'https://naif.jpl.nasa.gov/pub/naif/JWST/kernels/spk/';

const endpoint = 'https://ssp.imcce.fr/webservices/miriade/api/ephemcc.php';
const cacheKey = 'solar-system.webb-ephemeris.v1';
const dayMs = 86_400_000;
const unixJulianDate = 2440587.5;
const refreshInterval = 6 * 3_600_000;
const fallbackAge = 7 * dayMs;
const retryInterval = 60_000;
const daysBeforeSync = 7;
const samplesPerRequest = 39;
const timeoutMs = 7_500;
let memoryCache;
let retryAfterMs = 0;

function isVector(value) {
  return Array.isArray(value) && value.length === 3 && value.every(Number.isFinite);
}

function validateTrack(track) {
  return track && Number.isFinite(track.epochMs) && Number.isFinite(track.fetchedAtMs)
    && Array.isArray(track.samples) && track.samples.length >= 2
    && track.samples.every(({timeMs, position, velocity} = {}, index, items) => (
      Number.isFinite(timeMs) && (index === 0 || timeMs > items[index - 1].timeMs)
      && isVector(position) && isVector(velocity)
    ));
}

function loadCache() {
  if (memoryCache) return memoryCache;
  try {
    const stored = JSON.parse(globalThis.localStorage?.getItem(cacheKey) ?? 'null');
    if (validateTrack(stored)) memoryCache = stored;
  } catch {
    // Some browsers disable local storage for local files.
  }
  return memoryCache;
}

function saveCache(track) {
  memoryCache = track;
  try {
    globalThis.localStorage?.setItem(cacheKey, JSON.stringify(track));
  } catch {
    // The orbit remains available in this tab.
  }
}

function cacheHasTime(track, nowMs, maxAge) {
  return track && nowMs >= track.fetchedAtMs && nowMs - track.fetchedAtMs <= maxAge
    && nowMs >= track.samples[0].timeMs && nowMs <= track.samples.at(-1).timeMs;
}

function earthToWebb(x, y, z) {
  // Miriade supplies Earth relative to Webb in mean J2000 ecliptic axes.
  // Reverse the vector, then map ecliptic north to Three.js +Y.
  return [-x * SUN_DISTANCE, -z * SUN_DISTANCE, y * SUN_DISTANCE];
}

function responseTrack(payload, requestedEpoch, fetchedAtMs) {
  const frame = payload?.ephemeris?.reference_frame;
  if (payload?.sso?.name !== 'Earth' || payload?.coosys?.system !== 'ec_ICRF'
    || payload?.ephemeris?.time_scale !== 'UTC' || frame?.center?.trim() !== 'Spice:-170'
    || !Array.isArray(payload.data)) {
    throw new Error('Unexpected Webb ephemeris reference frame');
  }
  const samples = payload.data.map(({Date: jd, px, py, pz, vx, vy, vz}) => ({
    timeMs: Math.round((jd - unixJulianDate) * dayMs),
    position: earthToWebb(px, py, pz),
    velocity: earthToWebb(vx, vy, vz),
  }));
  const track = {samples, epochMs: requestedEpoch, fetchedAtMs};
  if (!validateTrack(track) || requestedEpoch < samples[0].timeMs || requestedEpoch > samples.at(-1).timeMs) {
    throw new Error('Webb ephemeris does not cover the requested time');
  }
  return track;
}

export async function fetchWebbEphemeris({signal} = {}) {
  signal?.throwIfAborted();
  const nowMs = Date.now();
  const cache = loadCache();
  if (cacheHasTime(cache, nowMs, refreshInterval)) return {...cache, cached: true};
  const fallback = cacheHasTime(cache, nowMs, fallbackAge) ? {...cache, cached: true} : null;
  if (globalThis.navigator?.onLine === false) {
    if (fallback) return fallback;
    throw new Error('Webb ephemeris has no offline cache');
  }
  if (nowMs < retryAfterMs) {
    if (fallback) return fallback;
    throw new Error('Webb ephemeris is temporarily unavailable');
  }

  const epochMs = Math.floor(nowMs / 60_000) * 60_000;
  const start = new Date(epochMs - daysBeforeSync * dayMs).toISOString().slice(0, 19);
  const query = new URLSearchParams({
    '-name': 'p:Earth', '-observer': '@-170', '-ep': start,
    '-nbd': samplesPerRequest, '-step': '1d', '-teph': '4', '-tcoor': '2',
    '-rplane': '2', '-mime': 'json', '-from': 'SolarSystemExplorer',
  });
  const controller = new AbortController();
  const abort = () => controller.abort(signal.reason);
  signal?.addEventListener('abort', abort, {once: true});
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(endpoint + '?' + query, {signal: controller.signal});
    if (!response.ok) throw new Error('Webb ephemeris HTTP ' + response.status);
    const track = responseTrack(await response.json(), epochMs, Date.now());
    saveCache(track);
    retryAfterMs = 0;
    return {...track, cached: false};
  } catch (error) {
    signal?.throwIfAborted();
    retryAfterMs = Date.now() + retryInterval;
    if (fallback) return fallback;
    throw error;
  } finally {
    clearTimeout(timeout);
    signal?.removeEventListener('abort', abort);
  }
}

export function webbPositionAt(track, epochMs) {
  const samples = track?.samples;
  if (!samples?.length || !Number.isFinite(epochMs)
    || epochMs < samples[0].timeMs || epochMs > samples.at(-1).timeMs) return null;
  let first = 0, last = samples.length - 1;
  while (last - first > 1) {
    const middle = Math.floor((first + last) / 2);
    if (samples[middle].timeMs <= epochMs) first = middle;
    else last = middle;
  }
  const a = samples[first], b = samples[last];
  const intervalMs = b.timeMs - a.timeMs;
  const intervalDays = intervalMs / dayMs;
  const t = (epochMs - a.timeMs) / intervalMs;
  const t2 = t ** 2, t3 = t ** 3;
  return a.position.map((position, index) =>
    (2 * t3 - 3 * t2 + 1) * position + (t3 - 2 * t2 + t) * a.velocity[index] * intervalDays
    + (-2 * t3 + 3 * t2) * b.position[index] + (t3 - t2) * b.velocity[index] * intervalDays);
}
