export const IP_LOCATION_SOURCE = 'IP.SB';
export const IP_LOCATION_SOURCE_URL = 'https://ip.sb/api/';

const lookupUrl = 'https://api.ip.sb/geoip';
const timeoutMs = 6500;

function label(value) {
  return typeof value === 'string' ? value.trim().slice(0, 100) : '';
}

function coordinate(value, limit) {
  if (typeof value !== 'number' && (typeof value !== 'string' || !value.trim())) return NaN;
  const number = Number(value);
  return Number.isFinite(number) && Math.abs(number) <= limit ? number : NaN;
}

function ipAddress(value) {
  const ip = label(value);
  if (/^(?:[0-9]{1,3}\.){3}[0-9]{1,3}$/.test(ip)) {
    return ip.split('.').every(part => Number(part) <= 255) ? ip : '';
  }
  if (!ip.includes(':') || !/^[0-9a-f:.]+$/i.test(ip)) return '';
  try {
    new URL('https://[' + ip + ']/');
    return ip;
  } catch {
    return '';
  }
}

function timeZone(value) {
  const timezone = label(value);
  if (!timezone) return undefined;
  try {
    new Intl.DateTimeFormat('zh-CN', {timeZone: timezone});
    return timezone;
  } catch {
    return undefined;
  }
}

function readLocation(data) {
  const ip = ipAddress(data?.ip);
  const lat = coordinate(data?.latitude, 90);
  const lon = coordinate(data?.longitude, 180);
  if (!ip || !Number.isFinite(lat) || !Number.isFinite(lon)) {
    throw new Error('IP 定位没有返回可用坐标。可以手动输入经纬度。');
  }
  return {
    ip, lat, lon,
    city: label(data.city),
    region: label(data.region),
    country: label(data.country),
    timezone: timeZone(data.timezone),
    source: IP_LOCATION_SOURCE,
  };
}

export async function locatePublicIp({signal} = {}) {
  signal?.throwIfAborted();
  if (globalThis.navigator?.onLine === false) {
    throw new Error('当前离线。可以手动输入经纬度查看天空。');
  }

  const controller = new AbortController();
  const cancel = () => controller.abort(signal.reason);
  signal?.addEventListener('abort', cancel, {once: true});
  const timeout = setTimeout(() => controller.abort(new DOMException('IP lookup timed out', 'TimeoutError')), timeoutMs);
  try {
    const response = await fetch(lookupUrl, {
      credentials: 'omit',
      cache: 'no-store',
      referrerPolicy: 'no-referrer',
      signal: controller.signal,
    });
    if (!response.ok) throw new Error('IP 定位服务暂不可用。可以手动输入经纬度。');
    return readLocation(await response.json());
  } catch (error) {
    signal?.throwIfAborted();
    if (controller.signal.aborted) throw new Error('IP 定位超时。可以手动输入经纬度。');
    if (error instanceof TypeError || error instanceof SyntaxError) {
      throw new Error('未能读取 IP 定位。可以手动输入经纬度。');
    }
    throw error;
  } finally {
    clearTimeout(timeout);
    signal?.removeEventListener('abort', cancel);
  }
}
