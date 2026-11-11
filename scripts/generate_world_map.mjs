import { writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SOURCE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson";
const WIDTH = 960;
const HEIGHT = 480;
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function project([longitude, latitude]) {
  const x = ((longitude + 180) / 360) * WIDTH;
  const y = ((90 - latitude) / 180) * HEIGHT;
  return [x.toFixed(1), y.toFixed(1)];
}

function ringPath(ring) {
  return ring.map((point, index) => {
    const [x, y] = project(point);
    return `${index === 0 ? "M" : "L"}${x} ${y}`;
  }).join("") + "Z";
}

function geometryPath(geometry) {
  if (geometry.type === "Polygon") {
    return geometry.coordinates.map(ringPath).join("");
  }
  if (geometry.type === "MultiPolygon") {
    return geometry.coordinates.flatMap((polygon) => polygon.map(ringPath)).join("");
  }
  return "";
}

async function featuresAt(scale) {
  const response = await fetch(`${SOURCE}/ne_${scale}_admin_0_countries.geojson`);
  if (!response.ok) throw new Error(`Natural Earth download failed: ${response.status}`);
  return (await response.json()).features;
}

function regionCode(properties) {
  return [properties.ISO_A2_EH, properties.ISO_A2].find(code => /^[A-Z]{2}$/.test(code));
}

function attributes(code, name) {
  const label = name.replaceAll("&", "&amp;").replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  return `data-country-code="${code}" data-country-name="${label}"`;
}

const [outlines, detailedRegions] = await Promise.all([featuresAt("110m"), featuresAt("50m")]);
const regions = new Map();
for (const { properties, geometry } of outlines) {
  const code = regionCode(properties);
  const shape = geometryPath(geometry);
  if (code && shape) regions.set(code, `  <path ${attributes(code, properties.ADMIN)} d="${shape}" />`);
}
const markers = [];
for (const { properties } of detailedRegions) {
  const code = regionCode(properties);
  if (!code || regions.has(code)) continue;
  const point = [properties.LABEL_X, properties.LABEL_Y];
  if (!point.every(Number.isFinite)) continue;
  const [x, y] = project(point);
  markers.push(`  <circle ${attributes(code, properties.ADMIN)} cx="${x}" cy="${y}" r="3.5" />`);
}

const svg = `<!-- Natural Earth public-domain 1:110m outlines and 1:50m label points for smaller regions. -->
<svg class="visitor-map" viewBox="0 0 ${WIDTH} ${HEIGHT}" role="img" aria-labelledby="visitor-map-title visitor-map-description">
  <title id="visitor-map-title">Global visitor distribution</title>
  <desc id="visitor-map-description">Countries and regions with recorded visits are highlighted. Dots mark small regions.</desc>
${[...regions.values()].sort().join("\n")}
${markers.sort().join("\n")}
</svg>
`;

await writeFile(path.join(root, "_includes", "world-map.svg"), svg, "utf8");
console.log(`generated ${regions.size} outlines and ${markers.length} location markers`);
