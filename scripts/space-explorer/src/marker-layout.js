// Labels move independently of the projected points. Measure the bilingual DOM
// once per size/content change, then do the placement math in canvas pixels.
const clamp = (n, min, max) => Math.max(min, Math.min(max, n));
const intersects = (a, b) => a.left < b.right + 4 && a.right > b.left - 4
  && a.top < b.bottom + 4 && a.bottom > b.top - 4;

function choose(box, width, top, bottom, occupied, anchors) {
  const {x, y, w, h, offset, previous} = box;
  let best, score = Infinity;
  function tryOffset(dx, dy, preference = 0) {
    const left = clamp(x + dx, 6, width - w - 6);
    const t = clamp(y + dy, top, bottom - h);
    const rect = {left, top:t, right:left + w, bottom:t + h};
    const edgeX = clamp(x, left, rect.right) - x;
    const edgeY = clamp(y, t, rect.bottom) - y;
    const distance = Math.hypot(edgeX, edgeY);
    // Keep the previous attachment until there is a good reason to move.
    let cost = distance + preference + Math.hypot(left + w/2 - x, t + h/2 - y) * .22;
    if (cost >= score) return;
    for (const other of occupied) {
      if (intersects(rect, other)) cost += 10000;
      if (cost >= score) return;
    }
    for (const point of anchors) {
      const sx = clamp(point.x, left, rect.right) - point.x;
      const sy = clamp(point.y, t, rect.bottom) - point.y;
      if (sx*sx + sy*sy < point.r*point.r) cost += 360;
      if (cost >= score) return;
    }
    score = cost;
    best = {rect, dx:left-x, dy:t-y, distance, angle:Math.atan2(edgeY, edgeX)};
  }

  if (previous) tryOffset(previous.dx, previous.dy, -14);
  if (offset) tryOffset(...offset, -5);
  // Search outward only as far as needed. The dense inner system sometimes
  // needs several rows, especially when all planet centres are nearly collinear.
  for (let gap = 9; gap <= Math.max(width, bottom) && gap < score + 15; gap += 18) {
    for (const dy of [-h - 3, -h / 2, 3, -h - gap * .7, gap * .7]) {
      tryOffset(gap, dy);
      tryOffset(-w - gap, dy);
    }
    for (const dx of [-w/2, 0, -w, -w - gap * .45, gap * .45]) {
      tryOffset(dx, -h - gap);
      tryOffset(dx, gap);
    }
  }
  // If all nearby slots are occupied, look for a clear spot along a placed
  // label's edge. Never silently drop a clickable telescope or planet.
  if (score >= 10000) {
    for (const other of occupied) {
      for (const dy of [other.top - y - h - 5, other.bottom - y + 5]) {
        for (let left = 6; left + w <= width; left += 12) tryOffset(left - x, dy);
      }
    }
  }
  return best;
}

export function createMarkerLayout(stage) {
  const sizes = new WeakMap();
  const overlays = [...stage.querySelectorAll('#canvas-fact, #discovery-transport, #escape-transport, #sky-overlay, #sky-directions')];
  const obstacles = [];
  const toolbar = stage.ownerDocument.getElementById('global-toolbar');
  let last = [], previousBounds, sizesChanged = 0;
  // Re-measure only when an overlay changes, not on every animation frame.
  const observer = new ResizeObserver(() => {
    previousBounds = null;
    obstacles.length = 0;
    for (const node of overlays) {
      if (!node.offsetWidth || !node.offsetHeight) continue;
      const left = node.offsetLeft, top = node.offsetTop;
      obstacles.push({left, top, right:left + node.offsetWidth, bottom:top + node.offsetHeight});
    }
  });
  for (const node of [stage, ...overlays]) observer.observe(node);
  stage.ownerDocument.fonts.addEventListener('loadingdone', () => sizesChanged++);
  return (entries, width, height, inset) => {
    if (!entries.length || width < 10 || height < 10) return;
    const controls = toolbar.parentElement === stage ? parseFloat(stage.style.getPropertyValue('--toolbar-bottom')) || 190 : 60;
    const top = Math.min(height * .4, controls);
    const bottom = height - 63;
    const bounds = [width, height, top, sizesChanged, stage.dataset.labels, stage.dataset.focus,
      inset?.left, inset?.top, inset?.bottom].join(':');
    let unchanged = previousBounds === bounds && entries.length === last.length;
    const occupied = [...obstacles];
    if (inset) occupied.push(inset);
    const anchors = [];
    for (const item of entries) {
      const {element, x, y, radius = 0} = item;
      const key = bounds + ':' + element.textContent;
      let box = sizes.get(element);
      if (box?.key !== key) {
        box = {key, w:element.offsetWidth, h:element.offsetHeight};
        sizes.set(element, box);
      }
      const prior = last[anchors.length];
      if (unchanged && (prior.box !== box || x !== prior.x || y !== prior.y || item.radius !== prior.radius ||
        item.offset?.[0] !== prior.offset?.[0] || item.offset?.[1] !== prior.offset?.[1])) unchanged = false;
      item.box = box;
      anchors.push({x, y, r:clamp(radius + 3, 7, Math.min(width, height) * .34)});
    }
    if (unchanged) return;
    last = entries;
    previousBounds = bounds;
    for (const {element, x, y, offset, box, radius = 0} of entries) {
      const next = choose({...box, x, y, offset}, width, top, bottom, occupied, anchors);
      occupied.push(next.rect);
      const {dx, dy, distance, angle} = next;
      const previous = box.previous;
      box.previous = next;
      if (x === box.x && y === box.y && previous?.dx === dx && previous?.dy === dy && box.radius === radius) continue;
      box.radius = radius;
      box.x = x;
      box.y = y;
      const style = element.style;
      style.setProperty('--marker-x', x + 'px');
      style.setProperty('--marker-y', y + 'px');
      style.setProperty('--offset-x', dx + 'px');
      style.setProperty('--offset-y', dy + 'px');
      style.setProperty('--leader-angle', angle + 'rad');
      // A pinpoint marks unresolved targets. For a resolved disk the leader
      // stops just outside the limb, leaving surface details unobstructed.
      const inset = radius >= 5 ? radius + 2 : 0;
      element.toggleAttribute('data-resolved', inset > 0);
      style.setProperty('--leader-inset', inset + 'px');
      style.setProperty('--leader-length', Math.max(0, distance - inset - 1) + 'px');
    }
  };
}
