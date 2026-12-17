function framed(canvas) {
  const stage = canvas.parentElement;
  return !stage.classList.contains('is-immersive') &&
    (stage.ownerDocument.fullscreenElement === stage || stage.classList.contains('is-expanded'));
}

export function frameChanged(camera, canvas) {
  return Boolean(camera.view?.enabled) !== framed(canvas);
}

// Use the elapsed display time, even with the simulation paused. Move only
// the eye around the tracked target. Applying this outside damping lets the
// camera stop immediately on exit and leaves manual drag/zoom intact.
export function updateOrbit(controls, state) {
  if (state.immersive && state.orbitStep && controls.enabled && controls.enableRotate && controls.state === -1) {
    const camera = controls.object;
    camera.position.sub(controls.target).applyAxisAngle(camera.up, -state.orbitStep).add(controls.target);
  }
  controls.update();
}

// Leave the canvas and projection coordinates at full size so picking, the
// scale bar and DOM markers still use the same pixels. Only shift the lens.
export function frameHeight(camera, canvas, width, height) {
  const stage = canvas.parentElement;
  if (!framed(canvas)) {
    if (camera.view?.enabled) camera.clearViewOffset();
    return height;
  }
  const top = Math.min(height * .59, parseFloat(stage.style.getPropertyValue('--toolbar-bottom')) || 190);
  const bottom = Math.min(height * .16, 66);
  camera.setViewOffset(width, height, 0, (bottom - top) / 2, width, height);
  // Allow for the breathing room already present in the non-fullscreen view.
  return Math.min(height, (height - top - bottom) / .92);
}
