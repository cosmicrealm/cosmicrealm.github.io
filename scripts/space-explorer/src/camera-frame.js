// Leave the canvas and projection coordinates at full size so picking, the
// scale bar and DOM markers still use the same pixels. Only shift the lens.
export function frameHeight(camera, canvas, width, height) {
  const stage = canvas.parentElement;
  if (stage.ownerDocument.fullscreenElement !== stage && !stage.classList.contains('is-expanded')) {
    if (camera.view?.enabled) camera.clearViewOffset();
    return height;
  }
  const top = Math.min(height * .59, parseFloat(stage.style.getPropertyValue('--toolbar-bottom')) || 190);
  const bottom = Math.min(height * .16, 66);
  camera.setViewOffset(width, height, 0, (bottom - top) / 2, width, height);
  // Allow for the breathing room already present in the non-fullscreen view.
  return Math.min(height, (height - top - bottom) / .92);
}
