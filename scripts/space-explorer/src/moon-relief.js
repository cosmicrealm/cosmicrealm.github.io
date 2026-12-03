import mediaAsset1 from '../media/moon-relief-01.webp';

// Lunar Orbiter Laser Altimeter elevation from NASA Scientific Visualization Studio.
// https://svs.gsfc.nasa.gov/4720/ · ldem_16_uint.tif.
// Lossless WebP. Decode height in km as (R * 4080 + G * 15) / 4095 * 21.5 - 10.5.
export const moonElevation = mediaAsset1;
