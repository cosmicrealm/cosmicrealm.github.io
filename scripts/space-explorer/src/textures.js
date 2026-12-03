import mediaAsset1 from '../media/textures-01.webp';
import mediaAsset2 from '../media/textures-02.webp';
import mediaAsset3 from '../media/textures-03.webp';
import mediaAsset4 from '../media/textures-04.webp';
import earthDayPreview from '../media/textures-preview-01.jpg';
import earthCloudPreview from '../media/textures-preview-02.jpg';
import earthNightPreview from '../media/textures-preview-03.jpg';
import moonSurfacePreview from '../media/textures-preview-04.jpg';

// NASA Earth Observatory, NASA GSFC Scientific Visualization Studio and NASA/LRO. See credits in main.js.
export const earthDay = mediaAsset1;
export const earthCloud = mediaAsset2;
export const earthNight = mediaAsset3;
export const moonSurface = mediaAsset4;

// Resampled NASA maps for small planets in the overview. Detail views request
// the original maps separately; importing their URLs does not fetch the images.
export const mapPreviews = [earthDayPreview, earthCloudPreview, earthNightPreview, moonSurfacePreview];
