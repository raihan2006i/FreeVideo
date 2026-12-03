// Which video model this FreeVideo runs (freevideo_engine/video_model.py, FREEVIDEO_VIDEO_MODEL), read once before the
// Create panel is built. In MiniMax H3 mode (the default, or when the answer cannot be read) every value is the page's
// own, so the panel is exactly as it was. In Wan 2.2 mode the size menu ends at Wan's 0.86 MP (1280 x 704 at 16:9), the
// length runs from 1 to 5 s and the H3-only sampling controls are hidden (freevideo_engine/wan_capabilities.py).
import { api } from '../../scripts/api.js';

const H3 = Object.freeze({model: 'h3'});

async function read() {
    const stop = new AbortController(), timer = setTimeout(() => stop.abort(), 4000);
    try {
        const response = await api.fetchApi('/freevideo/video-model', {cache: 'no-store', signal: stop.signal});
        if (!response.ok) return H3;
        const value = await response.json();
        return value?.model === 'wan22' && Array.isArray(value.presets) && value.presets.length ? Object.freeze(value) : H3;
    } catch { return H3; }
    finally { clearTimeout(timer); }
}

export const VIDEO_ENGINE = await read();
export const WAN = VIDEO_ENGINE.model === 'wan22';
// The size menu, in megapixels, and the size marked as recommended.
export const SIZE_PRESETS = Object.freeze(WAN ? VIDEO_ENGINE.presets.map(Number) : [.5, .75, .98, 1.5, 2]);
export const RECOMMENDED_PIXELS = WAN ? Number(VIDEO_ENGINE.recommended) : .98;
export const PIXELS_MAX = WAN ? Math.max(...SIZE_PRESETS) : 2;
// The shortest and longest length one video can have here; null keeps the page's own limits.
export const MIN_SECONDS = WAN ? Number(VIDEO_ENGINE.min_seconds) : null;
export const MAX_SECONDS = WAN ? Number(VIDEO_ENGINE.max_seconds) : null;
