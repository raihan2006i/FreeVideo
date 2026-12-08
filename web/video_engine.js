// Which video model this FreeVideo runs (freevideo_engine/video_model.py, FREEVIDEO_VIDEO_MODEL), read once before the
// Create panel is built. In MiniMax H3 mode (the default, or when the answer cannot be read) every value is the page's
// own, so the panel is exactly as it was. In an open-model mode (Wan 2.2 or LTX-2.3) the size menu and lengths are the
// model's own and the H3-only controls are hidden (freevideo_engine/wan_capabilities.py, ltx_capabilities.py).
import { api } from '../../scripts/api.js';

const H3 = Object.freeze({model: 'h3'});
const OPEN_MODELS = ['wan22', 'ltx23'];

async function read() {
    const stop = new AbortController(), timer = setTimeout(() => stop.abort(), 4000);
    try {
        const response = await api.fetchApi('/freevideo/video-model', {cache: 'no-store', signal: stop.signal});
        if (!response.ok) return H3;
        const value = await response.json();
        return OPEN_MODELS.includes(value?.model) && Array.isArray(value.presets) && value.presets.length ? Object.freeze(value) : H3;
    } catch { return H3; }
    finally { clearTimeout(timer); }
}

export const VIDEO_ENGINE = await read();
// True in either open-model mode (Wan 2.2 or LTX-2.3): the H3-only controls are hidden. The name is kept from the Wan
// port so the panel's branches stay as they were; ENGINE_LABEL names the model in the panel's words.
export const WAN = OPEN_MODELS.includes(VIDEO_ENGINE.model);
export const LTX = VIDEO_ENGINE.model === 'ltx23';
// LTX-2.3 mode takes a last frame and middle frames besides the first frame (ltx_bridge.check_media); Wan 2.2 only a first.
export const KEYFRAMES = LTX && VIDEO_ENGINE.keyframes === true;
// LTX-2.3 mode takes LoRAs, from their own folder (models/loras/ltx23; freevideo_engine/ltx_lora.py); Wan 2.2 none.
export const LORAS = LTX && VIDEO_ENGINE.loras === true;
// A name from ComfyUI's loras list that LTX-2.3 mode offers: in the ltx23 folder (H3 LoRAs are never offered).
// LTX-2.3 mode takes character, scene and prop cards: their words go into the prompt (freevideo_engine/ltx_cast.py), their
// pictures only as a first frame the user chooses; Wan 2.2 none.
export const CARDS = LTX && VIDEO_ENGINE.cards === true;
// Cards can start from a frame FLUX.2 [klein] draws (installed, and FREEVIDEO_LTX_CARD_FRAME not 0): the Advanced switch.
export const CARD_FRAME = CARDS && VIDEO_ENGINE.card_frame === true;
export const ltxLora = name => /^ltx23[\\/]/i.test(String(name));
// The quality levels with the steps the open model runs for each (/freevideo/video-model levels), so the level names'
// tooltips and the line under them say that rather than H3's plans; LTX-2.3's Max runs the full model (full_levels),
// which may not be installed (full_model_ready). Each level keeps its H3 plan: the bridge knows the level by it.
export function openModelLevels(levels) {
    const steps = WAN && VIDEO_ENGINE.levels && typeof VIDEO_ENGINE.levels === 'object' ? VIDEO_ENGINE.levels : null;
    if (!steps) return levels;
    const full = Array.isArray(VIDEO_ENGINE.full_levels) ? VIDEO_ENGINE.full_levels : [];
    return Object.freeze(levels.map(tier => {
        const name = String(tier.name).toLowerCase();
        if (!Number.isInteger(steps[name])) return tier;
        return Object.freeze({...tier, wanSteps: steps[name], wanModel: String(VIDEO_ENGINE.label || 'Wan 2.2'),
            ...(full.includes(name) ? {fullModel: true, fullReady: VIDEO_ENGINE.full_model_ready !== false} : {})});
    }));
}
// What the model's licence asks of the person who publishes its videos (LTX-2.3 mode), shown with the quality level.
export const ENGINE_NOTICE = WAN && typeof VIDEO_ENGINE.notice === 'string' ? VIDEO_ENGINE.notice : '';
export const ENGINE_LABEL = WAN ? String(VIDEO_ENGINE.label || 'Wan 2.2') : 'MiniMax H3';
// The size menu, in megapixels, and the size marked as recommended.
export const SIZE_PRESETS = Object.freeze(WAN ? VIDEO_ENGINE.presets.map(Number) : [.5, .75, .98, 1.5, 2]);
export const RECOMMENDED_PIXELS = WAN ? Number(VIDEO_ENGINE.recommended) : .98;
export const PIXELS_MAX = WAN ? Math.max(...SIZE_PRESETS) : 2;
// The shortest and longest length one video can have here; null keeps the page's own limits.
export const MIN_SECONDS = WAN ? Number(VIDEO_ENGINE.min_seconds) : null;
export const MAX_SECONDS = WAN ? Number(VIDEO_ENGINE.max_seconds) : null;
