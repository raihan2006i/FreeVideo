// LTX-2.3 mode's use of character, scene and prop cards in the media list (video_engine.js CARDS).
// The card's words reach the prompt (freevideo_engine/ltx_cast.py); its pictures are references LTX-2.3 cannot use, so a
// card's picture row offers "Use as first frame" in place of the role menu: the card's best whole picture is added as the
// first frame (replacing one already chosen) and the card stays in the list, so its words stay in the prompt.

import { castInRows, mentionRanges, mentionedIds, cardPictures } from './cast_mention.js';
import { mediaNodeOf } from './prompt_references.js';

const IMAGE = /\.(png|jpe?g|webp|bmp|tiff?)$/i;
// A whole view first: a first frame shows the person in the scene, not a close-up of the face.
const ORDER = ['front', 'three_quarter', 'face'];

// The card's picture to start a video from: its front view, else the next view in ORDER, else its first picture that is
// not the sheet of every view.
export function firstFramePicture(card) {
    const images = (card?.images || []).filter(image => IMAGE.test(image?.media?.file || '') && image.label !== 'sheet');
    for (const label of ORDER) {
        const found = images.find(image => image.label === label);
        if (found) return found.media.file;
    }
    return images[0]?.media.file || null;
}

// The media list with `file` as its one first frame; the card rows stay as they are.
export function withFirstFrame(rows, file) {
    return [...rows.filter(row => row.role !== 'first'), {file, role: 'first', enabled: true}];
}

// The button a card's picture row shows in LTX-2.3 mode. `library(row)` gives the cast library the row's card is in.
export function firstFrameButton({row, rows, update, library, text, message}) {
    // Drawn like the role menu it stands in for: a strip at the foot of the media tile (glass/media_tray.css), or a plain
    // button in the wide list.
    const use = document.createElement('button'); use.type = 'button'; use.className = 'fv-ltx-card-first';
    use.textContent = text('+ First frame', '+ 作首帧');
    Object.assign(use.style, {display: 'block', flex: '1', minWidth: '0', height: '32px', padding: '0 8px', border: '0', borderRadius: '0', color: 'inherit',
        font: 'inherit', fontSize: '12px', fontWeight: '600', textAlign: 'left', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis',
        cursor: 'pointer', background: 'linear-gradient(to top,rgb(0 0 0 / .62),rgb(0 0 0 / .38) 70%,transparent)'});
    // Without a first frame of its own, a video with cards starts from one klein draws (ltx_card_frame).
    const tip = text('Without a first frame of your own, FLUX.2 [klein] draws one with this card\'s person in the scene, and LTX-2.3 starts from it. Choose this to start from the card\'s picture as it is.',
        '没有自选首帧时，FLUX.2 [klein] 会画一张有这张卡片人物的场景作为首帧，LTX-2.3 从它开始。选这个则直接从卡片的图片开始。');
    use.title = tip; use.dataset.fvTipName = text('Use as first frame', '用作首帧'); use.dataset.fvTipUse = tip;
    use.onclick = async () => {
        use.disabled = true;
        try {
            const card = await library(row)?.get(row.cast.id);
            const file = firstFramePicture(card) || row.file;
            update(withFirstFrame(rows, file));
        } catch {
            message?.(text('Could not read the card\'s pictures.', '无法读取卡片的图片。'), true);
        } finally { use.disabled = false; }
    };
    return use;
}

// Whether klein draws the first frame of this panel's videos with cards (ltx_card_frame): on unless the switch below was
// turned off. The node passes it on from its properties (freevideo_engine/comfy_nodes.py).
export const CARD_FRAME_KEY = 'freevideo_ltx_card_frame';
export const cardFrameOn = node => node?.properties?.[CARD_FRAME_KEY] !== false;

// The capability task to time a request by. A request with cards (ref2va) is timed with klein's frame and the video
// model's loading again (ltx_capabilities.build); with the switch off, or a first or last frame of its own, klein does
// not draw, and it is timed as text to video, which LTX-2.3 makes it from.
export function ltxTask(task, node, keyframes) {
    return task === 'ref2va' && (keyframes || !cardFrameOn(node)) ? 't2va' : task;
}

// The switch in the Advanced section (shown when klein can draw). `changed` runs after a change (the time estimate).
export function cardFrameSwitch(node, {text, changed}) {
    const input = document.createElement('input'); input.type = 'checkbox'; input.setAttribute('role', 'switch');
    input.checked = cardFrameOn(node);
    const words = document.createElement('span');
    words.textContent = text('Draw first frame from cards (FLUX.2 [klein])', '用卡片画首帧（FLUX.2 [klein]）');
    const label = document.createElement('label'); label.className = 'fv-batch-lines fv-ltx-card-frame';
    const tip = text('On: with @ mentioned cards and no first frame of your own, FLUX.2 [klein] draws one with the cards\' people in it, and LTX-2.3 starts from it (about 3 to 4 minutes more). Off: the video uses the cards\' names and descriptions only. A first frame you choose is always used as it is.',
        '开：提到了卡片、又没有自选首帧时，FLUX.2 [klein] 会画一张有卡片人物的首帧，LTX-2.3 从它开始（多约 3 到 4 分钟）。关：视频只用卡片的名字和描述。自选的首帧总是直接使用。');
    label.title = tip; label.dataset.fvTipName = words.textContent; label.dataset.fvTipUse = tip;
    input.setAttribute('aria-label', words.textContent);
    input.onchange = () => {
        node.properties ||= {};
        if (input.checked) delete node.properties[CARD_FRAME_KEY];
        else node.properties[CARD_FRAME_KEY] = false;
        node.graph?.change?.();
        changed?.();
    };
    label.append(words, input);
    return label;
}

// A saved prompt as the title of a work in LTX-2.3 mode (library.js viewerName). A prompt with cards opens with
// "subject_definitions: <Subject 1> is Sam: ...", which made the title start with that label; the title is the scene's
// own words instead, with each <Subject N> as the card's name. A prompt without definitions is returned as it is.
export function readablePrompt(text) {
    text = String(text ?? '');
    const head = text.match(/^\s*subject_definitions:([\s\S]*?)(?:\n\s*\n|$)/);
    if (!head) return text;
    const capital = word => word.charAt(0).toUpperCase() + word.slice(1);
    const names = new Map([...head[1].matchAll(/<Subject (\d+)> is ([^:<]+):/g)].map(match => [match[1], capital(match[2].trim())]));
    const scene = text.slice(head[0].length).split(/\n\s*\n(?=[a-z_]+:)/)[0]
        .replace(/^\s*[a-z_]+:\s*/, '').replace(/\[Shot \d+\]\s*/g, '')
        .replace(/<Subject (\d+)>/g, (all, number) => names.get(number) || all)
        .replace(/\s+([,;:!?]|\.(?!\.))/g, '$1').replace(/ {2,}/g, ' ').trim();  // a mention chip leaves "Cafe ,"
    return scene ? capital(scene) : text;
}

// The media list with each card row's name, description and pictures as the card has it now, or null when nothing
// changed. A card mentioned before it was edited keeps its old words and pictures in the list (the @ mention copies
// them): an umbrella card given a closed picture still sent the open one until its mention was removed and typed again.
// Pictures are replaced only when the card's own changed since the mention (cast.pictures, withPictureRecord), so one
// cropped here stays; a row from before that record is replaced when it differs from the card.
// A renamed card's @ handle follows its name ("name (2)" when another card in the list goes by it); renamedMentions
// writes the new handles into the prompt. `library(row)` is as for firstFrameButton; a card it cannot read is left as is.
export async function withCardWords(rows, library) {
    const cards = new Map();
    await Promise.all([...new Set(rows.filter(row => row?.cast?.id).map(row => row.cast.id))].map(async id => {
        const row = rows.find(other => other?.cast?.id === id);
        try { const card = await library(row)?.get(id); if (card) cards.set(id, card); } catch { /* left as is */ }
    }));
    const handles = new Map(), taken = new Set();
    for (const person of castInRows(rows)) if (!cards.has(person.id) || cards.get(person.id).name === person.name) taken.add(person.handle);
    let changed = false;
    const same = (a, b) => a.length === b.length && a.every((file, index) => file === b[index]);
    const newPictures = new Map();  // card id -> the card's pictures now, for the cards whose pictures changed
    for (const [id, card] of cards) {
        const group = rows.filter(row => row?.cast?.id === id && IMAGE.test(row.file || ''));
        const now = cardPictures(card).slice(0, group[0]?.cast?.prop ? 1 : undefined);
        const before = Array.isArray(group[0]?.cast?.pictures) ? group[0].cast.pictures : group.map(row => row.file);
        if (group.length && now.length && !same(before, now)) newPictures.set(id, now);
    }
    const result = rows.flatMap(row => {
        const card = row?.cast?.id ? cards.get(row.cast.id) : null;
        if (!card) return [row];
        const description = card.description || '', name = card.name || row.cast.name;
        const pictures = newPictures.get(card.id);
        if (!pictures && description === (row.cast.description || '') && name === row.cast.name) return [row];
        changed = true;
        const cast = {...row.cast, description, name, ...(pictures ? {pictures} : {})};
        if (name !== row.cast.name) {
            if (!handles.has(card.id)) {
                let handle = name, number = 1;
                while (taken.has(handle)) handle = `${name} (${++number})`;
                taken.add(handle); handles.set(card.id, handle);
            }
            delete cast.handle;
            if (handles.get(card.id) !== name) cast.handle = handles.get(card.id);
        }
        if (!pictures || !IMAGE.test(row.file || '')) return [{...row, cast}];
        // The card's pictures take the place of its first picture row, with that row's settings (turned off stays off).
        const first = rows.find(other => other?.cast?.id === card.id && IMAGE.test(other.file || ''));
        return row === first ? pictures.map(file => ({...row, file, cast})) : [];
    });
    return changed ? result : null;
}

// `rows` with the card `id`'s rows recording which pictures the @ mention copied (cast.pictures, read by withCardWords).
// Page only: prompt_references.js sends a card row's id alone.
export function withPictureRecord(rows, id) {
    const pictures = rows.filter(row => row?.cast?.id === id && IMAGE.test(row.file || '')).map(row => row.file);
    if (!pictures.length) return rows;
    const cast = {...rows.find(row => row?.cast?.id === id).cast, pictures};
    return rows.map(row => row?.cast?.id === id ? {...row, cast} : row);
}

// The media list without the pictures (and voice) of cards `text` no longer @-mentions, or null when there are none.
// Such rows stayed after their mention was deleted, still counted toward "Up to 3 characters", and LTX-2.3 does not use
// them. Kept: rows of cards picked a moment ago whose name is being typed (`pending`, id -> handle), rows turned off
// (their name stays in the prompt as a placeholder), and everything that is not a card's.
export function withoutUnmentioned(rows, text, pending = new Map()) {
    const kept = new Set(mentionedIds(text, rows));
    let dropped = false;
    const result = rows.filter(row => {
        const id = row?.cast?.id;
        if (!id || kept.has(id) || pending.has(id) || row.enabled === false) return true;
        dropped = true;
        return false;
    });
    return dropped ? result : null;
}

// `text` with each @handle of a card whose handle changed between the media lists `before` and `after` written anew.
export function renamedMentions(text, before, after) {
    const now = new Map(castInRows(after).map(person => [person.id, person.handle]));
    const people = castInRows(before);
    let result = '', at = 0;
    for (const range of mentionRanges(String(text ?? ''), people)) {
        const person = people.find(other => other.handle === range.name), handle = person && now.get(person.id);
        if (!handle || handle === range.name) continue;
        result += text.slice(at, range.start) + '@' + handle;
        at = range.end;
    }
    return at ? result + text.slice(at) : text;
}

// After the cards in `before` became `after` in the media node's list: each prompt the node feeds, and its saved
// versions, calls renamed cards by their new handles.
export function renameMentions(mediaNode, before, after) {
    for (const node of mediaNode?.graph?._nodes || mediaNode?.graph?.nodes || []) {
        const prompt = node.widgets?.find(widget => widget.name === 'text');
        if (!prompt || mediaNodeOf(node) !== mediaNode) continue;
        const versions = node.properties?.freevideo_prompt_versions;
        for (const side of ['original', 'rewritten']) {
            if (typeof versions?.[side] === 'string') versions[side] = renamedMentions(versions[side], before, after);
        }
        const value = renamedMentions(prompt.value, before, after);
        if (value === prompt.value) continue;
        prompt.value = value; prompt.callback?.(value); node.graph?.change?.();
        window.dispatchEvent(new CustomEvent('freevideo-reference-prompt', {detail: node.id}));
    }
}
