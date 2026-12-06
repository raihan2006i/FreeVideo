// LTX-2.3 mode's use of character, scene and prop cards in the media list (video_engine.js CARDS).
// The card's words reach the prompt (freevideo_engine/ltx_cast.py); its pictures are references LTX-2.3 cannot use, so a
// card's picture row offers "Use as first frame" in place of the role menu: the card's best whole picture is added as the
// first frame (replacing one already chosen) and the card stays in the list, so its words stay in the prompt.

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
        .replace(/<Subject (\d+)>/g, (all, number) => names.get(number) || all).trim();
    return scene ? capital(scene) : text;
}

// The media list with each card row's description as the card has it now, or null when nothing changed. A card mentioned
// before it was edited keeps its old words in the list (the @ mention copies them), and in LTX-2.3 mode the words are all
// the prompt gets of a card. The name stays: the prompt's @name is matched against it. `library(row)` is as for firstFrameButton; a card it cannot read is left as is.
export async function withCardWords(rows, library) {
    let changed = false;
    const result = await Promise.all(rows.map(async row => {
        if (!row?.cast?.id) return row;
        let card = null;
        try { card = await library(row)?.get(row.cast.id); } catch { return row; }
        if (!card) return row;
        const description = card.description || '';
        if (description === (row.cast.description || '')) return row;
        changed = true;
        return {...row, cast: {...row.cast, description}};
    }));
    return changed ? result : null;
}
