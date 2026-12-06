// LTX-2.3 mode: a video sees a card only through its description. A character saved with an empty one (made from a
// photo, or from uploaded pictures) is described by the picture-reading model (Qwen3-VL-4B, Apache-2.0) from its face
// and front views. Any failure gives '' and the card is saved as it is.

const QUESTION = 'Image 1 is a close-up of one person\'s face and Image 2 is the same person, full body, front view. '
    + 'Write one sentence that describes this person for a video prompt, in this order: apparent age and gender, '
    + 'hair (colour, length, style), facial hair, then every visible piece of clothing with its colour, then shoes. '
    + 'Mention only what the person has: never say what is missing or absent (no "no", "without" or "not"). '
    + 'Start with "a" or "an". Plain words; no name, background, lighting, pose or opinions; at most 40 words.';
const ONE = 'The image shows one person. Write one sentence that describes this person for a video prompt, in this order: '
    + 'apparent age and gender, hair (colour, length, style), facial hair, then every visible piece of clothing with its '
    + 'colour, then shoes. Mention only what the person has: never say what is missing or absent. Start with "a" or "an". '
    + 'Plain words; no name, background, lighting, pose or opinions; at most 40 words.';

// Naming something absent ("no glasses") makes a video model draw it, so such clauses are taken out.
export function cleanDescription(words) {
    return String(words || '').replace(/\s+/g, ' ').trim()
        .replace(/,?\s*(?:and\s+)?(?:with\s+)?(?:no|without)\s+[a-z-]+(?:\s+[a-z-]+){0,2}?(?=\s*(?:,|\.|$|\s(?:wears?|wearing|dressed|in)\b))/gi,
            (clause, at, all) => clause.startsWith(',') && /^\s(?:wears?|wearing|dressed|in)\b/.test(all.slice(at + clause.length)) ? ',' : '')
        .replace(/^\W+/, '').replace(/\s+,/g, ',').trim().slice(0, 1000);
}

export async function describeCard(api, images, {timeout = 180000} = {}) {
    const byLabel = label => images.find(image => image.label === label)?.media;
    const pictures = [byLabel('face'), byLabel('front')].filter(Boolean);
    if (!pictures.length && images[0]?.media) pictures.push(images[0].media);
    if (!pictures.length) return '';
    try {
        const info = await (await api.fetchApi('/freevideo/prompt-vlm')).json();
        if (!info.token) return '';
        const post = async (action, body) => (await api.fetchApi('/freevideo/prompt-vlm/' + action, {method: 'POST',
            headers: {'Content-Type': 'application/json', 'X-FreeVideo-Prompt': info.token}, body: JSON.stringify(body)})).json();
        const started = await post('ask', {questions: [{text: pictures.length > 1 ? QUESTION : ONE,
            images: pictures.map(file => ({file}))}], max_tokens: 200});
        if (!started.job) return '';
        const until = Date.now() + timeout;
        while (Date.now() < until) {
            await new Promise(resolve => setTimeout(resolve, 1000));
            const status = await post('status', {job: started.job});
            if (status.phase === 'complete') return cleanDescription(status.answers?.[0]?.text);
            if (['failed', 'cancelled'].includes(status.phase) || status.error) return '';
        }
        await post('cancel', {job: started.job}).catch(() => {});
    } catch { /* the card is saved without words */ }
    return '';
}
