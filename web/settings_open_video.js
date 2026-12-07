// Settings › Models in an open-model mode (Wan 2.2 or LTX-2.3): the video model's own card, in place of MiniMax H3's
// installer card. LTX-2.3 reads its folder's state from /freevideo/ltx-model (freevideo_engine/ltx_pack.py): files
// missing or not yet checked, and one check-and-repair at a time (only missing or different files are fetched, from the
// pinned revision). Wan 2.2 has no repair here; the launcher installs and repairs it.
import { el, icon, tip, button, row, card, groupHead, groupNote, bar, radioList } from './settings_kit.js';
import { gib } from './settings_words.js';

export function openVideoCard({api, t, ltx, label, isOpen}) {
    const wrap = el('div', 'st-open-video');
    const r = row({iconName: 'cube', title: label, sub: '', cls: 'st-mrow'});
    const size = el('span', 'st-sz');
    const act = button(t('Check files', '检查文件'), {iconName: 'check', kind: 'fill'}); act.hidden = true;
    const stop = button(t('Stop', '停止'), {iconName: 'stop'}); stop.hidden = true;
    const meter = bar('st-mbar'); meter.hidden = true;
    r.end.append(size, act, stop); r.element.append(meter);
    wrap.append(groupHead(t('Video model', '视频模型')), card(r.element));
    if (!ltx) {
        r.sub.textContent = t('Installed and repaired by the FreeVideo launcher', '由 FreeVideo 启动器安装和修复');
        return {element: wrap};
    }
    let timer;
    const say = (text, cls = '') => { r.sub.textContent = text; r.sub.className = cls; r.sub.hidden = !text; };
    const FAILED = {
        disk_space: ['Not enough disk space for the missing files.', '磁盘空间不足，无法下载缺少的文件。'],
        offline: ['The network is unavailable, so the missing files could not be downloaded.', '网络不通，无法下载缺少的文件。'],
        integrity_failed: ['A downloaded file did not pass its check. Try again.', '下载的文件未通过校验，请重试。'],
        busy: ['The model is being checked or downloaded elsewhere. Try again shortly.', '模型正在别处检查或下载，请稍后重试。'],
    };
    async function call(options) {
        const response = await api.fetchApi('/freevideo/ltx-model', {cache: 'no-store', ...options});
        const value = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(value.reason || response.statusText);
        return value;
    }
    function paint(value) {
        clearTimeout(timer);
        const install = value?.install || {state: 'idle'};
        act.hidden = stop.hidden = meter.hidden = true;
        size.textContent = value?.total_bytes ? t('About {size}', '约 {size}', {size: gib(value.total_bytes)}) : '';
        r.element.querySelector('.st-ic').classList.toggle('is-ok', !!value?.ready && install.state !== 'running');
        if (value?.folder) tip(r.title, label, value.folder);
        if (install.state === 'running') {
            const total = install.total || 0, done = install.done || 0;
            meter.hidden = false; meter.set(total ? done / total : null); stop.hidden = false;
            say(install.phase === 'download'
                ? t('Downloading {done} / {total}', '正在下载 {done} / {total}', {done: gib(done), total: gib(total)})
                : t('Checking files {done} / {total}', '正在检查文件 {done} / {total}', {done: gib(done), total: gib(total)}), 'is-accent');
            timer = setTimeout(read, 1000);
            return;
        }
        if (value?.error || !value?.folder) {
            say(value?.error || t('The model folder could not be read', '无法读取模型文件夹'), 'is-warn');
            return;
        }
        const missing = value.missing?.length || 0, unchecked = value.unchecked?.length || 0;
        if (install.state === 'failed') say(t(...(FAILED[install.reason] || ["The check didn't finish. Try again.", '检查未完成，请重试。'])), 'is-warn');
        else if (install.state === 'cancelled') say(t('Stopped; downloaded parts are kept', '已停止，已下载的部分会保留'), 'is-warn');
        else if (missing) say(t('{count} files missing · {size} to download', '缺少 {count} 个文件 · 需下载 {size}', {count: missing, size: gib(value.missing_bytes)}), 'is-warn');
        else if (unchecked) say(t('{count} files not checked yet', '{count} 个文件尚未检查', {count: unchecked}));
        else say(t('Ready · every file matches the pinned release', '已就绪 · 所有文件与固定版本一致'));
        if (missing || unchecked || install.state === 'failed' || install.state === 'cancelled') {
            act.hidden = false;
            act.replaceChildren(icon(missing ? 'down' : 'check', 'fv-i s'), el('span', 'st-btn-t', missing ? t('Download missing', '下载缺少的文件') : t('Check files', '检查文件')));
            tip(act, missing ? t('Download missing', '下载缺少的文件') : t('Check files', '检查文件'),
                missing ? t('Fetch only the missing files from the pinned release; nothing of MiniMax H3', '只从固定版本下载缺少的文件，不含任何 MiniMax H3 文件')
                    : t('Hash-check the files once; later checks read nothing', '对文件做一次校验，之后不再重复读取'));
        }
    }
    // The first read runs while the dialog is being built (not yet open); later polls stop once it is closed.
    async function read(first = false) {
        if (!first && !isOpen()) return;
        try { paint(await call()); } catch { say(t('Not available right now', '暂时无法读取'), 'is-warn'); }
    }
    const post = action => call({method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({action})});
    act.onclick = async () => { act.disabled = true; try { paint(await post('check')); } catch { say(t('Not available right now', '暂时无法读取'), 'is-warn'); } finally { act.disabled = false; } };
    stop.onclick = async () => { try { paint(await post('cancel')); } catch { /* the next read says */ } };
    say(t('Reading…', '正在读取…'));
    read(true);
    wrap.append(secondCard({api, t}));
    return {element: wrap};
}

// LTX-2.3's second card (freevideo_engine/ltx_devices.py): it holds part of the video model and the text encoder, so one
// video runs faster with less system memory. Automatic leaves out cards the user's CUDA_VISIBLE_DEVICES hides; a card
// chosen here is used anyway. The page names cards by nvidia-smi index, never by UUID.
function secondCard({api, t}) {
    const part = el('div', 'st-second-gpu');
    const gb = bytes => `${Math.round(bytes / 2 ** 30)} GB`;
    const WHY = {memory: t('Too little video memory (6 GB or more needed)', '显存不足（需要 6 GB 以上）'),
        old: t('Too old for this model', '显卡架构太旧，不支持此模型')};
    async function call(options) {
        const response = await api.fetchApi('/freevideo/ltx-second-gpu', {cache: 'no-store', ...options});
        const value = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(value.reason || response.statusText);
        return value;
    }
    function draw(value) {
        part.replaceChildren(groupHead(t('Second graphics card', '第二张显卡')));
        if (!value?.main) { part.append(groupNote(t('No graphics card could be read.', '读不到显卡信息。'))); return; }
        if (!value.cards.length) {
            part.append(groupNote(t('Only one graphics card in this computer: the video uses {name}.', '本机只有一张显卡：视频使用 {name}。', {name: value.main.name})));
            return;
        }
        const select = el('select');
        const named = index => value.cards.find(c => c.index === index);
        const add = (id, text) => { const option = el('option', '', text); option.value = String(id); select.append(option); };
        add('auto', t('Automatic', '自动'));
        for (const c of value.cards) add(c.index, `${c.name} · ${gb(c.total_bytes)}`);
        add('off', t('Off: use only {name}', '关闭：只用 {name}', {name: value.main.name}));
        select.value = String(value.choice);
        const list = radioList(select, {label: t('Second graphics card', '第二张显卡'), describe: id => {
            if (id === 'auto') return {sub: value.auto != null
                ? t('Now {name}', '当前：{name}', {name: named(value.auto)?.name || ''})
                : t('None now: no card fits, or CUDA_VISIBLE_DEVICES hides them. Choose one below to use it anyway.', '当前没有：没有合适的显卡，或被 CUDA_VISIBLE_DEVICES 隐藏。可在下方直接选择。')};
            if (id === 'off') return {sub: t('Slower; needs more system memory', '更慢，占用更多内存')};
            const c = named(Number(id));
            return {sub: c?.unusable ? WHY[c.unusable] : t('Holds part of the video model and reads the prompt', '承担部分视频模型并读取提示词')};
        }});
        select.addEventListener('change', async () => {
            const choice = select.value === 'auto' || select.value === 'off' ? select.value : Number(select.value);
            select.disabled = true;
            try { draw(await call({method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({choice})})); }
            catch { select.disabled = false; select.value = String(value.choice); }
        });
        part.append(list);
        const note = value.variable
            ? t('FREEVIDEO_LTX_SECOND_GPU is set on this computer, so it decides instead of this choice.', '本机设置了 FREEVIDEO_LTX_SECOND_GPU，它优先于这里的选择。')
            : t('The main card is {name}. The change applies from the next video.', '主显卡是 {name}。更改从下一个视频起生效。', {name: value.main.name});
        part.append(groupNote(note));
    }
    part.append(groupHead(t('Second graphics card', '第二张显卡')), groupNote(t('Reading…', '正在读取…')));
    call().then(draw).catch(() => part.replaceChildren(groupHead(t('Second graphics card', '第二张显卡')), groupNote(t('Not available right now', '暂时无法读取'))));
    return part;
}
