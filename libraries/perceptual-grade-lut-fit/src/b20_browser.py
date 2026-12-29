"""Exercise the delivered blind review in offline Chromium on a remote worker."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape


_CHECK = r"""
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const root = resolve(process.env.B20_REVIEW);
const keyPath = resolve(process.env.B27_KEY || resolve(root, 'reveal/key.json'));
const key = JSON.parse(await readFile(keyPath, 'utf8'));
const manifestPath = process.env.B27_MANIFEST || resolve(root, 'reveal/manifest.json');
const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
const b21 = manifest.study === 'B21';
const b23 = manifest.study === 'B23';
const b27 = manifest.study === 'B27';
const combined = b27 && manifest.round === 2;
const hasTie = b23 || b27;
const numbered = b21 || hasTie;
assert.equal(key.study_id, manifest.study_id);
const ids = key.pairs.map(pair => pair.pair);
const fullIds = Array.from({length: numbered ? ids.length : 384}, (_, i) => String(i + 1).padStart(3, '0'));
const short = !numbered && ids.length < fullIds.length;
const blockSize = short || numbered ? 16 : 32;
const label = numbered ? manifest.label : short ? 'B20-short' : 'B20';
if (b21) assert.match(label, /^B21-round-[0-9]{3}$/);
if (b23) assert.match(label, /^B23-round-00[12]$/);
if (b27) assert.equal(label, combined ? 'B27-round-002' : 'B27-round-001');
const viewerURL = pathToFileURL(resolve(root, 'index.html')).href;
const hdr = id => combined && Number(id) > manifest.sdr_pairs;
const renditionURL = (id, side) => new URL('pairs/' + id + '-' + side + (hdr(id) ? '.png' : '.jpg'), viewerURL).href;
const downloadName = label + '-scores';
const header = numbered ? 'pair,choice,notes,study_id' : 'pair,choice,notes';
const suffix = numbered ? ',' + key.study_id : '';
if (numbered) assert.deepEqual(ids, fullIds);
const blank = await readFile(resolve(root, 'scores.csv'), 'utf8');
assert.equal(blank, [header, ...ids.map(id => id + ',,' + suffix), ''].join('\n'));
const {chromium} = await import(pathToFileURL(resolve(process.env.NPM, 'node_modules/playwright-core/index.mjs')).href);
const browser = await chromium.launch({
  executablePath: resolve(process.env.BROWSER, 'chrome'),
  args: ['--no-sandbox','--disable-dev-shm-usage','--disable-gpu','--disable-gpu-compositing']
});
try {
  const page = await browser.newPage({offline: true, viewport: {width: 1280, height: 800}});
  page.setDefaultTimeout(8000);
  const errors = [];
  const imageURLs = new Set(ids.flatMap(id => ['A', 'B'].map(side => renditionURL(id, side))));
  page.on('pageerror', error => errors.push(error));
  page.on('request', request => {
    const url = request.url();
    if (/^https?:|\/reveal\//.test(url) || (/\.(jpg|png)$/.test(url) && !imageURLs.has(url))) {
      errors.push(Error('Unexpected request ' + url));
    }
  });
  const el = id => page.locator('#' + id);
  const click = id => el(id).click();
  const press = key => page.keyboard.press(key);
  const scored = async count => assert.equal(await el('bar').evaluate(b => b.value), count);
  const visible = async mode => {
    assert.equal(await el('A').isVisible(), mode !== 'B');
    assert.equal(await el('B').isVisible(), mode !== 'A');
    assert.equal(await page.locator('#views [aria-pressed=true]').getAttribute('data-view'), mode);
  };
  async function checkViewButtons(viewer, minWidth) {
    const pane = await viewer.locator('#stage .pane:visible').last().boundingBox();
    const buttons = viewer.locator('#views button');
    assert.equal(await buttons.count(), 3);
    const end = await buttons.last().boundingBox();
    const gap = end.y - (pane.y + pane.height);
    assert(gap >= 0 && gap <= 24, 'View buttons should sit just below the panes');
    assert(Math.abs(end.x + end.width - pane.x - pane.width) <= 1, 'Align controls to the right pane edge');
    assert(await buttons.evaluateAll((items, width) => items.every(button =>
      button.getBoundingClientRect().width >= width && getComputedStyle(button).touchAction === 'manipulation'),
      minWidth));
  }
  async function opened(pair) {
    await page.waitForFunction(({id, urls}) => document.querySelector('#jump').value === id &&
      !document.querySelector('#rating').disabled && document.querySelector('#loading').hidden &&
      ['A', 'B'].every(side => {
        const img = document.querySelector('#' + side + ' img');
        return img && img.complete && img.naturalWidth && img.src === urls[side];
      }), {id:pair, urls:{A:renditionURL(pair, 'A'), B:renditionURL(pair, 'B')}});
    await visible(key.pairs.find(p => p.pair === pair).first);
    assert.equal(await el('fit').getAttribute('aria-pressed'), 'true');
    if (combined) {
      assert.equal(await el('range').innerText(), hdr(pair) ? 'HDR · PQ' : 'SDR');
      const high = await page.evaluate(() => matchMedia('(dynamic-range: high)').matches);
      assert.equal(await el('warning').isVisible(), hdr(pair) && !high);
      assert(await page.locator('#A img').evaluate(img => !CSS.supports('dynamic-range-limit', 'no-limit') ||
        getComputedStyle(img).getPropertyValue('dynamic-range-limit') === 'no-limit'));
    }
  }
  async function jump(pair) {
    await el('jump').selectOption(pair);
  }
  async function download(id) {
    const result = page.waitForEvent('download');
    await click(id);
    const file = await result;
    assert.equal(file.suggestedFilename(), downloadName + '.' + id);
    return readFile(await file.path(), 'utf8');
  }
  async function upload(id, file) {
    const chooser = page.waitForEvent('filechooser');
    await click(id);
    await (await chooser).setFiles(file);
  }
  const asCSV = text => ({name:'scores.csv', mimeType:'text/csv', buffer:Buffer.from(text)});
  const preload = ids.length > 1
    ? ['A','B'].map(side => page.waitForRequest(r => r.url() === renditionURL(ids[1], side))) : [];
  await page.goto(viewerURL);
  await opened(ids[0]);
  await Promise.all(preload);
  assert.deepEqual(await el('jump').evaluate(select => Array.from(select.options, o => o.value)), ids);
  assert.equal(await el('bar').evaluate(b => b.max), ids.length);
  assert.equal(await page.locator('h1 span').innerText(), label);
  assert((await el('block').innerText()).includes('Block 1 / ' + Math.ceil(ids.length / blockSize)));
  await press('ArrowLeft');
  await opened(ids[0]);
  await scored(0);
  assert(await el('reveal').isHidden());
  if (ids.length === 1) {
    assert(await el('prev').isDisabled() && await el('next').isDisabled());
    assert(await el('advance').isHidden() && await el('unanswered').isHidden());
  }
  assert.equal(await page.locator('#summary tr').count(), 0);
  const blind = await page.locator('body').innerText() + await el('guide').textContent();
  assert(!/B16|B17|B18|B22|AgX|Khronos|ACES|OpenDRT|Power|Pivot|Tail|\.exr|strength|knee|density|softness/i.test(blind));
  assert(!blind.includes(key.study_id));
  if (b27) assert(!/relative chroma|absolute chroma/i.test(blind));
  assert.equal(await page.locator('[data-choice=Tie]').count(), hasTie ? 1 : 0);
  if (hasTie) assert.match(blind, /Same = looks identical · Tie = visible difference, no preference/);

  // View keys must never score. Switching single views keeps the same image coordinates.
  await press('1');
  await visible('A');
  await press('z');
  const position = side => page.locator('#' + side + ' img').evaluate(img =>
    [img.style.left, img.style.top, img.width, img.height]);
  assert(await page.locator('#A img').evaluate(img => img.width === img.naturalWidth));
  await click('in');
  const pane = await page.locator('#A .pane').boundingBox();
  const start = await position('A');
  const x = pane.x + pane.width / 2, y = pane.y + pane.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + 22, y + 16);
  await page.mouse.up();
  const after = await position('A');
  assert.notEqual(after[0], start[0]);
  await press('2');
  await visible('B');
  assert.deepEqual(await position('B'), after);
  await press('3');
  await visible('both');
  await checkViewButtons(page, 110);
  assert.deepEqual(await position('A'), await position('B'));
  await press('f');
  assert.equal(await el('fit').getAttribute('aria-pressed'), 'true');
  await press('4');
  await scored(0);

  // Text and dialogs do not steal choices from the current case.
  await click('help');
  await press('a');
  await press('ArrowRight');
  await press('Escape');
  await el('notes').focus();
  await page.keyboard.type('123abstn');
  await press('ArrowLeft');
  await press('ArrowRight');
  assert.equal(await el('notes').inputValue(), '123abstn');
  assert.equal(await el('jump').inputValue(), ids[0]);
  await visible('both');
  await scored(0);
  const note = 'A, "fine"\n第二行';
  await el('notes').fill(note);
  await press('Escape');
  await press('t');
  if (hasTie) {
    if (ids.length > 1) await opened(ids[1]);
    await scored(1);
    assert.deepEqual(JSON.parse(await download('json')).scores[0], {pair:ids[0], choice:'Tie', notes:note});
    assert((await download('csv')).includes(ids[0] + ',Tie,'));
    await click('undo');
    await opened(ids[0]);
  }
  await scored(0);
  if (numbered && ids.length < 11) {
    // A final round can have only one eligible pair. Score it in place.
    const labels = hasTie ? ['Tie', 'Same', 'A', 'B', 'Neither'] : ['A', 'B', 'Same', 'Neither'];
    const expected = ids.map((pair, i) => ({pair, choice:labels[i % labels.length], notes:i ? '' : note}));
    for (const [i, row] of expected.entries()) {
      assert(await el('reveal').isHidden());
      await press(row.choice[0].toLowerCase());
      if (i + 1 < ids.length) await opened(ids[i + 1]);
      await scored(i + 1);
    }
    assert.deepEqual(JSON.parse(await download('json')), {study_id:key.study_id, scores:expected});
  } else {
    await press('a');
    await opened(ids[1]);
    await press('b');
    await opened(ids[2]);
    await page.keyboard.down('s');
    await opened(ids[3]);
    await page.keyboard.down('s'); // A held key repeats while the next pair is displayed.
    await page.keyboard.up('s');
    await scored(3);
    await press('n');
    await opened(ids[4]);
    await scored(4);
    await click('undo');
    await opened(ids[3]);
    await scored(3);
    await page.locator('[data-choice=Neither]').click();
    await opened(ids[4]);
    await page.reload();
    await opened(ids[4]);
    await press('ArrowLeft');
    await opened(ids[3]);
    await press('ArrowRight');
    await opened(ids[4]);
    await scored(4);
    await jump(ids[0]);
    await opened(ids[0]);
    assert.equal(await el('notes').inputValue(), note);
    await press('b');
    await opened(ids[1]);
    await click('undo');
    await opened(ids[0]);
    assert.equal(await page.locator('[data-choice=A]').getAttribute('aria-pressed'), 'true');
    await press('a');
    await opened(ids[1]);
    const csv = await download('csv');
    assert(csv.startsWith(header + '\r\n' + ids[0] + ',A,"A, ""fine""\n第二行"' + suffix + '\r\n'));
    assert.equal(csv.split(key.study_id).length - 1, numbered ? ids.length : 0);
    const json = JSON.parse(await download('json'));
    assert.equal(json.study_id, key.study_id);
    assert.deepEqual(json.scores.map(row => row.pair), ids);
    assert.deepEqual(json.scores.slice(0, 4).map(row => row.choice), ['A','B','Same','Neither']);
    assert.deepEqual(json.scores[0], {pair:ids[0], choice:'A', notes:note});
    assert(!JSON.stringify(json).includes('.exr'));

    // Hold one member of a real pair. A late decode must never replace the next case.
    await page.evaluate(([delayed, failed]) => {
      const decode = HTMLImageElement.prototype.decode;
      window.restoreDecode = () => { HTMLImageElement.prototype.decode = decode };
      const gate = new Promise(resolve => { window.release = resolve });
      HTMLImageElement.prototype.decode = async function() {
        await decode.call(this);
        if (this.alt === 'Pair ' + delayed + ', rendition B') {
          window.waiting = true;
          await gate;
          window.finished = true;
        }
        if (this.alt === 'Pair ' + failed + ', rendition A') throw Error('Simulated image failure');
      };
    }, [ids[6], ids[10]]);
    await jump(ids[6]);
    await page.waitForFunction(() => window.waiting);
    assert(await el('rating').evaluate(f => f.disabled));
    await press('s');
    await scored(4);
    await press('ArrowRight');
    await opened(ids[7]);
    await page.evaluate(() => window.release());
    await page.waitForFunction(() => window.finished);
    await opened(ids[7]);
    await jump(ids[10]);
    await page.waitForFunction(id => document.querySelector('#loading').textContent.includes(id), ids[10]);
    assert(await el('rating').evaluate(f => f.disabled));
    await press('a');
    await scored(4);
    await page.evaluate(() => window.restoreDecode());
    await press('ArrowLeft');
    await opened(ids[9]);

    // Imports must preserve prior work on error, support restore and resume at the first unscored pair.
    async function rejectCSV(text) {
      const bad = page.waitForEvent('dialog').then(async error => {
        await error.dismiss();
        assert.equal(error.type(), 'alert');
      });
      await upload('import', asCSV(text));
      await bad;
      await scored(4);
      assert.equal(await el('jump').inputValue(), ids[9]);
    }
    await rejectCSV(csv.replace(ids[0] + ',A,', ids[0] + ',C,'));
    if (numbered) {
      // Even a single foreign identifier on an unscored row invalidates the entire import.
      await rejectCSV(blank.replace(ids.at(-1) + ',,,' + key.study_id, ids.at(-1) + ',,,' + '0'.repeat(64)));
      await rejectCSV(blank.replaceAll(key.study_id, '1'.repeat(64)));
      await rejectCSV(['pair,choice,notes', ...ids.map(id => id + ',,')].join('\n'));
    } else {
      await rejectCSV(['pair,choice,notes,study_id', ...ids.map(id => id + ',,,' + key.study_id)].join('\n'));
    }
    if (short) {
      // Scores from excluded cases must not move the resume point or appear in exports.
      const rows = fullIds.map(id => id + ',' + (id === ids[2] ? '' : 'B') + ',note ' + id);
      page.once('dialog', dialog => dialog.accept());
      await upload('import', asCSV(['pair,choice,notes', ...rows].join('\r\n')));
      await opened(ids[2]);
      await scored(ids.length - 1);
      assert.equal(await el('notes').inputValue(), 'note ' + ids[2]);
      const imported = JSON.parse(await download('json'));
      assert.deepEqual(imported.scores, ids.map(pair => ({
        pair, choice: pair === ids[2] ? '' : 'B', notes: 'note ' + pair
      })));
    }
    if (combined) {
      // Carry forward only the original SDR cases and resume at the first blank HDR case.
      const count = manifest.sdr_pairs;
      const original = [header, ...ids.slice(0, count).map(id =>
        id + ',A,original,' + manifest.original_study_id)].join('\r\n');
      await rejectCSV(original.replace(manifest.original_study_id, key.study_id));
      await rejectCSV(original.replace(ids[1] + ',A,', ids[0] + ',A,'));
      page.once('dialog', dialog => dialog.accept());
      await upload('import', asCSV(original));
      await opened(ids[count]);
      await scored(count);
      await press('ArrowLeft');
      await opened(ids[count - 1]);
      assert.equal(await el('notes').inputValue(), 'original');
      await press('ArrowRight');
      await opened(ids[count]);
      await press('3');
      await visible('both');
      await press('z');
      assert.deepEqual(await position('A'), await position('B'));
      await press('b');
      await opened(ids[count + 1]);
      page.once('dialog', dialog => dialog.accept());
      await upload('import', asCSV(original));
      await page.waitForFunction(() => document.querySelector('#undo').disabled);
      await opened(ids[count + 1]);
      await scored(count + 1);
      const restored = JSON.parse(await download('json'));
      assert.equal(restored.study_id, key.study_id);
      assert.equal(restored.scores[count].choice, 'B');
    }
    page.once('dialog', dialog => dialog.accept());
    await upload('import', resolve(root, 'scores.csv'));
    await opened(ids[0]);
    await scored(0);
    await upload('import', asCSV(csv));
    await opened(ids[4]);
    await scored(4);
    if (ids.length > blockSize) {
      await jump(ids[blockSize - 1]);
      await opened(ids[blockSize - 1]);
      await press('s');
      await opened(ids[blockSize]);
      assert((await el('block').innerText()).includes('2 / ' + Math.ceil(ids.length / blockSize)));
    }

    // Exercise the end of a long session without replaying every navigation event.
    const [penultimate, last] = ids.slice(-2);
    const partial = csv.replace(/^(\d{3}),,/gm, (row, id) =>
      id === penultimate || id === last ? row : id + (hasTie ? ',Tie,' : ',Same,'));
    page.once('dialog', dialog => dialog.accept());
    await upload('import', asCSV(partial));
    await opened(penultimate);
    await scored(ids.length - 2);
    if (hasTie) assert.equal(JSON.parse(await download('json')).scores[4].choice, 'Tie');
    await press('ArrowRight');
    await opened(last);
    await press('ArrowRight');
    await opened(last);
    await press('n');
    await opened(penultimate);
    await scored(ids.length - 1);
    assert(await el('reveal').isHidden());
    await press('s');
  }
  await el('reveal').waitFor();
  await scored(ids.length);
  if (numbered) {
    // Reopen a completed round through the same CSV import used to restore progress.
    const completed = await download('csv');
    await click('undo');
    await scored(ids.length - 1);
    assert(await el('reveal').isHidden());
    page.once('dialog', dialog => dialog.accept());
    await upload('import', asCSV(completed));
    await el('reveal').waitFor();
    await opened(ids[0]);
    await scored(ids.length);
    const badKey = page.waitForEvent('dialog').then(async error => {
      await error.dismiss();
      assert.equal(error.type(), 'alert');
    });
    await upload('reveal', {name:'key.json', mimeType:'application/json',
                            buffer:Buffer.from(JSON.stringify({...key, study_id:'0'.repeat(64)}))});
    await badKey;
    assert(await el('results').isHidden());
    assert.equal(await page.locator('#summary tr').count(), 0);
  }
  await upload('reveal', keyPath);
  await page.waitForSelector('#results[open]');
  assert.deepEqual(await page.locator('#summary tr td:first-child').allTextContents(), ids);
  const summary = await el('summary').innerText();
  assert(summary.includes('第二行') && summary.includes(key.pairs[0].source));
  assert(!/undefined|NaN/.test(summary));
  if (numbered) {
    const cells = await page.locator('#summary tr').evaluateAll(rows =>
      rows.map(row => ({A:row.cells[2].textContent, B:row.cells[3].textContent})));
    for (const [index, pair] of key.pairs.entries()) {
      for (const side of ['A', 'B']) {
        const item = pair[side], text = cells[index][side];
        if (b27) {
          assert(text.startsWith(item.law === 'relative' ? 'Relative chroma' : 'Absolute chroma'));
          for (const field of ['Strength', 'Knee', 'Density']) {
            assert(text.includes(field + ' ' + item[field.toLowerCase()]));
          }
          continue;
        }
        if (b23) {
          assert(text.startsWith(item.softness === .75 ? 'B22 · Shape 0' : 'B23'));
          for (const field of ['Softness', 'Strength', 'Knee', 'Density']) {
            assert(text.includes(field + ' ' + Number(item[field.toLowerCase()].toFixed(4))));
          }
          continue;
        }
        assert(text.startsWith(item.family ? item.dctl + ' · ' + item.family : item.dctl));
        if (item.path) assert(text.includes(item.path === 'shared' ? 'Shared Path' : 'Original Lightness'));
        if (item.geometry) assert(text.includes('Geometry ' + item.geometry));
        for (const [name, field] of Object.entries({
          strength:'Strength', edge:'Edge Retention', density:'Density', saturation:'Saturation',
          knee:item.family === 'B' ? 'Protection' : 'Knee', shape:item.family === 'D' ? 'Tail' : 'Shape'
        })) {
          if (name in item) assert(text.includes(field + ' ' + Number(item[name].toFixed(4))));
          else assert(!text.includes(field + ' '));
        }
      }
    }
    if (key.pairs.some(pair => [pair.A, pair.B].some(item => item.dctl === 'B17'))) {
      assert.match(await el('resultsNote').innerText(), /B17.*models A and B.*same family of curves.*Protection/);
    }
  }
  await press('Escape');
  await page.setViewportSize({width: 390, height: 820});
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  const phone = await browser.newPage({offline: true, isMobile: true, hasTouch: true,
    viewport: {width: 390, height: 820}});
  phone.on('pageerror', error => errors.push(error));
  await phone.goto(viewerURL);
  await phone.waitForSelector('#rating:enabled');
  for (const mode of ['A', 'B', 'both']) {
    const button = phone.locator('#views [data-view=' + mode + ']');
    await button.tap();
    await button.tap();
    assert.equal(await button.getAttribute('aria-pressed'), 'true');
    assert.equal(await phone.locator('#jump').inputValue(), ids[0]);
    assert.equal(await phone.locator('#bar').evaluate(bar => bar.value), 0);
    assert(await phone.evaluate(() => visualViewport.scale === 1 && document.documentElement.scrollWidth <= 390));
  }
  await checkViewButtons(phone, 95);
  if (errors.length) throw errors[0];
} finally {
  await browser.close();
}
"""


class B20BrowserTest(unittest.TestCase):
    def test_offline_review(self):
        with TemporaryDirectory(dir="/tmp") as home:
            config = Path(home) / "fonts.conf"
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{home}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK],
                           env=env, timeout=120, check=True)
