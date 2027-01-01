"""Exercise anonymous preference and matching packets without a web server."""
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
const root = resolve(process.env.JMH_REVIEW);
const key = JSON.parse(await readFile(process.env.JMH_KEY, 'utf8'));
const matching = key.pairs[0].first === 'R';
const toningReview = key.label.startsWith('PG-Toning-');
const blockReview = toningReview || key.label.startsWith('PG-HK-');
const query = blockReview || key.label.startsWith('PG-Tone-') ? '?study=' + key.study_id : '';
const viewer = pathToFileURL(resolve(root, 'index.html')).href;
const {chromium} = await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser = await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-gpu','--disable-gpu-compositing']});
try {
  const page = await browser.newPage({offline:true, viewport:{width:1280,height:800}});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('request', r => {
    if (r.url() === viewer) return;
    const {pathname, search} = new URL(r.url());
    if (!/\/pairs\/\d{3}-(O|[ABR][12])\.jpg$/.test(pathname) || search !== query) errors.push(r.url());
  });
  const el = id => page.locator('#' + id);
  const press = key => page.keyboard.press(key);
  const voteCount = async n => assert.equal(await el('bar').evaluate(b => b.value), n);
  const ready = async i => {
    await page.waitForFunction(pair => !document.querySelector('#rating').disabled &&
      document.querySelector('#jump').value === pair && document.querySelector('#loading').hidden, key.pairs[i].pair);
    const item = key.pairs[i];
    assert.equal(await el('instruction').innerText(), item.instruction ??
      (item.direction === 'deeper' ? 'Deepen' : 'Lift') + ' the darkest tones');
    if (!matching && item.instruction) {
      assert.equal(await el('topic').innerText(), toningReview ? 'Shadow toning' : blockReview ? 'Color & tone' : 'Tone');
      if (toningReview) assert.match(await el('guide').textContent(), /same tint settings/);
      assert.equal(await page.title(), key.label + ' · Blind review');
      const caption = await page.locator('h1 .caption').innerText();
      if (blockReview) assert.equal(caption, '/ Block ' + item.block + ' of 3 · ' + (1 + i % 32) + ' / 32');
      else assert(caption.endsWith(key.label.split('-').pop()));
      assert.equal(await page.locator('[data-view=R]').count(), 0);
    }
    assert.equal(await page.locator('#views [aria-pressed=true]').getAttribute('data-view'), item.first);
  };
  const view = async (id, suffix) => {
    assert(await el(id).isVisible());
    assert.equal(await el(id).locator('img').getAttribute('src'), 'pairs/001-' + suffix + '.jpg' + query);
  };
  const download = async id => {
    const event = page.waitForEvent('download');
    await el(id).click();
    const file = await event;
    assert.equal(file.suggestedFilename(), key.label + '-scores.' + id);
    return readFile(await file.path(), 'utf8');
  };
  await page.goto(viewer);
  await ready(0);
  if (matching) {
    await view('A','R2');
    await press('4');
    await view('A','R1');
    await press('2');
    await view('B','B1');
    await press('r');
    await view('A','R1');
    await press('5');
    await view('A','R2');
  }
  await press('1');
  await view('A','A2');
  await press('0');
  await view('A','O');
  await press('4');
  await view('A','A1');
  await press('z');
  await el('in').click();
  const position = id => el(id).locator('img').evaluate(img => [img.style.left, img.style.top, img.width, img.height]);
  const pane = await el('A').locator('.pane').boundingBox();
  const x = pane.x + pane.width / 2, y = pane.y + pane.height / 2;
  await page.mouse.move(x,y);
  await page.mouse.down();
  await page.mouse.move(x+40,y+25);
  await page.mouse.up();
  const after = await position('A');
  if (matching) {
    await press('r');
    await view('A','R1');
    assert.deepEqual(await position('A'),after);
  }
  await press('2');
  await view('B','B1');
  assert.deepEqual(await position('B'),after);
  await press('3');
  await press('5');
  await view('A','A2');
  await view('B','B2');
  await press('0');
  for (const side of 'AB') await view(side,'O');
  await press('0');
  await press('f');
  await view('A','A2');
  await view('B','B2');
  await voteCount(0);
  await el('help').click();
  await press('a');
  await press('Escape');
  await el('notes').focus();
  await page.keyboard.type('abstn123045');
  await press('ArrowRight');
  const notes = 'A, "fine"\n第二行';
  await el('notes').fill(notes);
  await press('Escape');
  assert.equal(await el('jump').inputValue(),'001');
  await voteCount(0);
  await press('t');
  if (key.pairs.length > 1) await ready(1);
  await voteCount(1);
  await el('undo').click();
  await ready(0);
  await voteCount(0);
  await press('a');
  if (key.pairs.length > 1) await ready(1);
  await page.reload();
  await ready(key.pairs.length > 1 ? 1 : 0);
  await voteCount(1);
  const scores = JSON.parse(await download('json'));
  assert.equal(scores.study_id, key.study_id);
  assert.deepEqual(scores.scores[0], {pair:'001',choice:'A',notes});
  assert.deepEqual(scores.scores.map(r=>r.pair), key.pairs.map(r=>r.pair));
  const csv = await download('csv');
  assert(csv.includes('001,A,"A, ""fine""\n第二行",' + key.study_id));
  const upload = async text => {
    const accepted = page.waitForEvent('dialog').then(async d => {assert.equal(d.type(),'confirm'); await d.accept()});
    await el('csvFile').setInputFiles({name:'resume.csv',mimeType:'text/csv',buffer:Buffer.from(text)});
    await accepted;
  };
  await upload((await readFile(resolve(root,'scores.csv'),'utf8')));
  await page.waitForFunction(() => document.querySelector('#bar').value === 0);
  await ready(0);
  await el('csvFile').setInputFiles({name:'resume.csv',mimeType:'text/csv',buffer:Buffer.from(csv)});
  await page.waitForFunction(() => document.querySelector('#bar').value === 1);
  await ready(key.pairs.length > 1 ? 1 : 0);
  assert.deepEqual(JSON.parse(await download('json')),scores);
  if (blockReview) {
    for (const n of [32,64,96]) {
      const partial = key.pairs.map(({pair},i) => [pair,i < n-1 ? 'Same' : '','',key.study_id].join(','));
      await upload(['pair,choice,notes,study_id', ...partial].join('\n'));
      await ready(n-1);
      await press('s');
      if (n < 96) {
        await ready(n);
        assert(await el('rest').isVisible());
        await press('a');
        await press('ArrowLeft');
        await ready(n);
        await el('rest').locator('button').click();
      } else {
        assert(!(await el('rest').isVisible()));
        assert.equal(await el('count').innerText(), 'Complete');
        assert(JSON.parse(await download('json')).scores.every(r => r.choice === 'Same'));
      }
      await voteCount(n);
    }
    await upload(csv);
    await ready(1);
  }
  if (key.pairs.length > 1) {
    // Delay one small image and fail another. Neither case may expose a partial pair.
    await page.evaluate(() => {
      const decode = HTMLImageElement.prototype.decode;
      const gate = new Promise(resolve => {window.release = resolve});
      HTMLImageElement.prototype.decode = async function() {
        await decode.call(this);
        if (new URL(this.src).pathname.endsWith('001-A1.jpg')) {
          if (window.fail) throw Error('Deliberate failure');
          window.waiting = true;
          await gate;
          window.released = true;
        }
      };
    });
    await press('ArrowLeft');
    await page.waitForFunction(() => window.waiting);
    await press('n');
    await voteCount(1);
    assert(await el('rating').evaluate(field => field.disabled));
    assert(await page.locator('#choices button').first().isDisabled());
    assert.equal(await page.locator('.pane img').count(),0);
    await press('ArrowRight');
    await ready(1);
    await page.evaluate(() => window.release());
    await page.waitForFunction(() => window.released);
    await ready(1);
    assert.equal(await page.locator('.pane img[src*="001-"]').count(),0);
    await page.evaluate(() => {window.fail=true});
    await press('ArrowLeft');
    await page.locator('#loading.error').waitFor();
    assert(await el('rating').evaluate(field => field.disabled));
    assert(await page.locator('#choices button').first().isDisabled());
    await voteCount(1);
  }
  await page.close();
  const phone = await browser.newPage({offline:true, isMobile:true, hasTouch:true, viewport:{width:390,height:820}});
  phone.on('pageerror', e => errors.push(e.message));
  await phone.goto(viewer);
  await phone.waitForSelector('#rating:enabled');
  for (const mode of (matching ? ['R','A','B','both'] : ['A','B','both'])) {
    const button = phone.locator('[data-view=' + mode + ']');
    await button.tap();
    await button.tap();
    assert.equal(await button.getAttribute('aria-pressed'), 'true');
    assert(await button.evaluate((b,min)=>b.getBoundingClientRect().width >= min &&
      getComputedStyle(b).touchAction === 'manipulation', matching ? 75 : 95));
    assert(await phone.evaluate(()=>visualViewport.scale===1 && document.documentElement.scrollWidth<=390));
  }
  await phone.locator('[data-level="0"]').tap();
  assert.equal(await phone.locator('.pane img[src$="-O.jpg' + query + '"]').count(),2);
  assert.deepEqual(errors,[]);
} finally {
  await browser.close();
}
"""


class JMhBlindBrowserTest(unittest.TestCase):
    def test_offline_review(self):
        with TemporaryDirectory(dir="/tmp") as home:
            config = Path(home) / "fonts.conf"
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{home}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK],
                           env=env, timeout=120, check=True)
