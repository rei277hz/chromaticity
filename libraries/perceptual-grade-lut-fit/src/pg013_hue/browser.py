"""Offline desktop and phone exercises for the review packet and gamut compression explorer."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape


SETUP = r"""
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium} = await import(pathToFileURL(resolve(process.env.NPM, 'node_modules/playwright-core/index.mjs')));
const browser = await chromium.launch({
  executablePath: resolve(process.env.BROWSER,'chrome'),
  args: ['--no-sandbox','--disable-dev-shm-usage','--disable-gpu','--disable-gpu-compositing']
});
const href = pathToFileURL(resolve(process.env.SITE,'index.html')).href;
const output = name => resolve(process.env.OUTPUT_DIR,name);
const errors = [];
function observe(p) {
  p.setDefaultTimeout(10000);
  p.on('pageerror', e => errors.push(e));
  p.on('request', r => {
    if (r.url() !== href && !/^file:.*\/(?:pairs|repair)\/0[0-4][0-9]-[AB]\.png$/.test(r.url()))
      errors.push(Error('Unexpected resource ' + r.url()));
  });
}
"""

DESIGN = SETUP + r"""
try {
  for (const [name,width] of [['desktop',1220],['phone',390]]) {
    const page=await browser.newPage({offline:true,viewport:{width,height:920},isMobile:width===390});
    observe(page);
    await page.goto(href);
    const text = id => page.locator('#'+id).innerText();
    assert.equal(await text('edge'),'94.14%');
    assert.equal(await page.locator('#rows tr').count(),3);
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.screenshot({path:output(name+'.png'),fullPage:true});
    await page.locator('#a').fill('50');
    assert.equal(await text('amount'),'120.00%');
    assert.equal(await text('beyond'),'100.55%');
    await page.locator('#k').fill('90');
    assert.equal(await text('amount'),'120.00%');
    assert.equal(await text('edge'),'97.28%');
    await page.locator('#reset').click();
    const before = await text('rows');
    await page.selectOption('#n','36.54');
    await page.locator('#h').fill('120');
    assert.notEqual(before,await text('rows'));
    await page.locator('#a').fill('0');
    assert.equal(await text('edge'),'100.00%');
    assert(!/NaN|Infinity/.test(await page.locator('#graph').innerHTML()));
    await page.locator('#reset').click();
    assert.equal(await text('rows'),before);
    if (errors.length) throw errors[0];
  }
} finally { await browser.close(); }
"""

CHECK = SETUP + r"""
const key = JSON.parse(await readFile(process.env.KEY,'utf8'));
try {
  const page = await browser.newPage({offline:true,viewport:{width:1440,height:950}});
  observe(page);
  const el = id => page.locator('#'+id);
  const press = k => page.keyboard.press(k);
  async function ready(pair) {
    await page.waitForSelector('#smoothness:enabled');
    assert.equal(await el('jump').inputValue(), pair);
    for (const side of ['A','B']) {
      const image = el(side).locator('img');
      assert.equal(await image.getAttribute('src'), 'pairs/'+pair+'-'+side+'.png');
      assert.deepEqual(await image.evaluate(i=>[i.naturalWidth,i.naturalHeight]),[1920,1080]);
    }
  }
  async function download(ext) {
    const [file] = await Promise.all([page.waitForEvent('download'), el(ext).click()]);
    assert.equal(file.suggestedFilename(),'PG-Hue-001-scores.'+ext);
    return readFile(await file.path(),'utf8');
  }
  await page.goto(href);
  await ready('001');
  assert.equal(await page.locator('#views [aria-pressed=true]').getAttribute('data-view'),key.pairs[0].first);
  await page.screenshot({path:output('desktop.png')});
  assert(await el('json').isDisabled());
  for (const [k,mode] of [['1','A'],['2','B'],['3','both']]) {
    await press(k);
    assert.equal(await el('A').isVisible(),mode!=='B');
    assert.equal(await el('B').isVisible(),mode!=='A');
  }
  await press('z');
  assert.equal(await el('scale').innerText(),'100%');
  const pos = () => page.locator('.pane img').evaluateAll(images=>images.map(i=>i.style.left));
  const before = await pos();
  const bounds = await page.locator('.pane').first().boundingBox();
  await page.mouse.move(bounds.x+80,bounds.y+80);
  await page.mouse.down();
  await page.mouse.move(bounds.x+140,bounds.y+80);
  await page.mouse.up();
  const after = await pos();
  assert.equal(after[0],after[1]);
  assert.notEqual(before[0],after[0]);
  await press('f');
  await press('a');
  const notes = 'a, "b" → 阴影\nsecond line';
  await el('notes').fill(notes);
  await press('Escape');
  await page.reload();
  await ready('001');
  assert.equal(await el('notes').inputValue(),notes);
  await press('b');
  await ready('002');
  await el('undo').click();
  await ready('001');
  assert.equal(await el('bar').evaluate(b=>b.value),0);
  await press('t');
  await ready('002');
  const backup = await download('csv');
  assert(backup.includes('""b""'));
  await press('s');
  await press('n');
  await ready('003');
  const upload = async text => {
    const dialog = new Promise(resolve => page.once('dialog',async d=>{await d.accept();resolve(d.type())}));
    await el('file').setInputFiles({name:'scores.csv',mimeType:'text/csv',buffer:Buffer.from(text)});
    return dialog;
  };
  assert.equal(await upload(backup.replace(key.study_id,'wrong')),'alert');
  assert.equal(await el('bar').evaluate(b=>b.value),2);
  assert.equal(await upload(backup),'confirm');
  await ready('002');
  assert.equal(await el('bar').evaluate(b=>b.value),1);
  await press('ArrowLeft');
  await ready('001');
  await press('ArrowRight');
  await ready('002');
  // Force an out-of-order decode, then simulate a failed image.
  await page.evaluate(() => {
    window.normal = Image.prototype.decode;
    Image.prototype.decode = function() {
      if (this.src.endsWith('/019-A.png')) return new Promise(r => window.finish = r);
      if (this.src.endsWith('/023-B.png')) return Promise.reject(Error('test'));
      return window.normal.call(this);
    };
  });
  await el('jump').selectOption('019');
  assert(await el('preference').locator('button').first().isDisabled());
  await press('a');
  await el('jump').selectOption('037');
  await ready('037');
  await page.evaluate(()=>window.finish());
  await ready('037');
  assert(await el('warning').isVisible());
  await el('jump').selectOption('023');
  await page.waitForFunction(()=>document.getElementById('loading').textContent.includes('Cannot'));
  assert(await el('smoothness').locator('button').first().isDisabled());
  assert.equal(await page.locator('main img').count(),0);
  await page.evaluate(()=>Image.prototype.decode=window.normal);
  await el('unscored').click();
  await ready('024');
  const rows = key.pairs.map(p=>p.pair+',Same,Neither,,'+key.study_id);
  assert.equal(await upload([backup.split('\r\n')[0],...rows].join('\n')),'confirm');
  await ready('001');
  assert.equal(await upload(backup),'confirm');
  await ready('002');
  assert.equal(await el('bar').evaluate(b=>b.value),1);
  // Keep the original quoted note and exercise the last vote and JSON export.
  const complete = backup.replace(/^(0\d\d),,,"",/gm,'$1,Same,Neither,"",').replace('048,Same,Neither','048,Same,');
  assert.equal(await upload(complete),'confirm');
  await ready('048');
  await press('b');
  const data = JSON.parse(await download('json'));
  assert.equal(data.study_id,key.study_id);
  assert.equal(data.scores.length,48);
  assert.deepEqual(data.scores[0],{pair:'001',smoothness:'A',preference:'Tie',notes});
  assert.equal(data.scores.at(-1).preference,'B');
  const phone = await browser.newPage({offline:true,isMobile:true,hasTouch:true,viewport:{width:390,height:844}});
  observe(phone);
  await phone.goto(href);
  await phone.waitForSelector('#smoothness:enabled');
  for (const mode of ['A','B','both']) {
    const button = phone.locator('[data-view='+mode+']');
    await button.tap();
    await button.tap();
    assert.equal(await button.getAttribute('aria-pressed'),'true');
    assert(await phone.evaluate(()=>visualViewport.scale===1 && document.documentElement.scrollWidth<=390));
  }
  await phone.screenshot({path:output('phone.png')});
  if (errors.length) throw errors[0];
} finally { await browser.close(); }
"""


def run(check, design=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--key", type=Path)
    if design is not None:
        mode.add_argument("--design", action="store_true")
    for name in ("node", "npm", "libraries", "fonts", "browser", "site", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir="/tmp") as home:
        config = Path(home) / "fonts.conf"
        fonts = escape(str(args.fonts.resolve()))
        config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{home}</cachedir></fontconfig>")
        env = dict(os.environ, LD_LIBRARY_PATH=str(args.libraries.resolve()),
                   FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home,
                   **{k.upper(): str(v) for k, v in vars(args).items()})
        script = design if getattr(args, "design", False) else check
        subprocess.run([args.node, "--input-type=module", "-"], input=script.encode(), env=env, timeout=120, check=True)


if __name__ == "__main__":
    run(CHECK, DESIGN)
