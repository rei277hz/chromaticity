"""Exercise the packaged site in Chromium with no network access."""
from ..pg013_hue import browser

CHECK = browser.SETUP + r"""
const key = JSON.parse(await readFile(process.env.KEY,'utf8'));
try {
  const page = await browser.newPage({offline:true,viewport:{width:1440,height:950}});
  observe(page);
  const el = id => page.locator('#'+id);
  const press = k => page.keyboard.press(k);
  async function ready(i) {
    const row=key.pairs[i];
    await page.waitForSelector('#usability:enabled');
    assert.equal(await el('jump').inputValue(),row.pair);
    assert.equal(await el('warning').isVisible(),row.range==='HDR');
    for (const side of ['A','B']) {
      const image = el(side).locator('img');
      assert.equal(await image.getAttribute('src'),'repair/'+row.pair+'-'+side+'.png');
      assert.deepEqual(await image.evaluate(i=>[i.naturalWidth,i.naturalHeight]),key.trials[row.id].size);
    }
  }
  async function download(ext) {
    const [file] = await Promise.all([page.waitForEvent('download'),el(ext).click()]);
    assert.equal(file.suggestedFilename(),'PG-Repair-001-scores.'+ext);
    return readFile(await file.path(),'utf8');
  }
  async function upload(text,ext) {
    const dialog = new Promise(resolve => page.once('dialog',async d=>{await d.accept();resolve(d.type())}));
    await el('file').setInputFiles({name:'scores.'+ext,mimeType:ext==='csv'?'text/csv':'application/json',
                                    buffer:Buffer.from(text)});
    return dialog;
  }
  await page.goto(href);
  await ready(0);
  assert.equal(await page.locator('#views [aria-pressed=true]').getAttribute('data-view'),key.pairs[0].first);
  assert(await el('json').isDisabled());
  await page.screenshot({path:output('desktop.png')});
  for (const [k,mode] of [['1','A'],['2','B'],['3','both']]) {
    await press(k);
    assert.equal(await el('A').isVisible(),mode!=='B');
    assert.equal(await el('B').isVisible(),mode!=='A');
  }
  await press('z');
  assert.equal(await el('scale').innerText(),'100%');
  await el('in').click();
  const positions=()=>page.locator('.pane img').evaluateAll(images=>images.map(i=>[i.style.left,i.style.top]));
  const before=await positions(), box=await page.locator('.pane').first().boundingBox();
  await page.mouse.move(box.x+80,box.y+80);
  await page.mouse.down();
  await page.mouse.move(box.x+130,box.y+130);
  await page.mouse.up();
  const after=await positions();
  assert.notDeepEqual(before,after);
  assert.deepEqual(after[0],after[1]);
  await press('f');
  await press('s');
  assert.equal(await page.locator('#usability [aria-pressed=true]').count(),0);
  await press('n');
  const notes = 'A, "B" → 阴影\nsecond line';
  await el('notes').fill(notes);
  await press('Escape');
  await page.reload();
  await ready(0);
  assert.equal(await el('notes').inputValue(),notes);
  await press('a');
  await ready(1);
  await el('undo').click();
  await ready(0);
  assert.equal(await el('bar').evaluate(b=>b.value),0);
  await press('b');
  await ready(1);
  const backup=await download('csv');
  assert(backup.includes('001,Neither,B,"A, ""B""'));
  await press('y');
  await press('t');
  await ready(2);
  await press('ArrowLeft');
  await ready(1);
  await press('ArrowRight');
  await ready(2);
  assert.equal(await upload(backup.replace(key.study_id,'wrong'),'csv'),'alert');
  assert.equal(await upload(backup.replace('Neither,B','Same,B'),'csv'),'alert');
  assert.equal(await el('bar').evaluate(b=>b.value),2);
  assert.equal(await upload(backup,'csv'),'confirm');
  await ready(1);
  assert.equal(await el('bar').evaluate(b=>b.value),1);
  const bad = key.pairs.at(-1).pair;
  await page.evaluate(id => {
    window.normal=Image.prototype.decode;
    Image.prototype.decode=function() {
      if (this.src.endsWith('/'+id+'-A.png')) return Promise.reject(Error('test'));
      return window.normal.call(this);
    };
  },bad);
  await el('jump').selectOption(bad);
  await page.waitForFunction(()=>document.getElementById('loading').textContent.includes('Cannot'));
  assert(await el('usability').locator('button').first().isDisabled());
  assert.equal(await page.locator('main img').count(),0);
  await page.evaluate(()=>Image.prototype.decode=window.normal);
  await el('unscored').click();
  await ready(1);
  for (let i=1;i<key.pairs.length;i++) {
    await ready(i);
    await press(['a','b','y','n'][i%4]);
    await press(['a','b','s','t'][i%4]);
  }
  const json=await download('json'), data=JSON.parse(json);
  assert.equal(data.study_id,key.study_id);
  assert.equal(data.scores.length,key.pairs.length);
  assert.deepEqual(data.scores[0],{pair:'001',usability:'Neither',preference:'B',notes});
  assert.equal(await upload(json.replace(key.study_id,'wrong'),'json'),'alert');
  assert.equal(await upload(json.replace('Neither','Tie'),'json'),'alert');
  assert.equal(await upload(json,'json'),'confirm');
  await ready(0);
  assert.equal(await el('notes').inputValue(),notes);
  const phone = await browser.newPage({offline:true,isMobile:true,hasTouch:true,viewport:{width:390,height:844}});
  observe(phone);
  await phone.goto(href);
  await phone.waitForSelector('#usability:enabled');
  for (const mode of ['A','B','both']) {
    const button=phone.locator('[data-view='+mode+']');
    await button.tap();
    await button.tap();
    assert.equal(await button.getAttribute('aria-pressed'),'true');
    assert(await phone.evaluate(()=>visualViewport.scale===1 && document.documentElement.scrollWidth<=390));
  }
  await phone.screenshot({path:output('phone.png')});
  await phone.locator('#usability button[value=Neither]').tap();
  await phone.locator('#preference button[value=A]').tap();
  await phone.waitForFunction(()=>document.getElementById('bar').value===1);
  if (errors.length) throw errors[0];
} finally { await browser.close(); }
"""

if __name__ == "__main__":
    browser.run(CHECK)
