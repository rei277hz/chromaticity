"""Exercise the B16 density workbench and capture it in offline Chromium."""
from . import b15_snapshot


CAPTURE = r"""
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium} = await import(pathToFileURL(resolve(process.env.NPM, 'node_modules/playwright-core/index.mjs')).href);
const browser = await chromium.launch({
  executablePath:resolve(process.env.BROWSER, 'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-gpu','--disable-gpu-compositing']
});
try {
  const page = await browser.newPage({offline:true,viewport:{width:1280,height:1000}});
  const errors = [];
  page.on('pageerror', error=>errors.push(error));
  await page.goto(process.argv[1]);
  await page.evaluate(async()=>{
    await document.fonts.ready;
    const get = id=>document.getElementById(id);
    function edit(id, value) {
      get(id).value = value;
      get(id).dispatchEvent(new Event(get(id).tagName==='SELECT'?'change':'input'));
    }
    function check() {
      for(const id of ['slice','light','usage']){
        const plot = get(id);
        if(!plot.querySelector('path') || /NaN|Infinity|undefined/.test(plot.outerHTML))
          throw Error('Invalid '+id+' geometry');
      }
      if(/NaN|Infinity|undefined/.test(document.body.innerText)) throw Error('Missing values');
    }
    check();
    const refs = JSON.parse(get('data').textContent).checks;
    for(const [g,h,j,expected] of refs) {
      edit('gamut',g); edit('hue',h); edit('level',j);
      const actual = Number(get('sample').dataset.capacity);
      if(Math.abs(actual/expected-1)>1e-8) throw Error('Unexpected capacity '+actual+' vs '+expected);
    }
    for(const d of [-1,-.5,0,.5,1]) {
      edit('density',d);
      check();
      const rows = [...get('values').rows].map(r=>r.dataset);
      if(Math.abs(+rows[1].level-Number(rows[2].level))>1e-8 || +rows[2].usage>=1 ||
         Math.abs(+rows[2].usage-Number(rows[3].usage))>1e-8) throw Error('Inconsistent path geometry');
      if(d===0 && rows.some(r=>Math.abs(+r.level-Number(rows[0].level))>1e-8))
        throw Error('Density reset changes lightness');
    }
    edit('strength',0);
    const input = get('sample').dataset;
    if([...get('values').rows].some(r=>r.dataset.chroma!==input.chroma)) throw Error('Invalid bypass');
    edit('knee',.99999); edit('ratio',.5); edit('strength',1); check();
    if(get('pair').options.length!==14) throw Error('Missing paired fits');
    for(const option of get('pair').options){
      edit('pair',option.value);
      const buttons = get('example').querySelectorAll('button');
      if(buttons.length!==3) throw Error('Missing examples');
      for(const button of buttons) {button.click(); check();}
    }
    get('reset').click();
    check();
  });
  await page.setViewportSize({width:390,height:820});
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)) throw Error('Overflow on mobile');
  if(errors.length) throw errors[0];
  await page.setViewportSize({width:1280,height:1000});
  await page.reload();
  await page.evaluate(async()=>{await document.fonts.ready;await new Promise(requestAnimationFrame)});
  await page.screenshot({path:process.argv[2],fullPage:true});
  if(errors.length) throw errors[0];
} finally {
  await browser.close();
}
"""


if __name__ == "__main__":
    b15_snapshot.main(capture=CAPTURE)
