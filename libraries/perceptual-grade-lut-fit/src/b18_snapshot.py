"""Exercise B18 in offline Chromium and capture the comparison."""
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
  page.on('pageerror',error=>errors.push(error));
  await page.goto(process.argv[1]);
  await page.evaluate(async()=>{
    await document.fonts.ready;
    const get=id=>document.getElementById(id);
    const edit=(id,value)=>{
      get(id).value=value;
      get(id).dispatchEvent(new Event(id==='pair'?'change':'input'));
    };
    const near=(x,y)=>{
      if(!(Math.abs(x-y) < 1e-9*(1+Math.abs(y))))throw Error('Expected '+y+', received '+x);
    };
    const usage=()=>Array.from(get('samples').rows,row=>+row.dataset.usage);
    function check(){
      for(const id of ['shoulder','delta']){
        const svg=get(id);
        if(!svg.querySelector('path')||/NaN|Infinity|undefined/.test(svg.outerHTML))throw Error('Invalid '+id);
      }
      if(/NaN|Infinity|undefined/.test(document.body.innerText))throw Error('Incomplete page');
      if(get('samples').rows.length!==5||get('rgb').rows.length!==3)throw Error('Missing channels');
    }
    check();
    const refs=JSON.parse(get('data').textContent);
    for(const button of get('focus').children){
      button.click();
      check();
      if(button.getAttribute('aria-pressed')!=='true')throw Error('Focus did not change');
    }
    edit('strength',0);
    for(const [h,j,u,expected] of refs.checks){
      edit('hue',h);edit('light',j);edit('ratio',u);
      for(const [i,row] of Array.from(get('rgb').rows).entries()){
        near(+row.dataset.bypass,expected[i]);
        near(+row.dataset.raw,expected[i]);
        near(+row.dataset.clipped,Math.max(0,Math.min(refs.peak,expected[i])));
      }
      for(const v of usage())near(v,u);
      check();
      edit('strength',1);
      for(const [i,row] of Array.from(get('rgb').rows).entries()){
        near(+row.dataset.bypass,expected[i]);
      }
      edit('strength',0);
    }
    get('reset').click();
    edit('shape',0);
    const [u,b,...others]=usage(), k=+get('knee').value, s=+get('strength').value;
    near(b,(1-s)*u+s*(k+(u-k)/(1+Math.sqrt((u-k)/(1-k)))**2));
    for(const v of others)near(v,b);
    edit('density',0);
    for(const row of get('samples').rows)near(+row.dataset.level,100);
    for(const z of [-1,1]){
      edit('shape',z);
      for(const u of [.4,.8,1,2.5]){
        edit('ratio',u);
        const [source,base,power,pivot,tail]=usage();
        near(source,u);
        if(u<k){for(const v of usage())near(v,u);continue;}
        if((power-base)*z<=0)throw Error('Power direction');
        if(u===1)near(pivot,base);
        else if((pivot-base)*z*(1-u)<=0)throw Error('Pivot direction');
        if(u<=1)near(tail,base);
        else if((tail-base)*z<=0)throw Error('Tail direction');
      }
    }
    edit('ratio',3);edit('strength',.25);
    if(!usage().every(v=>v>1))throw Error('Lost partial-strength excursion');
    edit('strength',1);
    if(!usage().slice(1).every(v=>v<=1))throw Error('Exceeded boundary at full Strength');
    for(const k of [0,.99999]){
      edit('knee',k);
      for(const d of [-1,1]){
        edit('density',d);
        check();
      }
    }
    if(get('scores').rows.length!==6||get('isolated').rows.length!==3||get('zero').rows.length!==4||
       get('pair').options.length!==14)
      throw Error('Missing fits');
    for(const option of get('pair').options){
      edit('pair',option.value);
      if(!get('pairChange').textContent.includes('frozen'))throw Error('Missing same-Grade comparison');
      const buttons=get('example').querySelectorAll('button');
      if(buttons.length!==6)throw Error('Missing example');
      for(const btn of buttons){
        btn.click();
        const output=refs.models.find(m=>m.key===btn.dataset.key).rows[+option.value].output;
        for(const key of ['strength','shape','density','knee']){
          const expected=output['compression_'+key]??(key==='knee'?.65:0);
          if(!(Math.abs(+get(key).value-expected)<.00051))throw Error('Wrong edit '+key);
        }
        check();
      }
    }
    get('reset').click();
  });
  const marker=page.locator('[data-handle=knee] circle').first();
  const {x,y,width,height}=await marker.boundingBox();
  await page.mouse.move(x+width/2,y+height/2);
  await page.mouse.down();
  await page.mouse.move(x+width/2-24,y+height/2+12,{steps:3});
  await page.mouse.up();
  if(!await page.evaluate(()=>+get('knee').value<.5))throw Error('Knee drag failed');
  await page.locator('#delta').click({position:{x:120,y:50}});
  if(!await page.evaluate(()=>+get('ratio').value<1))throw Error('Input selection failed');
  await page.setViewportSize({width:390,height:820});
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth))throw Error('Overflow on mobile');
  if(errors.length)throw errors[0];
  await page.setViewportSize({width:1280,height:1000});
  await page.reload();
  await page.evaluate(async()=>{await document.fonts.ready;await new Promise(requestAnimationFrame)});
  await page.screenshot({path:process.argv[2],fullPage:true});
  if(errors.length)throw errors[0];
} finally {
  await browser.close();
}
"""


if __name__ == "__main__":
    b15_snapshot.main(capture=CAPTURE)
