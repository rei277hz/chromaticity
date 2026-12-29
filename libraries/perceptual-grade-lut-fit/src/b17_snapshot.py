"""Exercise the B17 shoulder explorer and capture it in offline Chromium."""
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
    const near=(x,y,eps=1e-9)=>{
      if(!(Math.abs(x-y)<eps))throw Error('Expected '+y+', received '+x);
    };
    const sample=i=>get('values').rows[i].dataset;
    function check() {
      for(const id of ['slice','shoulder']){
        const plot = get(id);
        if(!plot.querySelector('path') || /NaN|Infinity|undefined/.test(plot.outerHTML))
          throw Error('Invalid '+id+' geometry');
      }
      if(/NaN|Infinity|undefined/.test(document.body.innerText))throw Error('Missing values');
      for(let i=0;i<3;i++)near(+sample(i).chroma,+sample(i).usage*sample(i).capacity);
    }
    check();
    const refs=JSON.parse(get('data').textContent);
    for(const [key,count] of [['simple',4],['baseline',6],['original',7]]) {
      edit('reference',key);
      if(get('scores').rows.length!==count)throw Error('Wrong reference group '+key);
      check();
    }
    for(const [g,h,j,expected] of refs.checks) {
      edit('gamut',g); edit('hue',h); edit('level',j);
      near(sample(0).capacity/expected,1);
    }
    for(const [a,b,k,r] of refs.conversions){
      const [x,y]=fromB(a,b);
      near(x,k); near(y,r);
      const [v,w]=fromB(...toB(k,r));
      near(v,k); near(w,r);
    }
    for(const path of ['original','shared']){
      for(const layout of ['A','B','C','D']){
        get('reset').click();
        edit('path',path);
        edit('layout',layout);
        check();
        near(+sample(1).chroma,+sample(2).chroma);
        near(+sample(1).level,+sample(2).level);
        for(const d of [-1,0,1]){
          edit('density',d);
          check();
          if(d===0)near(+sample(1).level,+sample(0).level);
          if(d*(+sample(1).level-Number(sample(0).level))>0)throw Error('Reversed Density');
        }
        for(const z of [-1,1]){
          edit('shape',z);
          edit('ratio',1);
          near(+sample(1).usage,.7375);
          edit('ratio',.85);
          if(layout!=='C')near(+sample(1).usage,+sample(2).usage);
          if(layout==='C' && z*(+sample(1).usage-Number(sample(2).usage))<=0)throw Error('Incorrect inner Shape');
          edit('ratio',2.8);
          if(+sample(1).usage>1)throw Error('Outside gamut');
          const difference=z*(+sample(1).usage-Number(sample(2).usage));
          if(layout==='C' && difference>=0 || layout==='D' && difference<=0)throw Error('Wrong outer Shape or Tail');
        }
        get('enabled').click();
        near(+sample(0).chroma,+sample(1).chroma);
        near(+sample(0).level,+sample(1).level);
        get('enabled').click();
        edit('knee',.99999); edit('edge',.99); check();
        edit('ratio',.5); check();
        near(+sample(0).chroma,+sample(1).chroma);
      }
    }
    get('reset').click();
    edit('knee',.58); edit('edge',.62);
    const before=+sample(1).usage;
    get('convert').click();
    near(+sample(1).usage,before,1e-4);
    get('convert').click();
    near(+sample(1).usage,before,1e-4);
    edit('layout','B');
    edit('ratio',1);
    const target=+sample(1).usage;
    edit('knee',.12);
    near(+sample(1).usage,target);
    edit('layout','D');
    near(+get('knee').value,.12);
    if(get('pair').options.length!==14)throw Error('Missing paired fits');
    for(const option of get('pair').options){
      edit('pair',option.value);
      const buttons=get('example').querySelectorAll('button');
      if(buttons.length!==10)throw Error('Missing examples');
      for(const button of buttons){
        button.click(); check();
        const {layout,path}=button.dataset;
        if(get('path').value!==path || get('basis').value!=='fit')throw Error('Wrong B16 reference');
        if(layout!=='B16' && get('layout').value!==layout)throw Error('Wrong shoulder');
      }
    }
    get('reset').click();
    check();
  });
  async function drag(handle,dx,dy){
    const circle=page.locator('[data-handle='+handle+'] circle').first();
    const {x,y,width,height}=await circle.boundingBox();
    const a=x+width/2,b=y+height/2;
    await page.mouse.move(a,b);
    await page.mouse.down();
    await page.mouse.move(a+dx,b+dy,{steps:4});
    await page.mouse.up();
  }
  await drag('knee',-24,24);
  await drag('edge',0,-15);
  if(!await page.evaluate(()=>+get('knee').value<.6 && +get('edge').value>.35))
    throw Error('Shoulder handles did not adjust the sliders');
  await page.locator('#reset').click();
  await page.locator('#layout').selectOption('B');
  await drag('knee',-24,24);
  const protection=await page.locator('#knee').inputValue();
  if(+protection>=.65 || +await page.locator('#edge').inputValue()!==.25)
    throw Error('Protection must keep the edge fixed');
  await drag('edge',0,15);
  if(await page.locator('#knee').inputValue()!==protection || +await page.locator('#edge').inputValue()>=.25)
    throw Error('Moving the edge also moved Protection');
  await page.locator('#reset').click();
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
