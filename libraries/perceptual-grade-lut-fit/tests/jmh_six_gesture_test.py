"""Drag the actual Study 006 explorer through the shadow arc at multiple grab points."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape


_BROWSER = r"""
import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
 args:['--no-sandbox','--disable-dev-shm-usage','--disable-gpu']});
try {
  const page=await browser.newPage({offline:true,viewport:{width:1280,height:1200}});
  const errors=[];
  page.on('pageerror',err=>errors.push(String(err)));
  await page.goto(pathToFileURL(resolve(process.env.STUDY)).href);
  const key='toe-lift-36';
  await page.selectOption('.pane .design >> nth=0',key);
  await page.selectOption('#look','reset');
  const trace=()=>page.evaluate(()=>[panes[0].index,panes[0].level,panes[1].index,panes[1].level]);
  const initial=await trace();
  for (const fraction of [.2,.45,.74]) for(const direction of [1,-1]) {
    const [x,y]=await page.evaluate(f=>{
      const p=panes[0], input=mid(p)*f, v=output(get(p),p.index,p.level,input);
      const pt=new DOMPoint(left+input*size/bounds(), bottom-v*size/bounds()).matrixTransform(p.svg.getScreenCTM());
      return [pt.x,pt.y];
    },fraction);
    await page.mouse.move(x,y);
    await page.mouse.down();
    await page.mouse.move(x,y-direction*18,{steps:4});
    await page.mouse.up();
    const after=await trace();
    assert.ok((after[0]-initial[0])*direction>0);
    assert.deepEqual(after.slice(1),initial.slice(1));
    await page.click('#original');
    assert.deepEqual(await trace(),initial);
  }
  // Cover every fitted starting curve at subpixel coordinates. Use the real handlers
  // with a captured pointer to separate sampling error from event rounding.
  const stats=await page.evaluate(key=>{
    const counts={looks:0, gestures:0, limits:0, maxResidual:0, maxStep:0, reference:{}};
    const p=panes[0], svg=p.svg;
    const assert=(ok,why)=>{if(!ok)throw Error([p.select.value,look(),why].join(' / '))};
    svg.setPointerCapture=()=>{};
    svg.hasPointerCapture=()=>true;
    for(const id of Object.keys(D.curves).filter(k=>k===key||D.curves[k].toe&&k!=='current')){
      p.select.value=id;
      for(const name of Object.keys(D.curves[id].looks)){
        $('look').value=name; selection();
        const r=get(p), m=mid(p), n=bounds();
        ++counts.looks;
        for(const f of [.2,.45,.74]) for(const direction of [-1,1]){
          const x=f*m, at=i=>output(r,i,r.black,x);
          const start=at(r.original);
          const makeEvent=offset=>{
            const v=new DOMPoint(left+x*size/n,bottom-start*size/n-offset).matrixTransform(svg.getScreenCTM());
            return {clientX:v.x,clientY:v.y,isPrimary:true,button:0,pointerId:1,preventDefault(){}};
          };
          apply(null);
          svg.onpointerdown(makeEvent(0));
          assert(p.drag&&!p.drag.floor,'shadow gesture missed');
          const values=r.values.map((_,i)=>at(i));
          const maxStep=Math.max(...values.slice(1).map((v,i)=>v-values[i]))*size/n;
          counts.maxStep=Math.max(counts.maxStep,maxStep);
          assert(values.slice(1).every((v,i)=>v>=values[i]-1e-8),'nonmonotone samples');
          let previous=start;
          for(const delta of [3,10,24]){
            svg.onpointermove(makeEvent(direction*delta));
            const y=at(p.index), target=start+direction*delta*n/size;
            const best=Math.min(...values.map(v=>Math.abs(v-target)));
            assert(Math.abs(y-target)<=best+1e-7,'drag missed closest legal sample');
            assert((y-previous)*direction>=-1e-8,'reversed drag');
            assert(p.level===r.black,'floor moved');
            for(const j of [m,.5*(m+100),100])
              assert(Math.abs(output(r,p.index,p.level,j)-output(r,r.original,r.black,j))<1e-8,'upper spill');
            const limited=target<values[0]||target>values.at(-1);
            if(id===key){
              const measure=counts.reference[delta]??={requests:0,limited:0,byPosition:[0,0,0],maxResidual:0};
              ++measure.requests;
              if(limited){
                ++measure.limited;
                ++measure.byPosition[[.2,.45,.74].indexOf(f)];
              }else measure.maxResidual=Math.max(measure.maxResidual,Math.abs(y-target)*size/n);
            }
            if(limited){
              ++counts.limits;
              if(best>1e-4)assert(p.warn.textContent.includes('limit'),'silent travel limit');
            }else counts.maxResidual=Math.max(counts.maxResidual,Math.abs(y-target)*size/n);
            previous=y;
          }
          svg.onlostpointercapture();
          ++counts.gestures;
        }
      }
    }
    return counts;
  },key);
  assert.ok(stats.looks>=11);
  assert.equal(stats.gestures,stats.looks*6);
  assert.ok(stats.maxResidual<=stats.maxStep/2+1e-6);
  console.log('Toe gestures', JSON.stringify(stats));
  assert.deepEqual(errors,[]);
} finally {await browser.close()}
"""


class GestureTest(unittest.TestCase):
    def test_drag(self):
        with TemporaryDirectory(dir="/tmp") as home:
            cfg = Path(home) / "fonts.conf"
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            cfg.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{home}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(cfg), HOME=home, TMPDIR=home, TMP=home, TEMP=home)
            subprocess.run([env["NODE"], "--input-type=module", "-e", _BROWSER],
                           env=env, check=True, timeout=120)
