"""Check the standalone effective-saturation viewer with Chromium offline."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.sax.saxutils import escape


_CHECK = r"""
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-webgpu','--disable-gpu']});
try {
  const page=await browser.newPage({offline:true,viewport:{width:1440,height:960}});
  const errors=[];
  page.on('pageerror',e=>errors.push(e));
  page.on('request',r=>{if(/^https?:/.test(r.url())) errors.push(Error('External request'))});
  await page.goto(process.argv[1]);
  if(errors.length) throw errors[0];
  await page.evaluate(()=>{
    const $=id=>document.getElementById(id);
    const study=JSON.parse($('study').textContent);
    function check(ok,msg){if(!ok) throw Error(msg)}
    function set(id,value,event='change'){
      $(id).value=value;
      $(id).dispatchEvent(new Event(event));
    }
    function numeric(){
      check(!/NaN|Infinity|undefined/.test(document.body.innerText+$('charts').innerHTML),'Invalid plot or table values');
    }
    check(document.querySelector('#grades [aria-pressed=true]').dataset.name==='ev0-rgc-8547','Wrong initial grade');
    check($('grades').children.length===2,'Missing grade');
    for(const button of $('grades').children){
      button.click();
      const data=study[button.dataset.name];
      check($('settings').lastElementChild.textContent.includes(data.onset.toFixed(4)),'Stale onset');
      check($('coverage').textContent.includes((100*data.holdout.bins.onset[1].mass).toFixed(2)),'Stale coverage');
      set('zoom','1');
      set('mode','models');
      const svg=document.querySelector('#charts svg');
      check(svg.querySelectorAll('.line').length===4,'Incomplete model comparison');
      check(svg.querySelector('.knee').textContent.includes(data.onset.toFixed(4)),'Wrong compression onset');
      $('legend').querySelector('input').click();
      check(document.querySelectorAll('#charts .line').length===12,'Model visibility');
      set('mode','stages');
      check($('samples').rows.length===3,'Missing A02 stages');
      for(const slice of data.curves){
        set('level',slice.ja);
        const index=Math.floor(slice.input.length/3);
        set('cursor',index,'input');
        for(const [i,k] of ['a02','contrast','saturation'].entries()){
          for(const [j,metric] of ['output','gain','derivative','delta_ja'].entries()){
            const value=slice.series[k][metric][index];
            check($('samples').rows[i].cells[j+1].textContent===value.toFixed(4),'Stale '+metric);
          }
        }
        numeric();
      }
      set('mode','sweep');
      check($('samples').rows.length===data.curves.length && $('level').disabled,'Missing lightness sweep');
      set('zoom','.5');
      check(document.querySelectorAll('#charts figure').length===4,'Missing panel');
      for(const split of ['holdout','validation']){
        set('split',split);
        const hist=data[split].histogram;
        const bar=$('charts').querySelector('.density');
        check(Math.abs(+bar.getAttribute('height')-30*hist.mass[0]/Math.max(...hist.mass))<.01,'Stale photo mass');
      }
      check($('scores').rows.length===Object.keys(data.holdout.total).length,'Missing replay');
      for(const option of $('comparison').options) {
        set('comparison',option.value);
        for(const axis of ['saturation','onset','lightness','hue']) {
          set('axis',axis);
          for(const component of ['delta','delta_lightness','delta_chromatic']){
            set('component',component);
            for(const [split,column] of [['holdout',3],['validation',6]]) {
              const chart=data[split], bins=chart.bins[axis];
              check($('breakdown').rows.length===bins.length,'Bin count');
              const sum=Array.from($('breakdown').rows,r=>parseFloat(r.cells[column].textContent)).reduce((a,b)=>a+b);
              const expected=100*chart.total[option.value][component]/chart.total.a02.mse;
              check(Math.abs(sum-expected)<=bins.length*.0051,'Incorrect attribution');
            }
          }
        }
      }
      numeric();
    }
  });
  await page.setViewportSize({width:375,height:812});
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)) throw Error('Mobile overflow');
  if(errors.length) throw errors[0];
} finally {await browser.close()}
"""


class EffectivePlotTests(TestCase):
    def test_frozen_report_offline(self):
        with TemporaryDirectory(dir="/tmp") as home:
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = Path(home) / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{home}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            url = Path(os.environ["REAL_HTML"]).resolve().as_uri()
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK, url],
                           env=env, timeout=120, check=True)
