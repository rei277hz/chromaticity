"""Exercise the B11 curve comparison with Chrome disconnected from the network."""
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
  await page.evaluate(()=>{
    const $=id=>document.getElementById(id);
    const {order,reference,models,first}=JSON.parse($('study').textContent);
    function check(ok,msg){if(!ok) throw Error(msg)}
    function set(id,value){
      $(id).value=value;
      $(id).dispatchEvent(new Event('change'));
    }
    function inspect(){
      const code=$('model').value, m=models[code], grade=$('grade').value, weight=$('weight').value;
      const frames=[reference.frames[grade][weight],m.frames[grade][weight]];
      check($('candidate').textContent.includes(code)&&$('name').textContent===code,'Wrong model');
      check($('scores').querySelector('tr.current').dataset.code===code,'Wrong score selection');
      check($('landmarks').rows.length===15,'Missing coordinates');
      const full=Math.max(...frames.flatMap(f=>f.curves?.tone.flat()??[1]));
      for(const [i,f] of frames.entries()){
        const css=i?'.fit':'.base';
        check($('pair').rows[i].cells[1].textContent.startsWith(f.holdout.toFixed(4)),'Wrong holdout');
        check($('pair').rows[i].cells[2].textContent.startsWith(f.validation.toFixed(4)),'Wrong validation');
        const tone=$('tone').querySelectorAll('polyline'+css);
        const guides=$('guides').querySelectorAll('polyline'+css);
        if(frames.some(frame=>!frame.curves)){
          check(!tone.length&&!guides.length,'Failed fit plotted');
          continue;
        }
        check(tone.length===1&&$('tone').querySelectorAll('circle'+css).length===5,'Missing tone');
        const scale=Number($('range').value)||20*Math.ceil(full/20);
        function trace(line,xs,ys,max){
          check(line.points.length===xs.length,'Missing samples');
          const j=Math.floor(xs.length/2), pt=line.points.getItem(j);
          check(Math.abs(pt.x-(58+324*xs[j]/max))<.01&&Math.abs(pt.y-(344-324*ys[j]/max))<.01,'Stale plot');
        }
        trace(tone[0],...f.curves.tone,scale);
        const indices=+$('guide').value?[+$('guide').value]:[1,2,3];
        check(guides.length===indices.length,'Missing saturation guide');
        indices.forEach((k,j)=>trace(guides[j],f.curves.guides[k],f.curves.guides[0],1));
      }
    }
    check(!document.querySelector('i'),'Unescaped study text');
    check($('model').value===first&&$('scores').rows.length===order.length,'Wrong initial selection');
    check($('grade').length===9&&$('weight').length===2,'Missing grades');
    for(const row of $('scores').rows){
      row.querySelector('button').click();
      check($('model').value===row.dataset.code,'Wrong candidate');
      inspect();
    }
    set('model',first);
    for(const grade of $('grade').options){
      set('grade',grade.value);
      for(const weight of $('weight').options){
        set('weight',weight.value);
        inspect();
      }
    }
    for(const id of ['guide','range']) for(const option of $(id).options){
      set(id,option.value);
      inspect();
    }
  });
  await page.setViewportSize({width:375,height:812});
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)) throw Error('Mobile overflow');
  if(errors.length) throw errors[0];
} finally {await browser.close()}
"""


class BrowserTests(TestCase):
    def test_offline(self):
        with TemporaryDirectory(dir="/tmp") as home:
            folder = Path(home)
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = folder / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            if "B11_HTML" in env:
                html = Path(env["B11_HTML"]).resolve()
            else:
                from color_tools.perceptual_grade_lut_fit import b11_view
                from tests.b11_view_test import fixture
                html = folder / "fixture.html"
                html.write_text(b11_view.render(*fixture()), encoding="utf-8")
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK, html.as_uri()],
                           env=env, timeout=120, check=True)
