"""Check the published offline B05 overlays against every saved set of guides."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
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
  if (errors.length) throw errors[0];
  await page.evaluate(()=>{
    const check=(ok,msg)=>{if (!ok) throw Error(msg)};
    const set=(id,v)=>{$(id).value=v;$(id).dispatchEvent(new Event('change'))};
    const close=(x,y,key)=>check(Math.abs(x-y)<1e-9,key+' got '+x+' expected '+y);
    const drawn=()=>{
      check(!$('workbench').hidden&&$('failure').hidden,'Missing preview');
      for(const [id,count] of [['appearance',6],['curvature',2]]){
        const lines=[...$(id).querySelectorAll('polyline')];
        check(lines.length===count&&lines.every(l=>l.getTotalLength()>0),'Missing curves in '+id);
        check(!/NaN|Infinity|undefined/.test($(id).outerHTML),'Invalid coordinates in '+id);
      }
    };
    drawn();
    check($('model').length===8&&$('compare').length===8&&$('grade').length===9,'Missing model or grade');
    check($('ranking').rows.length===9&&$('screen').rows.length===38,'Incomplete comparison tables');
    check($('compare').value===original,'Wrong initial comparison');
    if(study.best) check($('model').value===study.best,'Wrong initial model');

    const checkFit=(code,second=false)=>{
      const c=contour(code,Number(second));
      const g=second?fit(code).neutral_guides:fit(code).guides;
      for (const [i,v] of g.v.entries()) {
        for (let j=0;j<3;j++) close(c.at(v,j).x,g.x[j][i],code+' saturation at '+v);
      }
      for (const v of c.k) close(c.at(v,1).bend,0,code+' curvature at join');
      return c.peak.value;
    };
    const maxima={};
    for(const code of Object.keys(models)) maxima[code]=0;
    for (const grade of Object.keys(study.targets)) {
      set('grade',grade);
      for (const w of ['photo','uniform']) {
        set('weights',w);
        for(let i=0;i<3;i++){
          $('guide').value=String(i);
          for(const code of Object.keys(models)) maxima[code]=Math.max(maxima[code],checkFit(code));
        }
        $('isolate').click();
        check($('neutral').checked&&$('compare').value===original&&$('model').value===original,'Wrong R0 pair');
        checkFit(original,true);
        drawn();
      }
    }
    for(const button of $('ranking').querySelectorAll('button')){
      const code=button.dataset.model, cells=button.closest('tr').cells;
      button.click();
      check($('model').value===code&&!$('neutral').checked,'Stale model');
      check($('landmarks').textContent.includes(code),'Missing landmark values');
      check(cells[4].textContent===maxima[code].toFixed(3),code+' fitted peak');
      set('compare',code);
      set('guide','1');
      const saved=$('grades').textContent;
      for(const mode of ['standard','opposed']){
        set('mode',mode);
        drawn();
        const c=contour(code,0);
        close(c.at(0,1).x,.725,'Shadow reference');
        close(c.at(1,1).x,mode==='standard' ? .725 : .275,'Highlight reference');
        close(c.at((c.k[2]+c.k.at(-3))/2,1).x,.5,'Neutral band');
        const peak=Math.max(...[0,1,2].map(i=>{
          $('guide').value=String(i);
          return contour(code,0).peak.value;
        }));
        check(cells[5].textContent===peak.toFixed(3),code+' standard peak');
        check($('grades').textContent===saved,'Controls changed saved scores');
      }
      set('mode','fitted');
    }
    $('height').value='.357';
    $('height').dispatchEvent(new Event('input'));
    check($('readout').textContent.includes('35.70%'),'Stale probe');
  });
  await page.setViewportSize({width:375,height:812});
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)) throw Error('Mobile overflow');
  if(errors.length) throw errors[0];
} finally {await browser.close()}
"""


class B05BrowserTest(unittest.TestCase):
    def test_offline(self):
        with TemporaryDirectory(dir="/tmp") as home:
            folder = Path(home)
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = folder / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            html = Path(env["B05_HTML"]).resolve()
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK, html.as_uri()],
                           env=env, timeout=120, check=True)
