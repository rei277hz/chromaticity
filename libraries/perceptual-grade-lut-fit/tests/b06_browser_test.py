"""Exercise the published B06 previews, independent physical edits and complete status matrices offline."""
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
  if(errors.length) throw errors[0];
  await page.evaluate(async()=>{
    function check(ok,msg){if(!ok) throw Error(msg)}
    function set(id,value){$(id).value=value;$(id).dispatchEvent(new Event('change'))}
    function draw(){
      check(!$('workbench').hidden&&$('failure').hidden,'Unavailable preview');
      for(const [id,count] of [['tone',2],['guides',6],['compression',2]]){
        const paths=[...$(id).querySelectorAll('polyline')];
        check(paths.length===count&&paths.every(l=>l.getTotalLength()>0),'Empty '+id);
        check(!/NaN|Infinity|undefined/.test($(id).outerHTML),'Invalid '+id);
      }
    }
    const keys=Object.keys(sweeps);
    check(keys.includes(picks.reference)&&keys.length===$('model').length,'Incomplete picks');
    for(const [code,m] of Object.entries(models))
      check(keys.includes(code)===(m.passed===18&&m.reset),'Missing or unchecked preview '+code);
    check($('ranking').rows.length===Object.keys(models).length,'Incomplete scores');
    const scores=$('ranking').textContent;
    for(const code of keys){
      set('model',code);
      check($('audit').value===code,'Stale model in matrix');
      for(const state of ['reset','fit']){
        set('state',state);
        const start=sweeps[code].starts[state];
        const shown=models[code].rows.find(r=>r.grade===study.grade&&r.weight==='photo');
        const expected=Object.keys(shown.cells).filter(k=>main(shown.cells[k]));
        check(expected.length===$('control').length,'Wrong control count');
        for(const key of expected){
          set('control',key);
          check($('before').src===$('after').src,'Stale preview after switching controls');
          const series=start.edits[key];
          const value=series[Number($('step').value)];
          if(state==='fit') check(Math.abs(value.value-shown.cells[key].value)<1e-6,'Fitted value '+key);
          const edge=series.at(-1).frame===start.before?0:series.length-1;
          $('step').value=edge;
          $('step').dispatchEvent(new Event('input'));
          check($('after').src.endsWith(sweeps[code].frames[series[edge].frame].image),'Stale edit '+key);
          check($('position').textContent.includes(pos(series[edge].unit)),'Stale slider readout');
          draw();
          $('restore').click();
          check($('before').src===$('after').src,'Undo failed');
        }
      }
      set('compare',picks.reference);
      $('zoom').click();
      draw();
      $('zoom').click();
      await Promise.all(['before','after'].map(async id=>{
        const el=$(id);
        await el.decode();
        check(el.naturalWidth===432&&el.naturalHeight===176,'Missing real photo sheet');
      }));
      set('compare','');
      draw();
    }
    check(scores===$('ranking').textContent,'Edit changed saved scores');
    set('scope','all');
    for(const code of Object.keys(models)){
      set('audit',code);
      const rows=models[code].rows;
      check(rows.length===18,'Missing matched grade');
      for(const trial of ['','0','1']){
        set('trial',trial);
        const cells=rows.flatMap(row=>Object.values(trial===''?row.cells:row.starts[trial].controls));
        const count=[...$('matrix').querySelectorAll('button')];
        check(count.length===cells.length,'Missing control');
        check(count.filter(b=>b.textContent.includes('*')).length===cells.filter(c=>c.problematic).length,'Wrong flags');
        count.at(-1).click();
        check($('info').textContent.includes(count.at(-1).title),'Wrong readout');
      }
    }
    set('trial','');
    set('scope','main');
    set('filter','flagged');
    for(const row of $('matrix').querySelectorAll('tbody tr')) check(row.textContent.includes('*'),'Unexpected flag');
  });
  await page.setViewportSize({width:375,height:812});
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)) throw Error('Mobile overflow');
  if(errors.length) throw errors[0];
} finally {await browser.close()}
"""


class B06BrowserTest(unittest.TestCase):
    def test_offline(self):
        with TemporaryDirectory(dir="/tmp") as home:
            folder = Path(home)
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = folder / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            html = Path(env["B06_HTML"]).resolve()
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK, html.as_uri()],
                           env=env, timeout=120, check=True)
