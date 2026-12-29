"""Exercise B07 shadow travel, paired controls, preview plots and selection decisions offline."""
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
    function draw(key){
      check(!$('workbench').hidden&&$('failure').hidden,'Unavailable preview');
      const display=key==='merged_black_level'||models[$('model').value].rows[0].cells[key]?.scope==='appearance';
      const plots=display?[['guides',6],['compression',2]]:[['slope',2],['contrast',2]];
      for(const [id,count] of [['tone',2],...plots]){
        const paths=[...$(id).querySelectorAll('polyline')];
        check(paths.length===count&&paths.every(l=>l.getTotalLength()>0),'Empty '+id);
        check($(id).getBoundingClientRect().height>0,'Hidden '+id);
        check(!/NaN|Infinity|undefined/.test($(id).outerHTML),'Invalid '+id);
      }
    }
    const keys=Object.keys(sweeps);
    check(keys.includes(picks.reference)&&keys.length===$('model').length,'Incomplete picks');
    check($('decision').textContent.includes('No redesign')===!picks.best,'Winner message');
    check($('ranking').rows.length===Object.keys(models).length,'Incomplete scores');
    const scores=$('ranking').textContent;
    for(const [code,m] of Object.entries(models)){
      check(keys.includes(code)===(m.passed===18&&m.reset),'Missing or unchecked preview '+code);
      const row=[...$('ranking').rows].find(row=>row.dataset.code===code);
      check(row.cells[2].textContent===pct(m.holdout)&&row.cells[3].textContent===pct(m.validation),'Score mismatch');
      for(const reason of m.reasons) check(row.textContent.includes(nice(reason)),'Missing exclusion');
      if(!keys.includes(code)) continue;
      row.cells[1].querySelector('button').click();
      check($('model').value===code&&$('audit').value===code,'Stale model');
      const shown=m.rows.find(r=>r.grade===study.grade&&r.weight==='photo');
      const expected=Object.keys(shown.cells).filter(k=>shown.cells[k].scope==='tone'||
        Object.values(picks).includes(code)&&shown.cells[k].scope==='appearance');
      check(expected.length===$('control').length,'Wrong control count');
      for(const state of ['reset','fit']){
        set('state',state);
        const start=sweeps[code].starts[state];
        if(state==='reset'){
          const [x,y,slope,u,v,contrast]=sweeps[code].frames[start.before].tone;
          check(x.every((h,i)=>Math.abs(h-y[i])<1e-5&&Math.abs(u[i]-v[i])<1e-5),'Reset tone map');
          check(slope.every((s,i)=>Math.abs(s-1)<1e-5&&Math.abs(contrast[i]-1)<1e-5),'Reset derivatives');
        }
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
          draw(key);
          if(m.sliders.includes(key)){
            check(series.length>=9,'Missing shadow samples');
            check($('tone').querySelector('rect[opacity]'),'Missing pivot region');
            const base=sweeps[code].frames[start.before],edit=sweeps[code].frames[series[edge].frame];
            const span=base.spans[0][m.law==='brightness'?0:m.sliders.indexOf(key)];
            check(span[0]<span[1]&&span[1]<span[2],'Invalid pivot');
            check(base.tone[0].every((h,i)=>(h>span[0]&&h<span[2])||
              Math.abs(base.tone[1][i]-edit.tone[1][i])<1e-5),'Edit escaped its plotted support');
            set('compare',picks.reference);
            for(const id of ['zoom','ev','zoom','ev']){
              $(id).click();
              draw(key);
              check($('axisTitle').textContent.includes('EV')===$('ev').checked,'Wrong axis');
            }
            set('compare','');
          }
          $('restore').click();
          check($('before').src===$('after').src,'Undo failed');
        }
      }
      await Promise.all(['before','after'].map(async id=>{
        const el=$(id);
        await el.decode();
        check(el.naturalWidth===432&&el.naturalHeight===256,'Missing full photos, details or ramps');
      }));
    }
    check(scores===$('ranking').textContent,'Edit changed saved scores');
    for(const [code,m] of Object.entries(models)){
      set('audit',code);
      check(m.rows.length===18,'Missing matched grade');
      for(const trial of ['','0','1']){
        set('trial',trial);
        set('scope','all');
        const cells=m.rows.flatMap(row=>Object.values(trial===''?row.cells:row.starts[trial].controls));
        const buttons=[...$('matrix').querySelectorAll('button')];
        check(buttons.length===cells.length,'Missing control');
        check(buttons.filter(b=>b.textContent.includes('*')).length===cells.filter(c=>c.problematic).length,'Wrong flags');
        set('scope','shadow');
        const shadows=[...$('matrix').querySelectorAll('button')];
        check(shadows.length===m.sliders.length*18,'Missing shadow control');
        for(const b of shadows){
          b.click();
          check($('info').textContent.includes(b.title)&&$('info').textContent.includes('Remaining response'),'Wrong travel');
        }
        if(trial===''){
          // Inspection also marks the selected cell as current.
          const limited=shadows.filter(b=>b.matches('.near,.exact'));
          check(limited.length===m.shadow.near,'Incorrect inclusive counts for '+code);
          check(limited.filter(b=>b.matches('.exact')).length===m.shadow.exact,'Incorrect exact count for '+code);
        }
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


class B07BrowserTest(unittest.TestCase):
    def test_offline(self):
        with TemporaryDirectory(dir="/tmp") as home:
            folder = Path(home)
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = folder / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            html = Path(env["B07_HTML"]).resolve()
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK, html.as_uri()],
                           env=env, timeout=120, check=True)
