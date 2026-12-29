"""Exercise the standalone B08 viewer in Chromium with networking disabled."""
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
    function draw(key,frame){
      check(!$('workbench').hidden&&$('failure').hidden,'Unavailable preview');
      check($('readout').textContent.includes(heightLabel(frame.levels[2])),'Stale crossover');
      const panels=[['tone',2],['compression',2],['guides',6],['curvature',6]];
      if(key!=='merged_black_level') panels.push(['slope',2],['contrast',2]);
      for(const [id,count] of panels){
        const paths=[...$(id).querySelectorAll('polyline')];
        check(paths.length===count&&paths.every(l=>l.getTotalLength()>0),'Empty '+id);
        check($(id).getBoundingClientRect().height>0,'Hidden '+id);
        check(!/NaN|Infinity|undefined/.test($(id).outerHTML),'Invalid '+id);
        if(id==='guides'||id==='curvature'){
          const marks=frame.levels.filter(v=>!$('high').checked||v>=.75);
          check($(id).querySelectorAll('[data-knot]').length===marks.length,'Missing '+id+' landmark');
        }
      }
    }
    const keys=Object.keys(sweeps);
    check(keys.includes(picks.reference)&&keys.length===$('model').length,'Incomplete models');
    check($('decision').textContent.includes('No redesign')===!picks.best,'Winner message');
    check($('ranking').rows.length===Object.keys(models).length,'Missing results');
    check($('geometry').rows.length===$('ranking').rows.length,'Missing geometry');
    const trials=[...$('trial').options].map(option=>option.value);
    const count=trials.length-1;
    check([2,4].includes(count)&&trials.every((id,i)=>id===(i?String(i-1):'')),'Unmatched start selector');
    if(count===2) check(Object.values(models).some(m=>m.region.length===3),'Missing crossover alternative');
    const scores=$('ranking').textContent;
    for(const [code,m] of Object.entries(models)){
      check(keys.includes(code)===(m.passed===18&&m.reset),'Missing or unchecked preview '+code);
      const row=[...$('ranking').rows].find(row=>row.dataset.code===code);
      check(row.cells[2].textContent===pct(m.holdout)&&row.cells[3].textContent===pct(m.validation),'Score mismatch');
      for(const reason of m.reasons) check(row.textContent.includes(nice(reason)),'Missing exclusion');
      row.cells[0].querySelector('button').click();
      check($('audit').value===code&&$('geometry').querySelector('.selected').dataset.code===code,'Wrong model');
      if(!keys.includes(code)) continue;
      row.cells[1].querySelector('button').click();
      check($('model').value===code,'Stale preview model');
      const shown=m.rows.find(r=>r.grade===study.grade&&r.weight==='photo');
      const expected=Object.keys(shown.cells).filter(k=>main(shown.cells[k]));
      check(expected.length===$('control').length,'Wrong control count');
      for(const state of ['reset','fit']){
        set('state',state);
        const {starts,frames}=sweeps[code],start=starts[state],base=frames[start.before];
        if(state==='reset'){
          check(base.levels.every((h,i)=>Math.abs(m.levels[i]-h)<1e-6),'Reset geometry mismatch');
          check(base.curvature.slice(1).flat().every(k=>k===0),'Reset curvature');
          check(base.guides.slice(1).every((g,i)=>g.every(x=>Math.abs(x-.25*(i+1))<1e-6)),'Reset saturation');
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
          const frame={...base,...frames[series[edge].frame]};
          check($('after').src.endsWith(frame.image),'Stale edit '+key);
          check($('position').textContent.includes(pos(series[edge].unit)),'Stale setting');
          draw(key,frame);
          if(m.region.includes(key)){
            check(series.length>=9,'Missing regional samples');
            if(key==='tonal_crossover'){
              check(frame.levels[0]===base.levels[0]&&frame.levels[4]===base.levels[4],'Endpoints moved');
              const delta=frame.levels[2]-base.levels[2];
              if(Math.abs(delta)>1e-6) for(const i of [1,3]){
                check((frame.levels[i]-base.levels[i])*delta>0,'Bend moved the wrong way');
              }
              if(state==='reset') check(frame.image===base.image,'Neutral crossover affected pixels');
            }
            set('compare',picks.reference);
            $('high').click();
            draw(key,frame);
            $('high').click();
            set('compare','');
          }
          if(m.sliders.includes(key)){
            check(series.length>=9&&$('tone').querySelector('rect[opacity]'),'Missing shadow pivot');
            for(const id of ['zoom','ev','zoom','ev']){
              $(id).click();
              draw(key,frame);
              check($('axisTitle').textContent.includes('EV')===$('ev').checked,'Wrong axis');
            }
          }
          $('restore').click();
          check($('before').src===$('after').src,'Undo failed');
        }
      }
      await Promise.all(['before','after'].map(async id=>{
        const el=$(id);
        await el.decode();
        check(el.naturalWidth===432&&el.naturalHeight===256,'Missing photos, details or ramps');
      }));
    }
    check(scores===$('ranking').textContent,'Edit changed saved scores');
    for(const [code,m] of Object.entries(models)){
      set('audit',code);
      check(m.rows.length===18,'Missing matched grade');
      for(const row of m.rows){
        check(row.starts.length===count&&row.starts.every((s,i)=>s.start===i),'Unmatched starts for '+code);
      }
      for(const trial of trials){
        set('trial',trial);
        set('scope','all');
        const cells=m.rows.flatMap(row=>Object.values(trial===''?row.cells:row.starts[trial].controls));
        const all=[...$('matrix').querySelectorAll('button')];
        check(all.length===cells.length,'Missing control');
        check(all.filter(b=>b.textContent.includes('*')).length===cells.filter(c=>c.problematic).length,'Wrong flags');
        for(const [scope,keys] of [['regional',m.region],['shadow',m.sliders]]){
          set('scope',scope);
          const buttons=[...$('matrix').querySelectorAll('button')];
          check(buttons.length===keys.length*18,'Missing '+scope+' control');
          for(const b of buttons){
            b.click();
            const info=$('info').textContent;
            check(info.includes(b.title)&&info.includes(b.matches('.inactive')?'no effect':'Remaining response'),'Wrong travel');
          }
          if(trial===''){
            const limited=buttons.filter(b=>b.matches('.near,.exact'));
            check(limited.length===m[scope].near,'Wrong near count for '+code+' '+scope);
            check(limited.filter(b=>b.matches('.exact')).length===m[scope].exact,'Wrong exact count');
          }
        }
      }
    }
  });
  await page.setViewportSize({width:375,height:812});
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)) throw Error('Mobile overflow');
  if(errors.length) throw errors[0];
} finally {await browser.close()}
"""


class B08BrowserTest(unittest.TestCase):
    def test_offline(self):
        with TemporaryDirectory(dir="/tmp") as home:
            folder = Path(home)
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = folder / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            html = Path(env["B08_HTML"]).resolve()
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK, html.as_uri()],
                           env=env, timeout=120, check=True)
