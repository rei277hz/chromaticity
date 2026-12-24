"""Exercise offline Warp, Tone and Toning plots using the pinned browser."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape

from color_tools.perceptual_grade_lut_fit import control_html, control_sweeps, control_toning_html
from tests.toning_example import example


_CHECKS = """
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
const modules = resolve(process.env.NPM, "node_modules/playwright-core/index.mjs");
const { chromium } = await import(pathToFileURL(modules).href);
const browser = await chromium.launch({
  executablePath: resolve(process.env.BROWSER, 'chrome'),
  args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-webgpu', '--disable-gpu']
});
try {
  const page = await browser.newPage({ offline: true });
  const errors = [];
  page.on('pageerror', error => errors.push(error));
  await page.goto(process.argv[1]);
  await page.evaluate({tone: checkToning, warp: checkPlots, convergence: checkConvergence,
                       appearance: checkAppearance, hue: checkHue, alternatives: checkAlternatives}[process.argv[2]]);
  if (errors.length) throw errors[0];
} finally {
  await browser.close();
}

function checkAlternatives() {
  const get = id => document.getElementById(id);
  const data = JSON.parse(get('study').textContent);
  const change = (id, value, event='change') => {
    get(id).value = value;
    get(id).dispatchEvent(new Event(event));
  };
  const choices = () => [...get('list').querySelectorAll('button')].map(b=>b.dataset.design);
  const selected = () => get('list').querySelector('[aria-pressed=true]').dataset.design;
  const rows = id => get(id).querySelectorAll('tbody tr').length;
  if (selected()!==data.recommended || choices().length!==data.ranking.length)
    throw Error('Missing initial ranking');
  const parent = {hue:'warp',density:'warp',exposure:'warp',hue_density:'warp',
                  saturation:'appearance',compression:'appearance'};
  function checkResponse() {
    const stage = get('panel').value;
    const {fits} = data.targets[get('grade').value];
    const ref = fits.reference?.curves;
    const valid = curve => curve && data.axes[curve[0]].every(Number.isFinite) && curve[1].every(Number.isFinite);
    for (const item of [...get('series').options]) {
      change('series',item.value);
      const samples = (fits[selected()] || fits.reference).curves[stage][item.value];
      if (!valid(samples)) {
        if (!get('cursor').disabled || get('plot').querySelector('polyline')) throw Error('Invalid plot retained');
        continue;
      }
      const other = parent[stage]==='warp' ? ref?.warp?.[item.value] :
        stage==='saturation' && item.value==='Final chroma' ? ref?.appearance?.['Before compression'] :
        ref?.[stage]?.[item.value];
      change('cursor',0,'input');
      const start = get('readout').textContent;
      change('cursor',1000,'input');
      const curves = get('plot').querySelectorAll('polyline');
      if (get('readout').textContent===start || curves.length!==(valid(other) ? 2 : 1) ||
          [...curves].some(line=>line.points.length<2) || /NaN|Infinity|undefined/.test(get('detail').innerHTML))
        throw Error('Invalid response for '+stage);
      change('cursor',500,'input');
    }
  }
  const edited = data.stages.filter(s=>data.ranking.some(r=>s in data.designs[r.design].groups));
  if (get('stage').length!==edited.length+1) throw Error('Missing edited stage');
  for (const stage of edited) {
    change('stage',stage);
    if (!choices().length || choices().some(k=>!(stage in data.designs[k].groups)))
      throw Error('Incorrect stage filter');
    get('list').querySelector('button').click();
    const panel = get('panel').value;
    if (get('title').textContent!==data.designs[selected()].label || (parent[panel] || panel)!==stage)
      throw Error('Stale stage selection');
    checkResponse();
  }
  change('stage','');
  const visited = new Set();
  const orders = new Set(data.ranking.map(row=>data.designs[row.design].order));
  if (orders.size>1 && orders.has(data.default_order)) {
    change('order','changed');
    if (!choices().length || choices().some(k=>data.designs[k].order===data.default_order))
      throw Error('Incorrect changed order filter');
  }
  for (const order of orders) {
    change('order',order);
    if (!choices().length || choices().some(k=>data.designs[k].order!==order))
      throw Error('Incorrect order filter');
    if (selected()==='reordered') {
      change('grade','open');
      if (get('trial').textContent.includes('bypassed')) throw Error('Changed order reused reference');
    }
    const expected = [...order].flatMap(c=>c==='T' ? ['tone','follow'] : [data.parts[c]]);
    if (data.targets[get('grade').value].mode==='aces') expected.push('output');
    const path = [...get('pipeline').querySelectorAll('button')];
    if (path.map(b=>b.dataset.panel).join()!==expected.join() ||
        [...get('panel').options].map(o=>o.value).join()!==expected.join()) throw Error('Wrong processing order');
    for (const button of path) {
      if (visited.has(button.dataset.panel)) continue;
      button.click();
      if (get('panel').value!==button.dataset.panel || button.getAttribute('aria-pressed')!=='true')
        throw Error('Stale pipeline selection');
      checkResponse();
      visited.add(button.dataset.panel);
    }
  }
  change('order','');
  for (const status of ['eligible','diagnostic','in_band','excluded']) {
    change('status',status);
    const expected = data.ranking.filter(row=>status==='diagnostic' ? data.designs[row.design].diagnostic :
      status==='excluded' ? !row.eligible && !data.designs[row.design].diagnostic : row[status]);
    if (choices().length!==expected.length) throw Error('Wrong eligibility filter');
  }
  change('status','');
  for (const option of get('grade').options) {
    change('scope',option.value);
    const ranked = data.ranking.map(row=>row.changes_pct[option.value].holdout);
    if (choices()[0]!==data.ranking[ranked.indexOf(Math.min(...ranked))].design)
      throw Error('Ranking ignored grade');
    change('grade',option.value);
    const {fits,filter} = data.targets[option.value];
    if (get('coverage').hidden !== !filter) throw Error('Wrong pixel coverage for grade');
    if (filter) {
      if ((option.value === 'ev0-2383fix' && option.text !== 'Direct 2383') || rows('mask')!==2 ||
          !get('coverage').textContent.includes(filter.rule)) throw Error('Missing display grade mask');
      for (const [i,part] of [filter.fit,filter.holdout].entries()) {
        const row = get('mask').querySelectorAll('tbody tr')[i];
        const expected = [part.pixels,part.retained,part.supported].map(x=>x.toLocaleString('en-US'));
        expected.push((100*part.mass).toFixed(3)+'%');
        if (expected.some((v,k)=>row.cells[k+1].textContent!==v)) throw Error('Incorrect retained pixels or mass');
      }
    }
    const actual = fits[selected()] || fits.reference;
    if (rows('starts')!==actual.starts.length || rows('grades')!==get('grade').length ||
        rows('settings')<Object.keys(actual.settings).length || !rows('regions') || !rows('checks'))
      throw Error('Missing grade diagnostics');
  }
  change('sort','cost');
  if (data.ranking.find(r=>r.design===choices()[0]).cost!==Math.min(...data.ranking.map(r=>r.cost)))
    throw Error('Incorrect cost ordering');
  change('order',[...orders][0]);
  for (const button of document.querySelectorAll('[data-pick]')) {
    button.click();
    if (selected()!==button.dataset.pick || get('order').value) throw Error('Stale study selection');
  }
}

function checkHue() {
  const get = id => document.getElementById('hue-'+id);
  const inputs = get('view').querySelectorAll('select');
  const [design, compare, grade, metric] = inputs;
  const point = get('sample');
  const change = (node, index) => {
    node.selectedIndex = index;
    node.dispatchEvent(new Event('change'));
  };
  if (design.length < 15 || design.length > 18 || compare.length !== design.length ||
      grade.length !== 8 || metric.length !== 3) throw Error('Missing layout, grade or metric');
  const wheels = new Set();
  const plots = new Set();
  for (let i=0; i<design.length; i++) {
    change(design, i);
    change(compare, (i+1) % design.length);
    change(grade, i % grade.length);
    const link = get('files');
    if (link.hash !== '#'+grade.value+'-'+design.value || !document.getElementById(link.hash.slice(1)))
      throw Error('Missing chart link for '+link.hash);
    if (get('numbers').querySelectorAll('tbody tr').length !== 6 ||
        !get('numbers').textContent.includes('Magenta–Red') ||
        get('errors').querySelectorAll('rect').length < 12)
      throw Error('Missing named transitions or source groups');
    for (let j=0; j<metric.length; j++) {
      change(metric, j);
      for (const sample of ['0','127','360']) {
        point.value = sample;
        point.dispatchEvent(new Event('input'));
        if (get('view').querySelector('output').value !== sample+'°' ||
            !get('view').querySelector('.readout').textContent.includes(design.selectedOptions[0].text))
          throw Error('Stale readout');
        const lines = get('map').querySelectorAll('polyline');
        if (lines.length !== 2 || [...lines].some(l => l.points.length !== 361) ||
            /NaN|Infinity|undefined/.test(get('map').innerHTML+get('wheel').innerHTML+get('errors').innerHTML))
          throw Error('Invalid curve');
        plots.add(lines[1].getAttribute('points'));
      }
    }
    wheels.add(get('wheel').innerHTML);
  }
  if (wheels.size !== design.length || plots.size < design.length) throw Error('Nonresponsive hue controls');
}

function checkAppearance() {
  const root = document.getElementById('response');
  const [design, grade, kind, height] = root.querySelectorAll('select');
  const point = root.querySelector('input');
  const link = document.getElementById('response-link');
  const change = (node, index) => {
    node.selectedIndex = index;
    node.dispatchEvent(new Event('change'));
  };
  if (design.length !== 20 || grade.length !== 8 || kind.length !== 4 || height.length !== 7)
    throw Error('Incomplete set of responses');
  const plotted = new Set();
  for (let i=0; i<design.length; i++) {
    change(design, i);
    change(grade, i % grade.length);
    if (link.hash !== '#'+grade.value+'-'+design.value || !document.getElementById(link.hash.slice(1)))
      throw Error('Missing fitted chart link');
    for (let j=0; j<kind.length; j++) {
      change(kind, j);
      if (height.disabled !== (kind.value === 'follow_gain')) throw Error('Wrong input domain');
      if (!height.disabled) change(height, i % height.length);
      for (const end of [point.min, point.max]) {
        point.value = end;
        point.dispatchEvent(new Event('input'));
        const lines = root.querySelectorAll('svg polyline');
        if (lines.length !== 3 || [...lines].some(line => line.points.length !== 161))
          throw Error('Missing curve samples');
        plotted.add(lines[2].getAttribute('points'));
        const text = root.querySelector('.readout').textContent;
        if (!text.includes(root.querySelector('output').value) || !text.includes('Holdout loss') ||
            /NaN|Infinity|undefined/.test(root.querySelector('svg').innerHTML + text))
          throw Error('Invalid plot or stale readout');
      }
    }
  }
  if (plotted.size < design.length) throw Error('Plots did not respond to the selections');
}

function checkConvergence() {
  const get = id => document.getElementById(id);
  function change(id, value) {
    get(id).value = value;
    get(id).dispatchEvent(new Event('change'));
  }
  if (!get('decision').textContent || get('quality').querySelectorAll('tbody tr').length !== 4 ||
      get('stops').querySelectorAll('tbody tr').length !== 3 ||
      get('budgets').textContent.split('✓').length !== 4)
    throw Error('Missing gate results');
  for (const d of get('design').options) {
    change('design', d.value);
    for (const g of get('grade').options) {
      change('grade', g.value);
      for (const [x,y,s] of [['iterations','jax_loss','0'],['seconds','projected_gradient','31'],
                            ['evaluations','jax_loss','best']]) {
        change('x',x);
        change('y',y);
        change('start',s);
        const chart = get('chart');
        if (chart.innerHTML.includes('NaN') || chart.innerHTML.includes('Infinity') ||
            (s!=='best' && (chart.querySelectorAll('polyline').length!==3 ||
              chart.querySelectorAll('circle').length!==3))) throw Error('Invalid convergence graph');
        if (s==='31' && !get('point').textContent.includes('Wide 31')) throw Error('Stale trial');
      }
    }
  }
}

function checkToning() {
  const root = document.getElementById('toning');
  const warp = document.getElementById('protection');
  const refinement = document.getElementById('refinement');
  const slope = document.getElementById('slope-response');
  if (slope) {
    const point = slope.querySelector('input'), axis = slope.querySelector('select');
    const read = () => slope.querySelector('.readout').textContent;
    for (const mode of ['continuous','relative','rounded']) {
      axis.value = mode;
      axis.dispatchEvent(new Event('change'));
      const plots = Array.from(slope.querySelectorAll('polyline'), p => p.getAttribute('points'));
      if (plots.length!==3 || plots.some(p=>/NaN|Infinity/.test(p) || p.split(' ').length!==241))
        throw Error('Incomplete slope curves');
      if (mode==='relative' && !['40.0%','25.0%','14.3%'].every(f=>read().includes(f)))
        throw Error('Incorrect local slope at half the transition');
      for (const [x,fraction] of [['0','0.0%'],['240','100.0%']]) {
        point.value = x;
        point.dispatchEvent(new Event('input'));
        if (read().split(fraction).length!==4) throw Error('Stale slope response');
      }
    }
  }
  if (refinement && (!refinement.textContent.includes('32 versus 64 starts') ||
                     refinement.querySelectorAll('a').length!==16))
    throw Error('Missing refinement comparisons');
  if (warp) {
    const field = id => warp.querySelector('#'+id);
    const lines = () => Array.from(warp.querySelectorAll('polyline'), p=>p.getAttribute('points'));
    const initial = lines();
    if (initial.length!==6 || initial.some(p=>p.includes('NaN') || p.split(' ').length!==401))
      throw Error('Incomplete protection curves');
    field('power').value = '6';
    field('power').dispatchEvent(new Event('input'));
    if (lines().some((p,i)=>(p===initial[i]) !== (i<5))) throw Error('Stale exponent');
    for (const h of ['0.05','0.65','1']) {
      field('half').value = h;
      field('half').dispatchEvent(new Event('input'));
      field('at-half').click();
      if (field('weights').textContent.split('50.0%').length!==7) throw Error('Half influence mismatch');
    }
  }
  const get = id => root.querySelector('#'+id);
  const initial = get('design').value;
  const data = JSON.parse(root.querySelector('script').textContent);
  if (initial!==data.recommended) throw Error('Unexpected default');
  for (const ramp of document.querySelectorAll('.ramp')) {
    if (initial!==data.baseline && ramp.querySelector('select').value!==initial) throw Error('Stale D65 ramp');
  }
  function set(id,value,event='input') {
    get(id).value = value;
    get(id).dispatchEvent(new Event(event));
  }
  function lines(id) {
    const plots = Array.from(get(id).querySelectorAll('polyline'), p => p.getAttribute('points'));
    if (!plots.length || plots.some(p=>!p || p.includes('NaN'))) throw Error('Invalid plot '+id);
    return plots;
  }
  for (const option of get('design').options) {
    set('design',option.value,'change');
    for (const grade of get('grade').options) {
      set('grade',grade.value,'change');
      const anchor = document.getElementById(get('settings').hash.slice(1));
      if (!anchor || anchor.querySelectorAll('.files a').length!==2) throw Error('Missing fit links');
      const {screen,landmarks} = data.grades[grade.value].choices[option.value];
      const rows = get('mapping').querySelectorAll('tbody tr');
      if (rows.length!==landmarks.input_nits.length ||
          (rows.length===5)!==get('mapping').textContent.includes('Low midtones')) throw Error('Stale mapping');
      if (!get('screen').textContent.startsWith(screen.passed?'Passed':'Failed')) throw Error('Stale screen');
      if (data.grades[grade.value].choices[option.value].transition) {
        if (warp) {
          set('transition-step',get('transition-step').max);
          if (+get('transition-value').value!==100) throw Error('Incorrect transition cap');
        }
        if (refinement) {
          if (+get('transition-step').max!==2) throw Error('Unexpected refinement transition count');
          for (const [index,expected] of [55,60,65].entries()) {
            set('transition-step',index);
            if (+get('transition-value').value!==expected) throw Error('Incorrect fixed transition');
          }
        } else {
          set('transition-step',0);
          if (+get('transition-value').value!==1) throw Error('Stale transition value');
        }
        get('transition-reset').click();
        if (!get('transition-readout').textContent.endsWith('change 0%')) throw Error('Stale sensitivity');
      }
    }
    for (const metric of get('metric').options) {
      set('metric',metric.value);
      set('range','all');
      set('cursor',360);
      const curves = lines('curves');
      if (curves[0].split(' ').length!==361 || !get('values').textContent.includes('10000 neutral nits'))
        throw Error('Incomplete neutral ramp');
      if (metric.value==='weights' && curves.length!==data.designs[option.value].levels.length)
        throw Error('Missing Toning weights');
      set('range','100');
      if (get('values').textContent.includes('10000 neutral nits')) throw Error('Stale cursor');
    }
    if (!get('overlap').querySelector('tbody tr')) throw Error('Missing diagnostics');
  }
  for (const option of get('shape').options) {
    set('shape',option.value,'change');
    const [before,after] = lines('shape-plot');
    if (before===after) throw Error('Unresponsive control '+option.text);
    get('reset').click();
    const [a,b] = lines('shape-plot');
    if (a!==b || +get('amount').value!==0) throw Error('Failed Tone reset');
  }
  for (const option of get('tint').options) {
    set('tint',option.value,'change');
    set('shift',8);
    if (get('swatch-table').querySelectorAll('.selected').length!==8 || +get('tint-value').value!==12)
      throw Error('Missing selected color');
    get('clear').click();
    if (+get('tint-value').value!==0) throw Error('Failed Toning reset');
  }
}

function checkPlots() {
  const section = document.querySelector('.hue-sweep');
  const [move, metric] = section.querySelectorAll('select');
  const [amount, cursor] = section.querySelectorAll('input');
  const line = () => section.querySelector('polyline:last-of-type').getAttribute('points');
  if (move.options.length !== 15 || metric.options.length !== 6) throw Error('Missing options');
  for (const option of move.options) {
    move.value = option.value;
    move.dispatchEvent(new Event('change'));
    if (!section.querySelector('.hint').textContent) throw Error('Missing guidance');
    const changed = line();
    section.querySelector('button').click();
    if (changed === line()) throw Error('Default plot hides ' + option.text);
    for (const choice of metric.options) {
      metric.value = choice.value;
      metric.dispatchEvent(new Event('input'));
      for (const end of [amount.min, amount.max]) {
        amount.value = end;
        amount.dispatchEvent(new Event('input'));
        if (line().includes('NaN') || line().split(' ').length !== 361) throw Error('Invalid sweep');
      }
    }
    section.querySelector('button').click();
    if (parseFloat(section.querySelector('output').value) !== 0) throw Error('Failed to reset');
  }
  cursor.value = 180;
  cursor.dispatchEvent(new Event('input'));
  if (!section.querySelector('.readout').textContent.startsWith('180°')) throw Error('Stale readout');
  move.value = Array.from(move.options).find(option => option.text.endsWith('Midpoint Hue')).value;
  move.dispatchEvent(new Event('change'));
  amount.value = amount.max;
  amount.dispatchEvent(new Event('input'));
  const readout = section.querySelector('.readout').textContent;
  if (!readout.startsWith('300° input') || !readout.includes('Hue shift (°) 27')) throw Error(readout);
}
"""


class WarpToneBrowserTest(unittest.TestCase):
    def test_toning(self):
        if "ALT_REPORT" in os.environ:
            self._check(Path(os.environ["ALT_REPORT"]).read_text(), "alternatives")
            return
        if "ALT_FIXTURE" in os.environ:
            from color_tools.perceptual_grade_lut_fit import alt_html
            from tests import alt_html_test
            for refined in (False, True):
                self._check(alt_html.explore(alt_html_test.example(refined=refined)), "alternatives")
            return
        if "HUE_REPORT" in os.environ:
            self._check(Path(os.environ["HUE_REPORT"]).read_text(), "hue")
            return
        if "APPEARANCE_REPORT" in os.environ:
            self._check(Path(os.environ["APPEARANCE_REPORT"]).read_text(), "appearance")
            return
        if "CONVERGENCE_REPORT" in os.environ:
            self._check(Path(os.environ["CONVERGENCE_REPORT"]).read_text(), "convergence")
            return
        if "TONING_REPORT" in os.environ:
            self._check(Path(os.environ["TONING_REPORT"]).read_text(), "tone")
            return
        with TemporaryDirectory() as folder:
            report = example(Path(folder))
            self._check(control_html.page(report, extra=control_toning_html.explore(report)), "tone")

    def test_sweep(self):
        report = {"designs": {"base": {"geometry": "matrix", "ja_tone": False, "ja_follow": False}},
                  "recommended": "base", "ranking": [], "stock_holdout": {}, "driver_changes": [],
                  "interaction_pct_points": {}, "hue_sweeps": control_sweeps.hue_sweeps()}
        self._check(f"""<!doctype html><html><head><style>{control_html._STYLE}</style></head>
<body>{control_html._warp_choices(report)}<script>{control_html._SCRIPT}</script></body></html>""", "warp")

    def _check(self, content, study):
        with TemporaryDirectory(dir="/tmp") as folder:
            config = Path(folder) / "fonts.conf"
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=folder, TMP=folder, TEMP=folder, HOME=folder)
            page = Path(folder) / "report.html"
            page.write_text(content, encoding="utf-8")
            subprocess.run([os.environ["NODE"], "--input-type=module", "-e", _CHECKS, page.as_uri(), study],
                           env=env, timeout=90, check=True)
