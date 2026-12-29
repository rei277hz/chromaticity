// All pixels and curves come from the same frozen model and the same physical edit.
'use strict';
const $=id=>document.getElementById(id);
const study=JSON.parse($('study').textContent);
const {picks,models,sweeps}=study;
const widgets=globalThis.studyWidgets??{};
const titles=widgets.titles??{best:'Lowest holdout error',ergonomic:'Ergonomic choice',simpler:'Simpler choice',
              reference:'B05 archive',baseline:'B06 refit of B05'};
const nice=s=>s.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase());
const labels={shadow_color:'Shadow Saturation',highlight_color:'Highlight Saturation',merged_black_level:'Black Level',
  saturation_stops:'Saturation · stops',chroma_compression_strength_squared:'Compression Strength²',
  sqrt_chroma_compression_strength:'√ Compression Strength'};
const nameOf=s=>widgets.labels?.[s]??labels[s]??nice(s);
const number=(n,d=3)=>Number.isFinite(n)?Number(n.toFixed(d)).toString():'—';
const pct=(n,d=2)=>Number.isFinite(n)?(n>0?'+':'')+n.toFixed(d)+'%':'—';
const pos=n=>(100*n).toFixed(1)+'%';
const main=c=>c.scope==='tone'||c.scope==='appearance';
const intents={
  shadow_contrast:'More contrast steepens the curve at the shadow anchor. Watch for black fabric and hair losing separation on either side.',
  midtone_contrast:'More contrast steepens the curve at the midtone anchor. Watch the transition from shade to direct light.',
  black_contrast:'Changes the slope leaving black. Watch for lost texture near the darkest end of the ramp.',
  white_contrast:'Changes the slope at white. Check whether detail near white separates without a sudden change in the shoulder.',
  peak_contrast:'Changes the slope entering the peak and continuing beyond it. Watch the last stops of the ramp.',
  merged_black_level:'Changes the output at zero lightness. Watch whether dark detail stays distinct as the black floor moves.',
  shadow_color:'Changes saturation below the neutral lightness. Watch how dark colors separate from gray.',
  highlight_color:'Changes saturation above the neutral lightness. Check whether bright colors change gradually or turn abruptly near the peak.',
  saturation_stops:'Scales global chroma. The three guides can move by different amounts on the compressed axis.',
  saturation_contrast:'Separates muted from vivid colors around the pivot. Check the center guide as well as both outer guides.',
  saturation_pivot:'Moves the crossing point for Saturation Contrast. It has no effect when contrast is neutral.',
  muted_stops:'Adjusts the response of low saturation colors. Check whether neutrals stay neutral.',
  vivid_stops:'Adjusts the most saturated colors. Check the ends of the colored ramps.',
  saturation_knee:'Raises or lowers the saturation at which compression starts. Strength must be nonzero.',
  compression_density:'Higher density darkens compressed colors. Strength must be nonzero.'
};
function explain(key) {
  const hint=widgets.explain?.(key,models[$('model').value]);
  if(hint) return hint;
  if(key.startsWith('input_')) return 'Higher input values move this anchor to the right, darkening its neighborhood. The other input anchors stay fixed.';
  if(key.includes('compression_strength')) return 'Increasing Strength brings saturated colors closer to the neutral axis beyond the knee.';
  return intents[key]??'Check where the response starts and whether other regions change as well.';
}
function option(id,key,label=key){$(id).add(new Option(label,key))}
function add(root,tag,text){
  const element=document.createElement(tag);
  if(text!==undefined) element.textContent=text;
  root.append(element);
  return element;
}
function plot(id,rows,axis,key=id,{ordinate=axis,span,label,unity=false,vertical=id==='guides',levels}={}){
  const svg=$(id);
  svg.replaceChildren();
  svg.setAttribute('viewBox','0 0 322 318');
  function draw(tag,attrs,text){
    const el=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
    if(text!==undefined) el.textContent=text;
    svg.append(el);
  }
  const [lo,hi]=axis,[bottom,top]=ordinate;
  const X=x=>44+264*(x-lo)/(hi-lo),Y=y=>276-264*(y-bottom)/(top-bottom);
  const tick=(x,percent)=>percent?Math.round(x*100)+'%':number(x,1);
  const clip=id+'Clip';
  draw('clipPath',{id:clip});
  draw('rect',{x:44,y:12,width:264,height:264});
  $(clip).append(svg.lastChild);
  if(span){
    const [a,p,b]=span;
    draw('rect',{x:X(a),y:12,width:X(b)-X(a),height:264,fill:'var(--cool)',opacity:.09,'clip-path':'url(#'+clip+')'});
    draw('path',{d:'M'+X(p)+' 12V276',stroke:'var(--cool)',opacity:.6,'clip-path':'url(#'+clip+')'});
  }
  for(let i=0;i<5;i++){
    const v=lo+i*(hi-lo)/4,w=bottom+i*(top-bottom)/4;
    draw('path',{d:'M44 '+Y(w)+'h264M'+X(v)+' 12V276',stroke:'var(--line)',fill:'none'});
    draw('text',{x:38,y:Y(w)+4,'text-anchor':'end'},tick(w,vertical||top===1&&bottom===0));
    draw('text',{x:X(v),y:294,'text-anchor':'middle'},tick(v,hi===1&&lo===0));
  }
  if(!vertical) draw('path',{d:unity?'M44 '+Y(1)+'h264':'M44 276L308 12',stroke:'#697581','stroke-dasharray':'2 4'});
  if(levels){
    for(const [i,v] of levels.entries()){
      if(v<bottom||v>top) continue;
      draw('path',{d:'M44 '+Y(v)+'h264',stroke:i===2?'var(--cool)':'#a0b1c3',
        'data-knot':i,'stroke-dasharray':i===2?'6 4':'2 4',opacity:i===2 ? .85 : .5});
    }
  }
  label??=id==='guides'?'Saturation':id==='tone'?(key==='black'?'Input Jₐ':'Input H–K'):'Input saturation';
  draw('text',{x:176,y:315,'text-anchor':'middle'},label);
  for(const [j,row] of rows.entries()){
    const [x,...ys]=row[key];
    for(const [i,y] of ys.entries()){
      if(id==='compression'&&i>0) break;
      const points=x.map((v,k)=>(vertical?[X(y[k]),Y(v)]:[X(v),Y(y[k])]).join(',')).join(' ');
      draw('polyline',{points,fill:'none',stroke:j?'var(--cool)':'var(--warm)',
           'clip-path':'url(#'+clip+')',
           'stroke-width':j?2.45:2.9,'stroke-dasharray':j?'none':'6 5','stroke-linejoin':'round'});
    }
  }
}
function drawFrames(){
  const code=$('model').value, key=$('control').value, state=$('state').value;
  const other=$('compare').value||code;
  const {frames,starts}=sweeps[code],start=starts[state],steps=start.edits[key];
  const entry=steps[Number($('step').value)], reference=sweeps[other].starts[state];
  const pair=[sweeps[other].frames[reference.before],{...frames[start.before],...frames[entry.frame]}];
  const orig=reference.edits[key]?.find(s=>s.frame===reference.before);
  const label=orig?' · '+number(orig.value):' · control absent';
  $('beforeLabel').textContent=other+' · before'+label;
  $('afterLabel').textContent=code+' · '+nameOf(key)+' · '+number(entry.value);
  const readout=number(entry.value)+' ('+pos(entry.unit)+')';
  $('position').textContent=readout;
  $('step').setAttribute('aria-valuetext',readout);
  for(const [i,id] of ['before','after'].entries()){
    const img=$(id);
    // Drop the previous decoded image while a newly selected frame loads.
    const next=img.cloneNode(false);
    next.src='data:image/jpeg;base64,'+pair[i].image;
    img.replaceWith(next);
  }
  const black=key==='merged_black_level';
  if(widgets.draw){
    widgets.draw(pair,key,steps,frames,start);
    return;
  }
  const axis=black?'black':'tone';
  // A common scale across the entire sweep keeps stationary knots still.
  const extents=[pair[0][axis],...steps.map(s=>frames[s.frame][axis]??frames[start.before][axis])];
  const max=$('zoom').checked?32:Math.ceil(Math.max(...extents.flatMap(r=>r.map(a=>a.at(-1))))/4)*4;
  $('axisTitle').textContent=black?'Black Level':'Tone Curve';
  $('axisNote').textContent=black?'Signed Jₐ through the isolated Black Level stage.':'Input and output H–K lightness up to 125% of the input peak, with Black Level bypassed.';
  plot('tone',pair,[black?-max:0,max],axis);
  plot('guides',pair,[0,1]);
  plot('compression',pair,[0,1]);
  $('density').textContent='At 98% input saturation, Jₐ goes from '+number(pair[0].compression[2].at(-1),2)+' to '+number(pair[1].compression[2].at(-1),2)+'.';
}
function restore(){
  const start=sweeps[$('model').value].starts[$('state').value], key=$('control').value;
  const steps=start.edits[key];
  $('step').max=steps.length-1;
  $('step').value=steps.findIndex(s=>s.frame===start.before);
  $('minimum').textContent=number(steps[0].value);
  $('maximum').textContent=number(steps.at(-1).value);
  $('intent').textContent=explain(key);
  const row=models[$('model').value].rows.find(r=>r.grade===study.grade&&r.weight==='photo');
  const cell=row.cells[key], cost=cell.inward;
  const status='At the fitted value · '+nice(cell.status)+' · '+pos(cell.unit)+' of travel. ';
  $('setting').textContent=$('state').value==='fit'?status+(cost?
    'Moving '+pos(Math.abs(cost.step))+' inward changes training error by '+pct(cost.train_pct)+' and holdout error by '+pct(cost.holdout_pct)+'.':''):
    'Reset starts at the neutral setting. Positions sample the feasible travel of one slider.';
  drawFrames();
}
function choose(code){
  $('model').value=code;
  const keys=Object.keys(sweeps[code].starts.fit.edits), current=$('control').value;
  $('control').replaceChildren();
  for(const key of keys) option('control',key,nameOf(key));
  const preferred=widgets.preferredControl??'shadow_contrast';
  $('control').value=keys.includes(current)?current:keys.includes(preferred)?preferred:keys[0];
  for(const button of $('picks').children) button.classList.toggle('selected',button.dataset.code===code);
  restore();
  $('audit').value=code;
  heatmap();
}
function gradeName(key){
  const stock=key.includes('5219')?'5219':key.includes('8547')?'8547':'2383';
  const shift=key.startsWith('evm')?'−'+key[3]:'0';
  return stock==='2383'?stock:stock+(key.endsWith('2383fix')?' + print '+shift:' only');
}
function inspect(button,record,row){
  $('matrix').querySelector('.current')?.classList.remove('current');
  button.classList.add('current');
  const el=$('info');
  el.replaceChildren();
  add(el,'strong',button.title);
  const [a,b]=record.travel;
  el.append(' · '+nice(record.status)+' · '+number(record.value,5)+' · available travel ↓ '+pos(a)+' / ↑ '+pos(b));
  if(record.old_limit) el.append(' · reaches the '+(widgets.boundaryLabel??'B05')+' boundary');
  if(record.constrained) el.append(' · neighbor constrains travel');
  add(el,'br');
  const cost=record.inward;
  if(cost) el.append('Moving '+pos(Math.abs(cost.step))+' inward changes training error by '+pct(cost.train_pct)+' and holdout error by '+pct(cost.holdout_pct)+'. ');
  if(record.fitted){
    const {overlap,cancellation}=record.fitted;
    el.append('UCS RMS per 1% at reset / fitted '+number(record.reset.rms)+' / '+number(record.fitted.rms)+'. ');
    if(overlap.control) el.append('Most overlap with '+nameOf(overlap.control)+' ('+pos(overlap.amount)+'). ');
    if(cancellation.control) el.append('Most cancellation with '+nameOf(cancellation.control)+' ('+pos(cancellation.amount)+').');
  } else {
    el.append(row.starts[$('trial').value].feasible?'Passed training checks.':'Rejected in training checks.');
  }
  widgets.inspect?.(el,record);
}
function heatmap(){
  const code=$('audit').value,trial=$('trial').value,scope=$('scope').value,filter=$('filter').value;
  const rows=models[code].rows;
  const cells=rows.map(r=>trial===''?r.cells:r.starts[trial].controls);
  const names=[...new Set(cells.flatMap(c=>Object.keys(c)))];
  widgets.order?.(names);
  $('matrix').replaceChildren();
  const table=add($('matrix'),'table'),head=add(add(table,'thead'),'tr'),body=add(table,'tbody');
  add(head,'th','Control');
  for(let i=0;i<rows.length;i+=2){
    const r=rows[i];
    const th=add(head,'th');
    th.title=r.grade+' · '+r.weight;
    th.colSpan=2;
    const rejected=j=>trial!==''&&!rows[j].starts[trial].feasible?' ×':'';
    th.append(gradeName(r.grade));add(th,'br');
    th.append('P'+rejected(i)+'　 U'+rejected(i+1));
  }
  $('info').textContent='No controls match the selected filters.';
  let first,flagged;
  for(const key of names){
    const records=cells.map(c=>c[key]);
    const any=records.find(Boolean);
    const include=widgets.filter?.(scope,key,any)??(scope==='all'||(scope==='main')===main(any));
    if(!include) continue;
    if(filter==='near'&&!records.some(r=>r?.near||r?.old_limit)) continue;
    if(filter==='flagged'&&!records.some(r=>r?.problematic)) continue;
    const tr=add(body,'tr');
    add(tr,'th',nameOf(key));
    for(const [i,record] of records.entries()){
      const cell=add(tr,'td');
      if(!record) continue;
      const text=Math.round(100*record.unit)+(record.problematic?'*':'');
      const button=add(cell,'button',text);
      button.title=nameOf(key)+' · '+rows[i].grade+' · '+rows[i].weight+' · '+pos(record.unit);
      button.setAttribute('aria-label',button.title);
      button.className=record.status;
      const show=()=>inspect(button,record,rows[i]);
      button.onclick=button.onfocus=show;
      first??=show;
      if(record.problematic) flagged??=show;
    }
  }
  (flagged??first)?.();
  for(const row of $('ranking').rows) row.classList.toggle('selected',row.dataset.code===code);
}
function init(){
  const codes=Object.keys(sweeps);
  $('preview').hidden=!codes.length;
  for(const code of codes){
    option('model',code);
    option('compare',code,code+' · unedited');
    if(!Object.values(picks).includes(code)) continue;
    const button=add($('picks'),'button');
    button.dataset.code=code;
    const roles=Object.keys(picks).filter(k=>picks[k]===code).map(k=>titles[k]);
    add(button,'small',roles.join(' · '));
    add(button,'strong',code);
    button.append(pct(models[code].holdout)+' holdout vs '+(widgets.label??'B05'));
    button.onclick=()=>choose(code);
  }
  $('grade').textContent='Photo-weighted Kodak 5219 −2 EV with 2383 +2 EV. Other controls stay fixed. Move the slider to inspect each sampled setting.';
  $('files').textContent=study.files.join('　 /　 ');
  for(const code of study.order??Object.keys(models).sort((a,b)=>models[a].holdout-models[b].holdout)){
    option('audit',code);
    const model=models[code],controls=model.rows.flatMap(row=>Object.values(row.cells)).filter(main);
    const row=add($('ranking'),'tr');
    row.dataset.code=code;
    const link=add(add(row,'td'),'button',code);
    link.onclick=()=>{$('audit').value=code;heatmap();$('limits').scrollIntoView()};
    if(widgets.scores){widgets.scores(row,model,code);continue}
    const counts=[controls.filter(c=>c.exact).length,controls.filter(c=>c.near&&!c.exact).length,
                  controls.filter(c=>c.problematic).length];
    for(const v of [model.controls.xyz+' / '+model.controls.aces,model.reset?model.passed+'/18':'Reset failed',
                    pct(model.holdout),pct(model.validation),...counts]) add(row,'td',v);
  }
  $('step').oninput=drawFrames;
  $('control').onchange=$('restore').onclick=$('state').onchange=restore;
  $('compare').onchange=$('zoom').onchange=drawFrames;
  $('model').onchange=()=>choose($('model').value);
  for(const id of ['audit','scope','filter','trial']) $(id).onchange=heatmap;
  widgets.setup?.();
  if(codes.length) choose(codes[0]); else heatmap();
  $('workbench').hidden=false;
}
function fail(message){
  $('workbench').hidden=true;
  $('failure').textContent='Preview unavailable. '+message;
  $('failure').hidden=false;
}
window.addEventListener('error',e=>fail(e.message));
try {init()} catch(e){fail(e.message);throw e}
