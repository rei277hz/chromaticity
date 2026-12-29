// All images, curves, scores and control positions belong to the same frozen fit.
'use strict';
const $=id=>document.getElementById(id);
const study=JSON.parse($('study').textContent);
const {order,reference,peak,models,picks}=study;
const candidates=order.filter(c=>c!==reference&&c!==peak);
const colors=['#86c7ff','#ffc785','#80e7d7'];
const name=code=>code===reference?'B07 S3':code===peak?'B08 Peak CF-QO':code;
const penalty=m=>m.penalty?'Penalized · λ '+m.penalty:'Raw fit';
const decision=code=>{
  const m=models[code];
  if(code===reference||code===peak) return 'Reference';
  if(m.eligible) return 'Eligible';
  return m.reasons.join(' · ')||'Excluded';
};
const nice=s=>s.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase());
const labels={shadow_color:'Shadow Saturation',highlight_color:'Highlight Saturation',
              merged_black_level:'Black Level',saturation_stops:'Saturation (stops)',
              sqrt_chroma_compression_strength:'√ Compression Strength'};
const control=k=>labels[k]??nice(k);
const fixed=(x,d=3)=>Number.isFinite(x)?x.toFixed(d):'—';
const pct=x=>Number.isFinite(x)?(x>0?'+':'')+fixed(x,2)+'%':'—';
const position=x=>fixed(100*x,1)+'%';
const chosen=()=>[reference,peak,$('model').value];
const current=code=>models[code].rows.find(r=>r.grade===$('grade').value&&r.weight===$('weight').value);
function add(root,tag,text){
  const el=document.createElement(tag);
  if(text!==undefined) el.textContent=text;
  root.append(el);
  return el;
}
function metric(root,label,value){
  const p=add(root,'p',label);
  p.className='metric';
  add(p,'strong',value);
}
function photos(){
  $('photos').replaceChildren();
  for(const [i,code] of chosen().entries()){
    const m=models[code],r=current(code),article=add($('photos'),'article');
    article.dataset.code=code;
    article.style.setProperty('--accent',colors[i]);
    add(article,'h3',name(code));
    add(article,'small',penalty(m));
    if(r.frame?.image){
      const image=add(article,'img');
      image.alt=name(code)+' · '+r.grade+' · '+r.weight+' · photographs, shadow details and ramps';
      image.src='data:image/jpeg;base64,'+r.frame.image;
      image.onerror=fail;
    }else{
      add(article,'p',r.frame?'Open XYZ grade · curves only':'Unavailable · numerical checks failed').className='warm';
    }
    metric(article,'Holdout ΔE²',fixed(r.holdout,4));
    metric(article,'Independent 512 ΔE²',fixed(r.validation,4));
    metric(article,'Flagged controls',Object.values(r.cells).filter(c=>c.problematic).length);
    metric(article,'Input Shadows',fixed(r.cells.input_shadows_nits?.value,5)+' nits');
    add(article,'p',m.label);
  }
  $('files').textContent=current(reference).mode==='aces'?
    'Scene-linear Rec.2020 sources · '+study.files.join(' and ')+
    '. Enlarged shadow details are shown at the same exposure. Neutral, red, green and blue ramps span −10 to +6 EV around 18% gray. All previews use ACES 2 SDR in sRGB.':
    'Open XYZ grades have no display transform. The plots and scores use the fitted open grade.';
}
function draw(root,code,id,frame,extent,color){
  const panel=add(root,'figure');
  add(panel,'figcaption',name(code)).style.color=color;
  if(!frame){add(panel,'p','Unavailable');return}
  const vertical=id!=='tone',ev=$('shadows').checked;
  const [values,...traces]=frame[id==='tone'&&ev?'shadow':id];
  const low=vertical?0:ev?-20:0,bottom=vertical?($('high').checked ? .75 : 0):low,top=vertical?1:extent;
  const x=v=>44+264*(v-low)/(extent-low), y=v=>276-264*(v-bottom)/(top-bottom);
  const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');
  svg.setAttribute('viewBox','0 0 322 322');
  svg.setAttribute('role','img');
  svg.setAttribute('aria-label',name(code)+' '+id);
  panel.append(svg);
  function put(tag,attrs,text){
    const node=document.createElementNS(ns,tag);
    for(const [key,value] of Object.entries(attrs)) node.setAttribute(key,value);
    if(text!==undefined) node.textContent=text;
    svg.append(node);
    return node;
  }
  const clip=id+'-'+root.children.length;
  put('clipPath',{id:clip}).append(put('rect',{x:44,y:12,width:264,height:264}));
  const number=v=>Number(v.toFixed(2)).toString();
  for(let i=0;i<=4;i++){
    const a=low+(extent-low)*i/4,b=bottom+(top-bottom)*i/4;
    put('path',{d:'M44 '+y(b)+'h264M'+x(a)+' 12V276',stroke:'var(--line)',fill:'none'});
    put('text',{x:37,y:y(b)+4,'text-anchor':'end'},vertical?number(100*b)+'%':number(b));
    put('text',{x:x(a),y:294,'text-anchor':'middle'},id==='guides'?number(100*a)+'%':number(a));
  }
  if(vertical){
    for(const [i,v] of frame.levels.entries()){
      if(v<bottom) continue;
      put('path',{d:'M44 '+y(v)+'h264',stroke:i===2?color:'#93acbf',opacity:.65,
                  'stroke-dasharray':i===2?'7 4':'2 4','data-knot':i});
    }
  }else{
    put('path',{d:'M44 276L308 12',stroke:'var(--dim)','stroke-dasharray':'4 5'});
  }
  for(const [i,trace] of traces.entries()){
    const points=values.map((v,j)=>(vertical?[x(trace[j]),y(v)]:[x(v),y(trace[j])]).join(',')).join(' ');
    put('polyline',{points,fill:'none',stroke:vertical?colors[i]:color,'clip-path':'url(#'+clip+')',
                    'stroke-linecap':'round','stroke-linejoin':'round','stroke-width':2.2});
  }
  const axis=vertical?(id==='guides'?'Saturation':'Curvature'):(ev?'Input EV':'Input H–K');
  put('text',{x:176,y:315,'text-anchor':'middle'},axis);
  if(id==='curvature') add(panel,'figcaption','Sampled peak · '+fixed(Math.max(...traces.flat()),2));
  if(id==='guides') add(panel,'figcaption','Last fade · '+position(frame.levels[4]-frame.levels[3]));
}
function plots(){
  const frames=chosen().map(code=>current(code).frame).filter(Boolean);
  const peak=Math.max(0,...frames.flatMap(f=>f.curvature.slice(1).flat()));
  const limit=Math.max(100,...frames.flatMap(f=>f.tone.flat()));
  const axes={tone:$('shadows').checked?0:Math.ceil(limit/4)*4,guides:1,curvature:Math.max(5,Math.ceil(peak/5)*5)};
  for(const [id,max] of Object.entries(axes)){
    const root=$(id);
    root.replaceChildren();
    for(const [i,code] of chosen().entries()) draw(root,code,id,current(code).frame,max,colors[i]);
  }
}
function inspect(key,c,code,button){
  $('controls').querySelector('.current')?.classList.remove('current');
  button.classList.add('current');
  const box=$('info');
  box.replaceChildren();
  add(box,'strong',button.title);
  box.append(' · '+nice(c.status)+' · physical value '+fixed(c.value,6));
  if(c.problematic) box.append(' · flagged');
  if(c.blocked) box.append(' · independent movement blocked');
  if(c.old_exhausted) box.append(' · exhausted at previous boundary');
  else if(c.old_limit) box.append(' · reached the previous boundary');
  if(c.repeat) box.append(' · repeated across starts');
  add(box,'br');
  if(c.chart_missing) box.append('No measurable chart response across '+c.chart_rows+' rows. ');
  for(const [label,pair] of [['Position travel',c.travel],['Stage response',c.stage_travel],
    ['Chart response ('+c.chart_rows+' rows)',c.chart_missing?null:c.chart_travel],['Effective travel',c.effective_travel]]){
    if(pair) box.append(label+' ↓ '+position(pair[0])+' / ↑ '+position(pair[1])+'. ');
  }
  if(c.inward) box.append('An inward edit changed holdout error by '+pct(c.inward.holdout_pct)+'. ');
  const flags=models[code].rows.filter(row=>row.cells[key]?.problematic);
  if(flags.length) box.append('Flagged fits · '+flags.map(r=>r.grade+' '+r.weight).join(', ')+'.');
}
function limits(){
  const codes=chosen(),table=$('controls'),scope=$('scope').value,filter=$('filter').value;
  $('info').textContent='Select a control to inspect this fit.';
  $('columns').replaceChildren();
  for(const title of ['Control',...codes.map(name)]) add($('columns'),'th',title);
  table.replaceChildren();
  const names=new Map(),totals=new Map();
  for(const code of codes){
    const counts=new Map();
    for(const row of models[code].rows){
      for(const [k,c] of Object.entries(row.cells)){
        if(c.problematic) counts.set(k,(counts.get(k)??0)+1);
      }
    }
    totals.set(code,counts);
    for(const [k,c] of Object.entries(current(code).cells)) names.set(k,c.scope);
  }
  for(const panel of [...$('scope').options].slice(1).map(o=>o.value)){
    if(scope!=='all'&&scope!==panel) continue;
    let group;
    for(const [k,p] of names){
      if(panel!==p) continue;
      const cells=codes.map(c=>current(c).cells[k]);
      if(filter==='flagged'&&!cells.some(c=>c?.problematic)) continue;
      if(filter==='near'&&!cells.some(c=>c?.near)) continue;
      if(filter==='ever'&&!codes.some(c=>totals.get(c).has(k))) continue;
      if(!group){
        group=add(add(table,'tr'),'th',nice(panel));
        group.colSpan=4;
        group.className='group';
      }
      const row=add(table,'tr');
      row.dataset.control=k;
      add(row,'th',control(k)).scope='row';
      for(const [i,c] of cells.entries()){
        const col=add(row,'td'),code=codes[i];
        if(!c){col.textContent='—';continue}
        const b=add(col,'button'),r=current(code);
        b.title=[name(code),r.grade,r.weight,control(k)].join(' · ');
        b.className=c.status;
        b.setAttribute('aria-label',b.title+' · '+position(c.unit)+(c.problematic?' · flagged':''));
        add(b,'span',position(c.unit)+(c.problematic?' *':''));
        add(b,'span',(totals.get(code).get(k)??0)+' flags');
        b.onclick=()=>inspect(k,c,code,b);
      }
    }
  }
  if(!table.rows.length) add(add(table,'tr'),'td','No matching controls.').colSpan=4;
}
function refresh(){
  photos();
  plots();
  limits();
  for(const row of $('scores').rows) row.classList.toggle('selected',row.dataset.code===$('model').value);
}
function setup(){
  const [starts,steps]=study.budget;
  $('budget').textContent='B09 · '+starts+' starts × '+steps+' steps';
  const pick=code=>code?name(code):'none';
  $('selection').textContent='Goal of zero flagged limits across all 18 fits · raw winner '+pick(picks.raw)+
    ' · penalized winner '+pick(picks.penalized)+'. Excluded models remain available for comparison.';
  for(const code of candidates) $('model').add(new Option(code+' · '+models[code].label+' · '+penalty(models[code]),code));
  $('model').value=picks.raw??picks.penalized??candidates.find(c=>models[c].passed_fits===18&&models[c].reset)??candidates[0];
  const grades=new Set(models[reference].rows.map(r=>r.grade));
  for(const g of grades) $('grade').add(new Option(g,g));
  $('grade').value='evm2-rgc-8547-evp2-rgc-2383fix';
  for(const [a,b] of [['grade','inspectGrade'],['weight','inspectWeight']]){
    for(const o of $(a).options) $(b).add(new Option(o.text,o.value));
    $(b).value=$(a).value;
    $(a).onchange=()=>{$(b).value=$(a).value;refresh()};
    $(b).onchange=()=>{$(a).value=$(b).value;refresh()};
  }
  const panels=new Set(order.flatMap(code=>models[code].rows.flatMap(r=>Object.values(r.cells).map(c=>c.scope))));
  for(const panel of [...panels].sort()) $('scope').add(new Option(nice(panel),panel));
  for(const code of order){
    const m=models[code],row=add($('scores'),'tr'),col=add(row,'td');
    row.dataset.code=code;
    if(candidates.includes(code)){
      add(col,'button',code).onclick=()=>{$('model').value=code;refresh();$('preview').scrollIntoView()};
    }else col.textContent=name(code);
    for(const value of [m.penalty?m.penalty:'Raw',pct(m.holdout),pct(m.photo),pct(m.validation),
      m.pressure,m.near,fixed(m.headroom,2)+' EV',position(m.width),fixed(m.curvature,2),
      m.reset?m.passed_fits+'/18':'Reset failed',decision(code)]) add(row,'td',value);
  }
  $('model').onchange=refresh;
  $('high').onchange=$('shadows').onchange=plots;
  $('scope').onchange=$('filter').onchange=limits;
  refresh();
  $('workbench').hidden=false;
}
function fail(){
  $('failure').textContent='The comparison could not be displayed. Rebuild the offline report.';
  $('failure').hidden=false;
  $('workbench').hidden=true;
}
window.addEventListener('error',fail);
try{setup()}catch(error){fail();throw error}
