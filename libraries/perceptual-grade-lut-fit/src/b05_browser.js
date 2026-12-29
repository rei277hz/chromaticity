// The saved guide endpoints include the fitted global saturation adjustments.
// Interpolate each ramp independently, so a collapsed neutral band is well defined.
'use strict';
const $=id=>document.getElementById(id);
const study=JSON.parse($('study').textContent),models=study.models;
const original='B04-T12-G2-R0';
const fit=code=>study.targets[$('grade').value][code][$('weights').value];
const fmt=(x,n=3)=>Number.isFinite(x)?x.toFixed(n):'—';
const pct=x=>fmt(100*x,2)+'%';
const clamp=x=>Math.max(0,Math.min(1,x));

function polynomial(g,t) {
  // Area, first derivative, second derivative on the rising half.
  if (g===8) return [t**4*(5+t*(-6+2*t)),2*t**3*(10+t*(-15+6*t)),60*t*t*(1-t)**2];
  if (g===9) return [t**3*(10/3+t*(-5+t*(4-4*t/3))),
                     t*t*(10+t*(-20+t*(20-8*t))),2.5*(1-(2*t-1)**4)];
  return [t**3*(2-t),2*t*t*(3-2*t),12*t*(1-t)];
}

function contour(code,which) {
  const d=models[code].design,k=d.saturation;
  const standard=$('mode').value!=='fitted';
  const zero=which===1&&code===original&&!standard&&$('neutral').checked;
  const guides=zero?fit(code).neutral_guides:fit(code).guides;
  const tint=which?'var(--b)':'var(--a)';
  const bands=[.25,.5,.75].map((u,i)=>{
    if (standard) {
      const change=.9*u*(1-u);
      return [u+change,u,u+($('mode').value==='opposed'?-change:change)];
    }
    return [k[0],k[2],k.at(-1)].map(v=>{
      const pos=guides.v.indexOf(v);
      if (pos<0) throw Error('Missing saturation landmark in '+code);
      return guides.x[i][pos];
    });
  });
  function at(v,i) {
    const [lo,mid,hi]=bands[i];
    if (v<=k[0]) return {x:lo,bend:0};
    if (v>=k.at(-1)) return {x:hi,bend:0};
    if (v>=k[2]&&v<=k.at(-3)) return {x:mid,bend:0};
    const lower=v<k[2];
    const [a,b,c]=lower?k:k.slice(-3);
    const rate=(lower?mid-lo:hi-mid)/(c-a);
    const width=v<b?b-a:b-c;
    const [value,slope,second]=polynomial(d.geometry,(v-(v<b?a:c))/width);
    const endpoint=lower?(v<b?lo:mid):(v<b?mid:hi);
    return {x:endpoint+rate*width*value,bend:rate*second/(width*Math.hypot(1,rate*slope)**3)};
  }
  const grid=[0,...k,1];
  const i=Number($('guide').value);
  const samples=[],peak={v:0,value:0};
  for (let j=1;j<grid.length;j++) {
    const l=grid[j-1],r=grid[j];
    if (l===r) continue;
    for (let n=0;n<96;n++) samples.push(l+(r-l)*n/96);
    // Each active half has one maximum of |curvature|. Search in that
    // half to keep the marker at the peak even on a narrow shoulder.
    let a=l,b=r;
    for (let n=0;n<48;n++) {
      const x=a+(b-a)/3,y=b-(b-a)/3;
      if (Math.abs(at(x,i).bend)<Math.abs(at(y,i).bend)) a=x;
      else b=y;
    }
    const v=(a+b)/2,value=Math.abs(at(v,i).bend);
    if (value>peak.value) Object.assign(peak,{v,value});
  }
  samples.push(1,peak.v);
  samples.sort((a,b)=>a-b);
  return {code,k,at,peak,tint,samples,zero};
}

function node(root,tag,props,text) {
  const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for (const [key,val] of Object.entries(props)) el.setAttribute(key,val);
  if (text!==undefined) el.textContent=text;
  root.append(el);
  return el;
}

const edge=46,topEdge=15,side=416,bottom=topEdge+side;
const Y=v=>bottom-v*side;

function plot(id,rows) {
  const signed=id==='curvature',svg=$(id);
  const limit=Math.max(1,...rows.map(c=>Math.ceil(c.peak.value*1.06)));
  const X=x=>edge+side*(signed ? .5+.5*x/limit : x);
  svg.setAttribute('viewBox','0 0 486 480');
  svg.replaceChildren();
  const label=(x,y,text,align='middle')=>node(svg,'text',{x,y,'text-anchor':align},text);
  const line=(d,stroke='var(--grid)',props={})=>node(svg,'path',{d,stroke,fill:'none',...props});
  const [first]=rows;
  if (first.k.length===6) {
    const end=Y(first.k[2]),start=Y(first.k[3]);
    node(svg,'rect',{x:edge,y:start,width:side,height:end-start,fill:first.tint,opacity:.1});
  }
  for (let j=0;j<=4;j++) {
    const f=j/4,x=edge+side*f;
    line('M'+x+' '+topEdge+'V'+bottom+'M'+edge+' '+Y(f)+'h'+side);
    label(x,bottom+17,signed?(2*f-1)*limit:100*f+'%');
    label(edge-7,Y(f)+4,100*f+'%','end');
  }
  label(edge+side/2,bottom+39,signed?'Signed curvature κ':'Saturation');
  if (signed) line('M'+X(0)+' '+topEdge+'V'+bottom,'#8394a0');
  for (const h of new Set(first.k)) {
    line('M'+edge+' '+Y(h)+'h'+side,first.tint,{'stroke-dasharray':'3 5',opacity:.38});
  }
  const selected=Number($('guide').value);
  for (const i of signed?[selected]:[0,1,2].filter(j=>j!==selected).concat(selected)) {
    for (const [j,c] of rows.entries()) {
      const points=c.samples.map(v=>{
        const p=c.at(v,i);
        return X(signed?p.bend:p.x).toFixed(4)+','+Y(v).toFixed(4);
      }).join(' ');
      if (/NaN|Infinity/.test(points)) throw Error('Invalid contour for '+c.code);
      node(svg,'polyline',{points,fill:'none',stroke:c.tint,'stroke-width':i===selected?2.7:1.4,
        'stroke-linejoin':'round','stroke-dasharray':j?'6 4':'none',opacity:i===selected?1:.36});
    }
  }
  for (const c of rows) {
    if (!c.peak.value) continue;
    const v=c.peak.v,p=c.at(v,selected);
    const dot=node(svg,'circle',{cx:X(signed?p.bend:p.x),cy:Y(v),r:4.8,fill:c.tint,stroke:'var(--field)','stroke-width':2});
    node(dot,'title',{},c.code+' · '+fmt(c.peak.value)+' at '+pct(v));
  }
  return line('','var(--text)',{'stroke-dasharray':'1 3',opacity:.8});
}

function table(id,head,rows) {
  const result=document.createElement('table');
  for (const [i,items] of [head,...rows].entries()) {
    const tr=result.insertRow();
    for (const value of items) {
      const td=document.createElement(i?'td':'th');
      td.textContent=value??'—';
      tr.append(td);
    }
  }
  $(id).replaceChildren(result);
}

function details(rows) {
  const codes=rows.map(c=>c.code);
  const levels=codes.map(c=>models[c].landmarks);
  const keys=new Set(levels.flatMap(row=>Object.keys(row)));
  table('landmarks',['Landmark',...codes.flatMap(c=>[c,'Neutral nits'])],
    Array.from(keys,key=>[key.replaceAll('_',' '),...levels.flatMap(row=>[row[key]?.value,row[key]?.nits])]));
  table('grades',['Saved fit','Training','Holdout','Validation','Tone inflections','Flat span','Checks'],
    [...new Set([...codes,study.reference])].map(c=>[c,...fit(c).errors.map(v=>fmt(v,6)),
      fit(c).inflections?.join(' / '),fit(c).span?.map(pct).join(' – '),fit(c).passed?'Pass':'Fail']));
  table('metrics',['Shown contour','Shadow 1','Shadow 2','Band','High 1','High 2','Peak |κ|','At lightness'],
    rows.map(({code,k,peak,zero})=>[code+(zero?' · middle zeroed':''),pct(k[1]-k[0]),pct(k[2]-k[1]),
      k.length===6?pct(k[3]-k[2]):'—',pct(k.at(-2)-k.at(-3)),pct(k.at(-1)-k.at(-2)),
      fmt(peak.value),peak.value?pct(peak.v):'—']));
  const excluded=codes.filter(c=>!study.references.includes(c)&&!models[c].eligible);
  $('note').textContent=($('mode').value==='fitted'
    ?(rows[1].zero?'Resetting only R0’s middle adjustment changes this grade’s holdout error from '+
      fmt(fit(original).errors[1],5)+' to '+fmt(fit(original).neutral_holdout,5)+'. The table shows saved fits.':
      'The curves use this grade’s fitted global and regional adjustments.')
    :'Standard controls reset both global adjustments and set any middle adjustment to zero. Scores use the saved fits.')
    +(excluded.length?' Excluded from ranking due to failed checks · '+excluded.join(', '):'');
  for (const button of document.querySelectorAll('#ranking button')) {
    button.closest('tr').classList.toggle('selected',button.dataset.model===codes[0]);
  }
}

function update() {
  const rows=[contour($('model').value,0),contour($('compare').value,1)];
  $('neutralLabel').hidden=rows[1].code!==original||$('mode').value!=='fitted';
  $('first').textContent=rows[0].code;
  $('second').textContent=rows[1].code+(rows[1].zero?' · middle zeroed':'');
  const cursors=['appearance','curvature'].map(id=>plot(id,rows));
  function inspect() {
    const v=$('height').valueAsNumber;
    for (const path of cursors) path.setAttribute('d','M'+edge+' '+Y(v)+'h'+side);
    $('readout').textContent=pct(v);
    for (const c of rows) {
      const p=c.at(v,Number($('guide').value));
      const span=document.createElement('span');
      span.style.color=c.tint;
      span.textContent=pct(p.x)+' saturation · κ '+fmt(p.bend);
      $('readout').append(span);
    }
  }
  $('height').oninput=inspect;
  inspect();
  details(rows);
}

function gradeName(name) {
  if (name==='ev0-2383fix') return 'Direct 2383';
  const stock=name.includes('5219')?'Kodak 5219':'Fuji 8547';
  const ev=name.split('-')[0].slice(2).replace('m','−');
  return name.endsWith('2383fix')?stock+' + 2383 · EV '+ev:stock+' · open XYZ';
}

function init() {
  const candidates=study.ranking.filter(c=>c in models);
  for (const id of ['model','compare']) {
    for (const c of candidates) $(id).add(new Option(c,c));
  }
  $('model').value=study.best??candidates[0];
  $('compare').value=original;
  for (const name of Object.keys(study.targets)) $('grade').add(new Option(gradeName(name),name));
  for (const id of ['model','compare','grade','weights','mode','neutral','guide']) $(id).onchange=update;
  $('isolate').onclick=()=>{
    $('model').value=$('compare').value=original;
    $('mode').value='fitted';
    $('neutral').checked=true;
    update();
  };
  for (const button of document.querySelectorAll('[data-model]')) {
    button.onclick=()=>{
      $('model').value=button.dataset.model;
      $('neutral').checked=false;
      update();
      $('workbench').scrollIntoView();
    };
  }
  for (const svg of [$('appearance'),$('curvature')]) {
    svg.onpointermove=svg.onpointerdown=e=>{
      const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
      $('height').value=clamp((bottom-p.y)/side);
      $('height').oninput();
    };
  }
  update();
  $('workbench').hidden=false;
}
window.addEventListener('error',e=>{
  $('workbench').hidden=true;
  $('failure').textContent='Could not draw the comparison. '+e.message;
  $('failure').hidden=false;
});
init();
