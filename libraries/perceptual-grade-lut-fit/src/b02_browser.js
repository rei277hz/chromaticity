// B02's analytic kernel, in the same physical units as the FP64 replay.
'use strict';
const $ = id => document.getElementById(id);
const clamp = (v, lo=0, hi=1) => Math.min(hi, Math.max(lo,v));
const lerp = (a,b,t) => a+t*(b-a);
const end = a => a[a.length-1];
const fl = (() => {
  const k = (1 + .5*203)**-4;
  return .2*k*101.5 + .1*(1-k)**2*101.5**(1/3);
})();
const gamma = .525*(1.48+Math.sqrt(.1));
const white = fl**.42/(27.13+fl**.42);
const neutral = nits => {
  const p=(fl*nits/203)**.42;
  return 100*(p/(27.13+p)/white)**gamma;
};
function nits(j) {
  const r=white*(j/100)**(1/gamma);
  return 203/fl * (27.13*r/(1-r))**(1/.42);
}
const sources=['input_shadows_nits','input_midtones_nits','input_highlights_nits'];
const anchors=[1,2,4];
const slopes=['shadow_contrast','midtone_contrast','white_contrast'];
const bends=['lower_bend','upper_bend'];
const colors=[[],['contrast_color'],['brightness_color'],['midtone_color'],['color_balance'],
              ['shadow_color','highlight_color'],['shadow_color','midtone_color','highlight_color']];
const toneLabels=['','Rational · shared tangent','Rational · shadow slope','Rational · two slopes',
                  'Rational · three slopes','Integrated · two slopes','Integrated · three slopes',
                  'Bézier · two slopes','Integrated · two bends'];
const colorLabels=['Off','Follow contrast','Follow brightness','Midtone color','Color balance',
                   'Shadows and highlights','Three color bands'];

function toneModel(design,s) {
  const f=design.family, loc=design.locations;
  const x=[0,neutral(s[sources[0]]),neutral(s[sources[1]]),100,neutral(s[sources[2]])];
  if (f===1) x[2]=Math.max(x[2],x[1]+.1);
  const y=[0,loc[0],loc[1],100,loc[7]];
  const source=x.slice(),target=y.slice();
  if (f===8) {
    for (const [i,name] of [[4,bends[1]],[2,bends[0]]]) {
      x.splice(i,0,(x[i-1]+x[i])/2);
      y.splice(i,0,lerp(y[i-1],y[i],1/(1+2**(-s[name]))));
    }
  }
  const rate=x.slice(1).map((v,i)=>(y[i+1]-y[i])/(v-x[i]));
  const m=rate.slice(1).map((b,i)=>{
    const a=rate[i];
    let stops=0;
    if (!i) stops=s.shadow_contrast;
    if (f===1) stops+=s.tone_tangent_stops*Math.abs((a-b)/(a+b));
    if (i===1 && f>=3 && f<=7) stops=s.midtone_contrast;
    if (i===2 && (f===4 || f===6)) stops=s.white_contrast;
    return 2*a*b/(a+b)*2**stops;
  });
  m.unshift(rate[0]);
  m.push(end(rate));
  const bezier=(t,a,b)=>t*(t*(3-2*t)+3*(1-t)*(a*(1-t)-b*t));
  const speed=(t,a,b)=>3*(a*(1-t)**2+2*(1-a-b)*t*(1-t)+b*t*t);
  const primitive=t=>t<1?t+t**3*(.5*t-1):.5;
  const shoulder=t=>t<1?1-t*t*(3-2*t):0;

  function at(h) {
    let i=0;
    while (i+1<x.length && h>=x[i+1]) i++;
    if (i===x.length-1) return [end(y)+(h-end(x))*end(rate),end(rate)];
    const dx=x[i+1]-x[i],r=rate[i],L=m[i],R=m[i+1],t=(h-x[i])/dx;
    if (f<=4) {
      const cross=t*(1-t),den=r+(L+R-2*r)*cross;
      const slope=r*r*(R*t*t+2*r*cross+L*(1-t)**2)/(den*den);
      return [y[i]+dx*r*(r*t*t+L*cross)/den,slope];
    }
    const a=.5*r/(r+L),b=.5*r/(r+R);
    if (f===7) {
      let u=t;
      for (let j=0;j<8;j++) u=clamp(u+(t-bezier(u,a,b))/speed(u,a,b));
      const p=a*L/r,q=b*R/r;
      return [y[i]+dx*r*bezier(u,p,q),r*speed(u,p,q)/speed(u,a,b)];
    }
    const c=(r-.5*(a*L+b*R))/(1-.5*(a+b));
    const value=c*t+(L-c)*a*primitive(t/a)+(R-c)*b*(.5-primitive((1-t)/b));
    const slope=c+(L-c)*shoulder(t/a)+(R-c)*shoulder((1-t)/b);
    return [y[i]+dx*value,slope];
  }
  return {x,y,m,source,target,at};
}

function position(h,peak) {
  const shoulder=t=>.5*(t+Math.hypot(t-1,.15)-Math.hypot(1,.15));
  const derivative=t=>.5*(1+(t-1)/Math.hypot(t-1,.15));
  const t=h/100,p=peak/100,g=shoulder(1),m=(1-.8*p)/(shoulder(p)-p*g);
  const left=.8-m*g,minimum=left+Math.min(m*derivative(0),m*derivative(p));
  return t/p+.99/Math.max(.99,1-p*minimum)*(left*t+m*shoulder(t)-t/p);
}

const axisScale=34.09902169100728/75;
const raw=q=>axisScale*q/Math.sqrt((1-q)*(1+q));
const compress=r=>r/Math.hypot(r,axisScale);
function saturate(r,s,pivot,inverse=false) {
  const a=inverse?1/s.saturation_contrast:s.saturation_contrast,p=raw(pivot);
  const gain=2**s.saturation_stops;
  if (inverse) r/=gain;
  const ratio=Math.min(r,p)/Math.max(r,p);
  const blend=a*(1-ratio)+ratio;
  return r*(r<p?1/blend:blend)*(inverse?1:gain);
}

function colorModel(design,s,tone) {
  const law=design.color,keys=colors[law],pivot=design.locations[10];
  const levels=tone.target.map(y=>position(y,end(tone.target)));
  // Linear weights in the actual slider values also give exact drag inverses.
  const vectors=[[],[],[]];
  for (let i=0;i<3;i++) {
    const k=anchors[i],x=tone.source[k],y=tone.target[k];
    if (law===1) {
      const e=x*tone.at(x)[1]/y;
      vectors[i]=[(e*e-1)/(e*e+1)];
    } else if (law===2) vectors[i]=[(y-x)/(y+x)];
    else if (law===3) vectors[i]=[+(i===1)];
    else if (law===4) vectors[i]=[i-1];
    else if (law===5) vectors[i]=[+(i===0),+(i===2)];
    else if (law===6) vectors[i]=[+(i===0),+(i===1),+(i===2)];
  }
  const ramp=(a,b,c,v)=>v<b?Math.max(v-a,0)**2/((b-a)*(c-a)):1-Math.max(c-v,0)**2/((c-b)*(c-a));
  function weights(v) {
    const l=ramp(...levels.slice(0,3),v),u=ramp(...levels.slice(2),v);
    return keys.map((_,i)=>(1-l)*vectors[0][i]+(l-u)*vectors[1][i]+u*vectors[2][i]);
  }
  const amount=v=>weights(v).reduce((d,w,i)=>d+w*s[keys[i]],0);
  const start=[.25,.5,.75].map(q=>compress(saturate(raw(q),s,pivot)));
  const guide=(i,v)=>start[i]+amount(v)*start[i]*(1-start[i]);
  return {levels,keys,start,weights,amount,guide};
}

function makeModel(design,s) {
  const tone=toneModel(design,s);
  return {design,s,tone,color:colorModel(design,s,tone)};
}

// A real positive sample at the entrance to Tone. Stop before Compression.
function probeOutput(model,h,q,angle,order) {
  const {s,design,tone,color}=model,loc=design.locations;
  const ray=(p,level)=>{
    const [j,a,b]=p,k=66*Math.hypot(a,b);
    const scale=level===0?0:2*level*level/(Math.hypot(k,2*j*level)+k);
    return p.map(v=>v*scale);
  };
  const adjust=(point,early)=>{
    const [j,a,b]=point,c=Math.hypot(a,b),y=Math.sqrt(j*j+66*c),r=c/j;
    if (!c) return point;
    const u=compress(early?saturate(r,s,loc[10]):r);
    const d=color.amount(position(Math.min(y,loc[7]),loc[7]));
    const mapped=raw(u+d*u*(1-u));
    const gain=(early?saturate(mapped,s,loc[10],true):mapped)/r;
    return ray([j,a*gain,b*gain],y);
  };
  const opponent=([a,b],undo)=>{
    const t=Math.atan2(b,a),c=Math.cos,n=Math.sin;
    const e=1-.0582*c(t)-.0258*c(2*t)-.1347*c(3*t)+.0289*c(4*t)
             -.1475*n(t)-.0308*n(2*t)+.0385*n(3*t)+.0096*n(4*t);
    const scale=1204/(3.05*400*white)*e;
    return [a,b].map(v=>undo?v/scale:v*scale);
  };
  let p=ray([1,raw(q)*Math.cos(angle),raw(q)*Math.sin(angle)],tone.at(h)[0]);
  if (order==='early') p=adjust(p,true);
  const u=clamp(p[0]/loc[6]);
  const j=p[0]+s.merged_black_level*(1-u)**2/(1-u*s.merged_black_level/loc[6]);
  const levels=[0,...loc.slice(2,5),100,loc[8]];
  const shifted=opponent(p.slice(1),true);
  let prev=[0,0];
  ['shadows','low_midtones','midtones','white','highlights'].forEach((name,i)=>{
    const next=opponent(['a','b'].map(axis=>s['toning_'+name+'_'+axis]),true);
    let t=Math.max((j-levels[i])/(levels[i+1]-levels[i]),0);
    if (i<4) t=Math.min(t,1);
    if (i===0) t=t*t*(3-2*t);
    for (let k=0;k<2;k++) shifted[k]+=t*(next[k]-prev[k]);
    prev=next;
  });
  const [a,b]=opponent(shifted,false),r=Math.hypot(a,b)/j;
  const gain=r?saturate(r,s,loc[10])/r:1;
  p=[j,a*gain,b*gain];
  return order==='late'?adjust(p,false):p;
}

// Report state. Only the working copy of a candidate's settings changes.
const study=JSON.parse($('study').textContent);
const codes=Array.from(new Set([...study.ranking,...Object.keys(study.models)]));
const references=['A02','B01'].map(name=>codes.find(code=>study.models[code].tone===name));
const candidates=codes.filter(k=>study.models[k].design.family);
const live='var(--live)', ghost='var(--ghost)', refColor=['var(--a02)','var(--b01)'];
const labels={
  input_shadows_nits:'Shadows', input_midtones_nits:'Midtones', input_highlights_nits:'Highlights',
  shadow_contrast:'Shadow slope', midtone_contrast:'Midtone slope', white_contrast:'White slope',
  tone_tangent_stops:'Global tangent', lower_bend:'Lower bend', upper_bend:'Upper bend',
  contrast_color:'Contrast link', brightness_color:'Brightness link', midtone_color:'Midtone color',
  color_balance:'Color balance', shadow_color:'Shadow color', highlight_color:'Highlight color',
  saturation_stops:'Saturation', saturation_contrast:'Saturation contrast'
};
const guidance=[
  'No color adjustment. The guides show Saturation Contrast and Saturation alone.',
  'Positive strength adds color in bands where Tone expands local contrast and removes it where Tone compresses contrast. Neutral Tone has no effect.',
  'Positive strength adds color where Tone brightens a band and removes it where Tone darkens the band. Neutral Tone has no effect.',
  'Adjust the middle of the range while keeping both ends fixed.',
  'Positive balance adds saturation to highlights and reduces it in shadows. Negative balance favors shadows. Midtones stay fixed.',
  'Adjust the two ends independently. Midtones stay fixed.',
  'Adjust shadows, midtones and highlights independently.'
];
let original, design, settings, stage, model, controls, extent, drag;
const fitFor=code=>study.targets[$('grade').value].orders[code][$('weights').value];
const number=(n,d=3)=>Number.isFinite(n)?Number(n.toFixed(d)).toString():'—';
const pct=n=>Number.isFinite(n)?(n>0?'+':'')+n.toFixed(2)+'%':'—';
const delta=(x,y)=>pct(100*(x/y-1));
const error=(fit,part,w)=>fit[part][w].loss;
function gradeName(name) {
  const stock=name.includes('5219')?'Kodak 5219':'Fuji 8547';
  if (name==='ev0-2383fix') return 'Direct 2383';
  if (/8547$|5219$/.test(name)) return stock+' · open XYZ';
  return stock+' + 2383 · EV '+name.split('-')[0].slice(2).replace('m','−');
}
function bounds(key,s) {
  const gap=.1;
  if (key===sources[0]) return [.01,Math.min(50,nits(neutral(s[sources[1]])-gap))];
  if (key===sources[1]) return [Math.max(.1,nits(neutral(s[sources[0]])+gap)),202.4];
  if (key===sources[2]) return [203.6,10000];
  if (key==='tone_tangent_stops') return [-4,4];
  if (key==='saturation_contrast') return [.1,4];
  if (key==='saturation_stops'||(key===slopes[0]&&design.family===1)) return [-2,2];
  if (colors[design.color].includes(key)) return [-.9,.9];
  return [-3,3];
}
function resetValue(key) {
  const i=sources.indexOf(key);
  if (i>=0) return nits(design.locations[[0,1,7][i]]);
  return key==='saturation_contrast'?1:0;
}
function resetOne(key,s) {
  s[key]=clamp(resetValue(key),...bounds(key,s));
}
function refreshControls() {
  for (const key of controls) {
    const input=$(key),unit=sources.includes(key)?Math.log2:v=>v;
    const [lo,hi]=bounds(key,settings).map(unit);
    input.min=lo;input.max=hi;input.value=unit(settings[key]);
    const display=number(settings[key],sources.includes(key)?4:3);
    $(key+'Value').textContent=display;
    input.setAttribute('aria-valuetext',display+(sources.includes(key)?' nits':''));
    input.parentElement.classList.toggle('active',$('isolate').checked&&key===$('control').value);
  }
  const edited=controls.some(k=>settings[k]!==original[k])||stage!==design.stage;
  $('state').textContent=edited?'Edited · scores frozen':'Fitted controls';
  $('state').classList.toggle('edited',edited);
  $('restore').disabled=!edited;
}
function change(key,value) {
  settings[key]=clamp(value,...bounds(key,settings));
  $('control').value=key;
  update();
}
function addSlider(key,target) {
  const div=document.createElement('div');
  div.className='control';
  const header=document.createElement('div'),label=document.createElement('label'),reset=document.createElement('button');
  label.htmlFor=key;label.textContent=labels[key];
  reset.textContent='↺';
  reset.setAttribute('aria-label','Reset '+labels[key]);
  reset.title=reset.getAttribute('aria-label');
  reset.onclick=()=>change(key,resetValue(key));
  const value=document.createElement('output');
  value.id=key+'Value';value.setAttribute('for',key);
  const right=document.createElement('div');
  right.append(value,reset);
  const input=document.createElement('input');
  input.type='range';input.id=key;input.step='any';
  input.oninput=()=>change(key,sources.includes(key)?2**Number(input.value):Number(input.value));
  input.ondblclick=reset.onclick;
  header.append(label,right);
  div.append(header,input);
  $(target).append(div);
  $('control').add(new Option(labels[key],key));
}
function setFit() {
  drag=null;
  guideHint();
  const code=$('model').value,fit=fitFor(code),previous=$('control').value;
  design=study.models[code].design;
  $('guideHint').hidden=!design.color;
  original=fit.settings;
  settings={...original};
  stage=design.stage;
  $('order').value=stage;
  $('order').disabled=!design.color;
  $('order').querySelector('[value=none]').disabled=!!design.color;
  $('toneNote').textContent='T'+design.family+' · '+toneLabels[design.family]+
    (design.family<=4?' · Analytic inverse':' · Numerical inverse');
  $('colorNote').textContent='C'+design.color+' · '+colorLabels[design.color];
  const row=study.models[code];
  $('excluded').hidden=row.eligible;
  if (!row.eligible) {
    const failures=row.failures.map(r=>gradeName(r.grade)+' / '+r.training+' · '+r.stages.join(', ').replaceAll('_',' '));
    if (!row.reset.passed) failures.unshift('Neutral reset');
    $('excluded').textContent='Excluded from the recommendation. Failed checks on '+failures.join(' and ')+'.';
  }
  $('toneControls').replaceChildren();
  $('colorControls').replaceChildren();
  $('control').replaceChildren();
  const toneKeys=[...sources,...slopes,...bends,'tone_tangent_stops'].filter(k=>k in original);
  const colorKeys=[...colors[design.color],'saturation_stops','saturation_contrast'];
  controls=[...toneKeys,...colorKeys];
  for (const k of toneKeys) addSlider(k,'toneControls');
  for (const k of colorKeys) addSlider(k,'colorControls');
  if (controls.includes(previous)) $('control').value=previous;
  const p=document.createElement('p');
  p.textContent=guidance[design.color];
  $('colorControls').append(p);
  const peaks=[...references,code].flatMap(k=>{
    const c=fitFor(k).curves;
    return [end(c.target),end(c.source)];
  });
  extent=Math.ceil(Math.max(...peaks)/25)*25;
  for (const button of document.querySelectorAll('[data-model]')) {
    button.closest('tr').classList.toggle('selected',button.dataset.model===code);
  }
  scoreTables(code);
  update();
}

function table(id,head,rows) {
  const root=document.createElement('table');
  for (const [i,row] of [head,...rows].entries()) {
    const tr=root.insertRow();
    for (const v of row) {
      const cell=document.createElement(i?'td':'th');
      cell.textContent=v;tr.append(cell);
    }
  }
  $(id).replaceChildren(root);
}
function scoreTables(code) {
  const order=[...references,code],w=$('weights').value;
  const splits=['fit','holdout','validation'];
  $('fitNote').textContent=gradeName($('grade').value)+' · '+w+
    ' weighting. Scores use each model’s original fitted settings. Editing the curves only updates the previews.';
  table('comparison',['Model','Training ΔE²','Holdout ΔE²','Validation ΔE²','Validation vs A02','At limit','Checks'],
    order.map(k=>{
      const fit=fitFor(k);
      return [k,...splits.map(part=>number(error(fit,part,w),6)),
        delta(error(fit,'validation',w),error(fitFor(references[0]),'validation',w)),
        fit.hits.length,fit.passed?'Pass':'Fail'];
    }));
  table('positions',['Landmark',...order,'Candidate nits','Candidate EV'],
    Object.keys(study.models[code].landmarks).map(name=>{
      const items=order.map(k=>study.models[k].landmarks[name]);
      const line=[name.replaceAll('_',' '),...items.map(i=>i.value),end(items).nits??'—',end(items).ev??'—'];
      return line;
    }));
  table('grades',['Grade','Weights','Training ΔE²','Holdout ΔE²','Validation ΔE²','Holdout vs A02',
                  'Validation vs A02','Checks','At limit'],
    Object.entries(study.targets).flatMap(([name,t])=>['photo','uniform'].map(weight=>{
      const fit=t.orders[code][weight],base=t.orders[references[0]][weight];
      return [gradeName(name),weight,...splits.map(part=>number(error(fit,part,weight),6)),
        ...splits.slice(1).map(part=>delta(error(fit,part,weight),error(base,part,weight))),
        fit.passed?'Pass':'Fail',fit.hits.join(', ')||'—'];
    })));
  table('behavior',['Control','Direction ↑','Consistency ↑','Leakage ↓','Overlap ↓','Reversals','At limit','Active','Tone → color (pp)'],
    Object.entries(fitFor(code).diagnostics.controls).map(([name,m])=>[
      labels[name]||name.replaceAll('_',' '),number(m.directness),number(m.consistency),number(m.leakage),
      number(m.overlap),m.reversals,m.at_bound?'Yes':'No',m.dead?'No':'Yes',number(m.guide_shift_pp)]));
  table('profiles',['Model','Quadratic guides','Max residual','Max slope jump','Max overshoot','Max reversal'],
    order.map(k=>{
      const p=fitFor(k).profile;
      return [k,p.passed?'Pass':'Fail',...[p.max_residual,p.max_slope_jump,p.max_overshoot,p.max_reversal]
        .map(v=>v?.toExponential(3)??'—')];
    }));
  table('checks',['Model','Stage','Result','Inverse','Samples','Failed samples','Max error','Tolerance'],
    order.flatMap(k=>Object.entries(fitFor(k).screens).map(([name,m])=>
      [k,name.replaceAll('_',' '),m.passed?'Pass':'Fail',
       m.iterative_inverse===undefined?'—':m.iterative_inverse?'Numerical':'Analytic',m.tested??'—',m.failures??'—',
       m.max_error?.toExponential(4)??'—',m.tolerance?.toExponential(2)??'—'])));
}
function showPlacements() {
  const rows=[];
  for (const [color,label] of colorLabels.entries()) {
    for (const stage of color?['early','late']:['none']) {
      const values=toneLabels.slice(1).map((_,i)=>{
        const key='B02-T'+(i+1)+'-C'+color+'-'+stage;
        const ratio=study.placements[key];
        return ratio?pct(100*(ratio-1))+(candidates.includes(key)?' ★':''):'';
      });
      rows.push(['C'+color+' · '+label,stage,...values]);
    }
  }
  table('placements',['Color','Stage',...toneLabels.slice(1).map((_,i)=>'T'+(i+1))],rows);
}

const make=(parent,tag,attrs={},text)=>{
  const node=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
  if (text!==undefined) node.textContent=text;
  parent.append(node);
  return node;
};
function chart(id,xmax,ymin,ymax,xLabel,yLabel='',small=false) {
  const svg=$(id),size=380,height=small?146:size,left=42,top=16,bottom=top+height;
  svg.setAttribute('viewBox','0 0 440 '+(bottom+45));
  svg.replaceChildren();
  const X=x=>left+size*x/xmax,Y=y=>bottom-height*(y-ymin)/(ymax-ymin);
  const path=(d,stroke,width=1,more={})=>make(svg,'path',{d,stroke,'stroke-width':width,fill:'none',...more});
  const label=(x,y,text,anchor='middle')=>make(svg,'text',{x,y,'text-anchor':anchor},text);
  for (let i=0;i<=4;i++) {
    const x=xmax*i/4,y=lerp(ymin,ymax,i/4);
    path('M'+X(x)+' '+top+'V'+bottom+'M'+left+' '+Y(y)+'h'+size,'#2c363e');
    label(X(x),bottom+18,number(x,2));
    label(left-6,Y(y)+4,number(y,2),'end');
  }
  label(left+size/2,bottom+37,xLabel);
  if (yLabel) label(left+3,top-3,yLabel,'start');
  const clip='clip-'+id;
  make(make(svg,'clipPath',{id:clip}),'rect',{x:left,y:top,width:size,height});
  const plot=make(svg,'g',{'clip-path':'url(#'+clip+')'});
  function line(xs,ys,color,options={}) {
    const points=xs.map((x,i)=>X(x).toFixed(3)+','+Y(ys[i]).toFixed(3));
    if (points.some(v=>/Infinity|NaN/.test(v))) throw Error('Nonfinite '+id+' preview');
    make(plot,'polyline',{points:points.join(' '),stroke:color,'stroke-width':color===live?2.6:1.7,
                         fill:'none','stroke-linejoin':'round',...options});
  }
  return {svg,plot,X,Y,path,label,line,size,left,top,bottom};
}

function sampled(m,limit,tint) {
  const tone=m.tone,x=[],y=[],slope=[],elasticity=[];
  for (let i=0;i<tone.x.length-1;i++) {
    for (let k=0;k<72;k++) x.push(lerp(tone.x[i],tone.x[i+1],.5-.5*Math.cos(k*Math.PI/72)));
  }
  x.push(end(tone.x));
  if (limit>end(x)) x.push(limit);
  for (const h of x) {
    const [f,d]=tone.at(h);
    y.push(f);slope.push(d);elasticity.push(h>0?h*d/f:1);
  }
  const levels=m.color.levels;
  const v=levels.slice(1).flatMap((stop,i)=>Array.from({length:32},(_,k)=>lerp(levels[i],stop,k/32)));
  v.push(1);
  const guides={v,x:m.color.start.map((_,i)=>v.map(t=>m.color.guide(i,t)))};
  return {input:x,output:y,slope,elasticity,guides,tint,m,center:m.color.start[1]};
}
function visibleSeries(limit) {
  const list=[];
  for (const [i,code] of references.entries()) {
    if (!$(i===0?'showA':'showB').checked) continue;
    const ref=fitFor(code),pivot=study.models[code].design.locations[10];
    list.push({...ref.curves,tint:refColor[i],center:compress(saturate(raw(.5),ref.settings,pivot))});
  }
  if ($('isolate').checked) {
    const isolated={...settings};
    resetOne($('control').value,isolated);
    list.push(sampled(makeModel(design,isolated),limit,ghost));
  }
  list.push(sampled(model,limit,live));
  return list;
}
const lineStyle=tint=>tint===ghost?{'stroke-dasharray':'5 4'}:{};
function plotTone(list,limit) {
  const c=chart('tone',limit,0,limit,'Input brightness','Output');
  const {svg,X,Y,path}=c;
  c.line([0,limit],[0,limit],'#455361',{'stroke-dasharray':'4 5'});
  for (const r of list) c.line(r.input,r.output,r.tint,lineStyle(r.tint));
  const t=model.tone;
  // A slope handle can coincide with a bend when the range is wide. Keep it
  // on the tangent, choosing its length around the other interactive points.
  const occupied=t.x.map((x,i)=>[X(x),Y(t.y[i])]);
  function slopeOffset(x,y,slope) {
    let result,clearance=-Infinity;
    for (const length of [30,18,43,57,-30,-18,-43]) {
      const dx=length/Math.hypot(1,slope),dy=-slope*dx;
      const px=x+dx,py=y+dy;
      const distance=Math.min(px-c.left,c.left+c.size-px,py-c.top,c.bottom-py,
        ...occupied.map(([a,b])=>Math.hypot(px-a,py-b)));
      if (distance>clearance) {
        result=[dx,dy];
        clearance=distance;
      }
      if (clearance>=16) break;
    }
    occupied.push([x+result[0],y+result[1]]);
    return result;
  }
  function handle(key,x,y,kind,axis='y') {
    const group=make(svg,'g',{'data-handle':key,'data-axis':axis,transform:'translate('+x+' '+y+')'});
    make(group,'title',{},labels[key]+' · '+number(settings[key],4));
    make(group,'circle',{r:10,fill:'transparent'});
    const opts={class:'handle',fill:axis==='x'?live:'#f4dba1'};
    if (kind==='point') make(group,'circle',{r:6.7,...opts});
    else make(group,'rect',{x:-5,y:-5,width:10,height:10,rx:1,
                           transform:kind==='slope'?'rotate(45)':'',...opts});
  }
  for (let i=1;i<t.source.length;i++) {
    const h=t.source[i],k=t.target[i];
    if (h>limit || k>limit) continue;
    const x=X(h),y=Y(k),key=slopes[i-1];
    if (controls.includes(key)) {
      const [dx,dy]=slopeOffset(x,y,t.at(h)[1]);
      path('M'+x+' '+y+'l'+dx+' '+dy,'#f4dba1',1.8);
      handle(key,x+dx,y+dy,'slope');
    }
    if (i===3) make(svg,'circle',{cx:x,cy:y,r:3.3,fill:'#b3c2d2'});
    else handle(sources[anchors.indexOf(i)],x,y,'point','x');
  }
  if (design.family===8) {
    for (const [index,i] of [2,5].entries()) {
      if (t.x[i]<=limit && t.y[i]<=limit) handle(bends[index],X(t.x[i]),Y(t.y[i]),'bend');
    }
  }
  return c;
}
function plotColor(list) {
  const c=chart('appearance',1,0,1,'Saturation','Lightness');
  const {X,Y,plot}=c;
  for (const v of model.color.levels.slice(1,-1)) {
    c.line([0,1],[v,v],'#49545e',{'stroke-width':1,'stroke-dasharray':'2 4'});
  }
  for (const u of model.color.start) {
    c.line([u,u],[0,1],'#72828f',{'stroke-width':1.2,'stroke-dasharray':'3 5'});
  }
  for (const r of list) {
    if (!r.m) {
      c.line(r.guides.x[1],r.guides.v,r.tint);
      continue;
    }
    // Each interval is exactly quadratic in the normalized plot coordinates.
    const color=r.m.color;
    for (const i of [0,2,1]) {
      const x=v=>X(color.guide(i,v));
      let d='M'+x(0)+' '+Y(0);
      for (let j=0;j<4;j++) {
        const a=color.levels[j],b=color.levels[j+1],v=(a+b)/2;
        d+='Q'+(2*x(v)-(x(a)+x(b))/2)+' '+Y(v)+' '+x(b)+' '+Y(b);
      }
      const attrs={d,fill:'none',stroke:r.tint,opacity:i===1?1:.67,'stroke-width':i===1?3:1.8};
      make(plot,'path',{...attrs,...lineStyle(r.tint)});
      if (r.tint!==live || !color.keys.length) continue;
      make(plot,'path',{d,fill:'none',stroke:'transparent','stroke-width':13,'data-handle':'guide',
                        'data-index':i,'data-axis':'x'});
    }
  }
  return c;
}

function plotDiagnostics(list,limit) {
  for (const field of ['slope','elasticity','response']) {
    const response=field==='response';
    const series=list.map(r=>{
      const xs=response?r.guides.v:r.input;
      const ys=response?r.guides.x[1].map(x=>100*(x-r.center)):
        field==='slope'?r.slope.map(v=>Math.log2(v)):r.elasticity;
      return {xs,ys,tint:r.tint};
    });
    const values=series.flatMap(r=>r.ys.filter((v,i)=>response||r.xs[i]<=limit));
    const lo=field==='elasticity'?0:Math.min(-1,Math.floor(Math.min(...values)));
    const hi=Math.max(field==='elasticity'?2:1,Math.ceil(Math.max(...values)));
    const c=chart(field,response?1:limit,lo,hi,response?'Plotted lightness':'Input brightness','',true);
    const neutral=field==='elasticity'?1:0;
    c.line([0,response?1:limit],[neutral,neutral],'#697a86',{'stroke-dasharray':'4 4'});
    for (const {xs,ys,tint} of series) c.line(xs,ys,tint,lineStyle(tint));
  }
}
function showProbe() {
  const h=Number($('h').value),q=Number($('q').value),angle=Number($('hue').value);
  $('hLabel').textContent=number(h,1);
  $('qLabel').textContent=number(100*q,1)+'%';
  $('hueLabel').textContent=angle+'°';
  const cards=[];
  for (const [order,name] of [['none','Color off'],['early','After Tone'],['late','After Saturation']]) {
    const [j,a,b]=probeOutput(model,h,q,angle*Math.PI/180,order);
    const C=Math.hypot(a,b),level=Math.sqrt(j*j+66*C),sat=compress(C/j);
    if (!Number.isFinite(sat+level)) throw Error('Invalid color sample');
    const card=document.createElement('div'),value=document.createElement('b'),detail=document.createElement('small');
    card.dataset.order=order;
    if (stage===order) card.className='chosen';
    card.textContent=name;
    value.textContent=number(100*sat,3)+'% saturation';
    detail.textContent='Brightness '+number(level)+' · Hue '+number((Math.atan2(b,a)*180/Math.PI+360)%360,1)+'°';
    card.append(value,detail);cards.push(card);
  }
  $('probe').replaceChildren(...cards);
}

let tonePlot,colorPlot,limits;
function update() {
  const requested=$('zoom').value;
  model=makeModel(design,settings);
  limits=requested==='auto'?(drag?limits:Math.max(extent,Math.ceil(end(model.tone.x)/25)*25)):
           requested==='full'?Math.ceil(Math.max(neutral(10000),extent)/25)*25:Number(requested);
  const list=visibleSeries(limits);
  refreshControls();
  tonePlot=plotTone(list,limits);
  colorPlot=plotColor(list);
  plotDiagnostics(list,limits);
  showProbe();
}
function point(event,svg) {
  return new DOMPoint(event.clientX,event.clientY).matrixTransform(svg.getScreenCTM().inverse());
}
function guideControl(e) {
  const index=e.target.dataset.index;
  if (index===undefined) return;
  const y=point(e,colorPlot.svg).y;
  const v=clamp((colorPlot.bottom-y)/colorPlot.size),c=model.color,u=c.start[index];
  const weights=c.weights(v);
  const k=weights.map(Math.abs).indexOf(Math.max(...weights.map(Math.abs)));
  const response=weights[k]*u*(1-u);
  return {key:c.keys[k],response};
}
function guideHint(hit) {
  const hint=$('guideHint');
  for (const row of $('colorControls').children) row.classList.remove('targeted');
  if (!hit) {
    hint.textContent='Hover over a guide to identify the active control.';
  } else if (Math.abs(hit.response)<.005) {
    hint.textContent='This part of the guide barely moves. Try another lightness or adjust Tone.';
  } else {
    $(hit.key).parentElement.classList.add('targeted');
    hint.textContent='Drag '+(hit.response>0?'right':'left')+' to increase '+labels[hit.key]+'.';
  }
}
function press(e) {
  if (e.button!==0 || drag) return;
  const svg=e.currentTarget;
  const pos=point(e,svg);
  let key=e.target.closest('[data-handle]')?.dataset.handle,dx=0,dy=0;
  if (key==='guide') {
    const hit=guideControl(e);
    guideHint(hit);
    if (Math.abs(hit.response)<.005) return;
    key=hit.key;
    dx=1/(hit.response*colorPlot.size);
  } else if (sources.includes(key)) {
    dx=limits/tonePlot.size;
  } else if (slopes.includes(key)) {
    dy=-1/38;
  } else if (bends.includes(key)) {
    const i=key===bends[0]?2:5;
    dy=-limits/(tonePlot.size*(model.tone.y[i+1]-model.tone.y[i-1]));
  } else return;
  e.preventDefault();
  svg.setPointerCapture(e.pointerId);
  drag={key,dx,dy,value:settings[key],pos,pointer:e.pointerId};
  $('control').value=key;
}
function move(e) {
  if (!drag&&e.currentTarget===colorPlot.svg) guideHint(guideControl(e));
  if (!drag||e.pointerId!==drag.pointer) return;
  const {key,dx,dy,value,pos}=drag;
  const p=point(e,e.currentTarget);
  const changeBy=dx*(p.x-pos.x)+dy*(p.y-pos.y);
  if (sources.includes(key)) change(key,nits(Math.max(0,neutral(value)+changeBy)));
  else if (bends.includes(key)) {
    const u=clamp(1/(1+2**(-value))+changeBy,1/9,8/9);
    change(key,Math.log2(u/(1-u)));
  } else change(key,value+changeBy);
}
function release(e) {
  if (!drag||e.pointerId!==drag.pointer) return;
  drag=null;
  guideHint();
  update();
}
function init() {
  for (const code of candidates) {
    const d=study.models[code].design;
    $('model').add(new Option(code+' · '+toneLabels[d.family]+' · '+colorLabels[d.color],code));
  }
  $('model').value=candidates.includes(study.recommendation)?study.recommendation:candidates[0];
  for (const name of Object.keys(study.targets)) $('grade').add(new Option(gradeName(name),name));
  for (const id of ['model','grade','weights']) $(id).onchange=setFit;
  for (const id of ['showA','showB','zoom','isolate']) $(id).onchange=update;
  $('control').onchange=()=>{$('isolate').checked=true;update()};
  $('order').onchange=()=>{stage=$('order').value;update()};
  $('restore').onclick=setFit;
  $('neutral').onclick=()=>{
    for (const k of controls) settings[k]=resetValue(k);
    update();
  };
  for (const id of ['h','q','hue']) $(id).oninput=showProbe;
  for (const button of document.querySelectorAll('[data-model]')) {
    button.onclick=()=>{
      $('model').value=button.dataset.model;
      setFit();
      $('workbench').scrollIntoView();
    };
  }
  for (const id of ['tone','appearance']) {
    const svg=$(id);
    svg.addEventListener('pointerdown',press);
    svg.addEventListener('pointermove',move);
    svg.addEventListener('lostpointercapture',release);
    svg.addEventListener('pointerup',release);
    svg.addEventListener('pointercancel',release);
  }
  $('appearance').onpointerleave=()=>{if (!drag) guideHint()};
  showPlacements();
  setFit();
  $('workbench').hidden=false;
}
window.addEventListener('error',event=>{
  $('workbench').hidden=true;
  $('failure').textContent='The preview could not be drawn. '+event.message;
  $('failure').hidden=false;
});
init();
