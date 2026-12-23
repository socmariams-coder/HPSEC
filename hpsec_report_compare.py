"""Comparació local sobre els eixos ja processats. Sense alineament addicional."""
import json


def widget(zones):
    return PANEL.replace("__ZONES__",json.dumps(zones,ensure_ascii=False).replace("<",r"\u003c"))


PANEL=r"""<style>
.samplerow{display:flex;align-items:center;gap:6px}.pin{accent-color:#006e69;width:17px;height:17px;flex:none;margin:0;cursor:pointer}
.picks{position:relative;max-height:505px}.pick{padding:7px 8px;min-width:0}.pick b:first-child{overflow-wrap:anywhere}
.pick .strip{grid-column:1/-1;display:flex;width:100%;height:17px}.pick .strip span{font-size:11px;line-height:17px;flex-shrink:0}
.pick .strip span:nth-child(4),.pick .strip span:nth-child(6){color:#35210d}
aside .cols{margin:8px 0 0 23px;width:auto;padding:6px 8px}.key.zonekey{gap:4px 11px;font-size:13px;justify-content:start}
#unpin{margin-right:8px}.compare-tools{display:flex;flex-wrap:wrap;gap:5px;align-items:center;margin:10px 0 4px}
.compare-tools select{font:inherit;font-size:14px;padding:6px 5px;border:1px solid #cfdce1;border-radius:6px;color:#183346;background:white}
#compare canvas{display:block;width:100%;height:320px;cursor:crosshair;touch-action:pan-y}
#compare .series{font-size:13px;display:flex;gap:5px 15px;flex-wrap:wrap;margin:6px 0}
#compare .hint,#compare output{display:block;font-size:13px;color:#466479;margin:5px 0}
#compare output{font-weight:600;color:#075854}.combined{border-bottom:1px solid #dde6e7;margin-bottom:8px;padding-bottom:5px}
#compare .measure{background:#edf5f5;padding:6px 10px;border-radius:6px}
@media(max-width:610px){#compare canvas{height:268px}.pin{width:15px;height:15px}.pick{font-size:11px}.pick .strip span{font-size:10px}}
</style>
<template id="compareTemplate"><div id="compare">
<div class="compare-tools">
<select class="source" aria-label="Senyals a comparar"></select>
<select class="channel" aria-label="Canals a superposar"><option value="both">DOC + DAD 254</option><option value="doc">Només DOC</option><option value="dad">Només DAD 254</option></select>
<button class="focuspeak">Ampliar pic</button><button class="restore">Vista completa</button>
</div>
<div class="series"></div>
<canvas aria-label="Cromatogrames sobre un eix temporal comú"></canvas>
<output class="read"></output>
<div class="hint">Arrossega per ampliar. Fes dos clics per mesurar la distància temporal entre dos punts.</div>
<div class="measure" hidden><span></span> <button>Esborra marques</button></div>
</div></template>
<script>
document.addEventListener('DOMContentLoaded',()=>{
 const zones=__ZONES__
 const all=s=>[...document.querySelectorAll(s)]
 const articles=all('.desk article'),rows=all('.pick'),pins=all('.pin')
 if(!articles.length)return
 const data=articles.map(a=>JSON.parse(a.querySelector('.signals').textContent))
 const box=document.querySelector('#compareTemplate').content.firstElementChild.cloneNode(true)
 const get=s=>box.querySelector(s),canvas=get('canvas'),source=get('.source'),channel=get('.channel')
 const reset=document.querySelector('#unpin')
 const controls=get('.compare-tools')
 const focus=get('.focuspeak'),restore=get('.restore')


 function placeTools(){
  const a=articles[active()]
  a.querySelector('.toolbar').after(controls)
  a.querySelector('.mag').hidden=true
 }
 const compare=()=>!articles[active()].querySelector('.combined').hidden
 reset.hidden=false
 reset.disabled=true
 function sync(){
  const a=articles[active()]
  const combined=compare();placeTools()
  source.disabled=channel.disabled=!combined
  focus.disabled=combined&&!curves.length
  reset.disabled=!pins.some(p=>p.checked)
  const buttons=a.querySelectorAll('.switch')
  for(const b of buttons)b.style.margin='0 4px 4px 0'
 }
 const colors=['#006d69','#b64618','#6145b2','#1b64be','#b13277','#877000','#345565','#648516']
 const fmt=(n,d=2)=>n.toFixed(d).replace('.',',')
 const active=()=>articles.findIndex(a=>!a.hidden)
 function option(text,val){source.add(new Option(text,val))}
 option('Selecció de la suite','')
 for(const key of new Set(data.flatMap(d=>Object.keys(d.rep))))option('Rèplica '+key,key)
 let range=null,marks=[],start=null,hover=null,curves=[],extent=[0,1],frame,home=0
 function clear(){marks=[];start=null;hover=null}
 function refresh(){
  const i=active(),a=articles[i]
  if(!a)return
  home=i
  a.querySelector('.combined').append(box)
  a.querySelector('.combined').hidden=false
  a.querySelectorAll('.view,.mag').forEach(e=>e.hidden=true)
  a.querySelectorAll('.switch').forEach(b=>b.setAttribute('aria-pressed',b.classList.contains('joint')))
  const ids=[i,...pins.flatMap((p,j)=>p.checked&&j!==i?[j]:[])]
  reset.disabled=!pins.some(p=>p.checked)
  const legend=get('.series')
  legend.replaceChildren()
  curves=[]
  let low=Infinity,high=-Infinity
  ids.forEach((j,index)=>{
   const d=data[j],key=source.value,rep=d.rep[key]||[[],[]]
   const pair=key?rep:[d.doc,(d.rep['R'+d.dad]||[[],[]])[1]]
   const color=colors[j%colors.length]
   const label=document.createElement('span')
   label.style.color=ids.length===1?'#26475b':color
   const words=[]
   for(let c=0;c<2;c++){
    if(channel.value===(c?'doc':'dad'))continue
    const segs=pair[c]
    const tag=c?'A254':'DOC'
    words.push(tag+' '+(!segs.length?'sense senyal':key|| (c?'R'+d.dad:d.method)))
    if(!segs.length)continue
    let min=0,max=0,peak=0
    for(const seg of segs)for(const [x,y] of seg){
     low=Math.min(low,x);high=Math.max(high,x)
     if(y>max){peak=x;max=y}
     min=Math.min(min,y)
    }
    curves.push({c,segs,min,max,peak,name:d.name,ink:ids.length===1?colors[c]:color,tag})
   }
   label.textContent='● '+d.name+' · '+words.join(' / ')
   legend.append(label)
  })
  extent=low<high?[low,high]:[0,1]
  sync()
  draw()
 }
 function draw(){
  if(!canvas.clientWidth)return
  const w=canvas.clientWidth,h=canvas.clientHeight,ratio=devicePixelRatio||1
  const ctx=canvas.getContext('2d')
  if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){
   canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio)
  }
  ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,w,h)
  const L=channel.value==='dad'?10:44,R=w-(channel.value==='doc'?12:44),T=51,B=h-34
  const [lo,hi]=range||extent,X=x=>L+(x-lo)*(R-L)/(hi-lo)
  frame={L,R,lo,hi}
  function line(a,b,x,y,color,width=1){
   ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.moveTo(a,b);ctx.lineTo(x,y);ctx.stroke()
  }
  function text(s,x,y,align='center',color='#385667',bold=false){
   ctx.font=(bold?'600 ':'')+(w<460?'11':'12')+'px Segoe UI, sans-serif'
   ctx.fillStyle=color;ctx.textAlign=align;ctx.fillText(s,x,y)
  }
  for(const [key,a,b,col] of zones){
   const x=Math.max(L,X(a)),end=Math.min(R,X(b))
   if(x>=end)continue
   ctx.fillStyle=col+'16';ctx.fillRect(x,T,end-x,B-T)
   line(x,T,end,T,col,3)
   if(end-x>key.length*7+3)text(key,(x+end)/2,T-8,'center',col,true)
  }
  const axes=[0,1].map(c=>{
   const sel=curves.filter(v=>v.c===c)
   if(!sel.length)return null
   const min=Math.min(...sel.map(v=>v.min)),max=Math.max(...sel.map(v=>v.max))
   const step=(max-min||1)/5,order=10**Math.floor(Math.log10(step))
   const tick=order*[1,1.25,1.5,2,2.5,3,4,5,6,8,10].find(f=>order*f>=step)
   const top=tick*Math.ceil(max/tick),bottom=tick*Math.floor(min/tick)
   return {tick,top:top===bottom?top+tick:top,bottom}
  })
  const Y=(c,y)=>B-(y-axes[c].bottom)*(B-T)/(axes[c].top-axes[c].bottom)
  axes.forEach((a,c)=>{
   if(!a)return
   const ink=curves.find(v=>v.c===c).ink
   text(c?'┄ A254 (mAU)':'━ DOC (ppb)',c?w-3:3,17,c?'right':'left',curves.length<=2?ink:'#204457',true)
   for(let v=a.bottom;v<=a.top+a.tick*.01;v+=a.tick){
    const y=Y(c,v)
    if(!c||!axes[0])line(L,y,R,y,'#d7e1e6')
    text(String(+v.toPrecision(5)).replace('.',','),c?R+5:L-5,y+4,c?'left':'right')
   }
  })
  const span=hi-lo,target=span/Math.max(3,Math.floor((R-L)/60)),unit=10**Math.floor(Math.log10(target))
  const inc=unit*[1,2,2.5,5,10].find(n=>unit*n>=target)
  for(let x=Math.ceil(lo/inc)*inc;x<=hi;x+=inc)text(fmt(x,inc>=1&&Number.isInteger(inc)?0:inc<.01?3:2),X(x),B+15)
  text('Temps (min)',(L+R)/2,h-2)
  ctx.save();ctx.beginPath();ctx.rect(L,T,R-L,B-T);ctx.clip()
  for(const {c,segs,ink} of curves){
   ctx.strokeStyle=ink;ctx.lineWidth=1.9;ctx.lineJoin='round';ctx.setLineDash(c?[6,3]:[])
   ctx.beginPath()
   for(const seg of segs){
    let first=true
    for(const [x,y] of seg){
     if(first)ctx.moveTo(X(x),Y(c,y));else ctx.lineTo(X(x),Y(c,y))
     first=false
    }
   }
   ctx.stroke()
  }
  ctx.setLineDash([])
  if(start!==null&&hover!==null){ctx.fillStyle='#3368b622';ctx.fillRect(X(start),T,X(hover)-X(start),B-T)}
  const read=[]
  if(hover!==null){
   line(X(hover),T,X(hover),B,'#42657d')
   for(const {c,segs,ink,name,tag} of curves){
    for(const seg of segs){
     if(hover<seg[0][0]||hover>seg.at(-1)[0])continue
     const [t,y]=seg.reduce((a,b)=>Math.abs(a[0]-hover)<Math.abs(b[0]-hover)?a:b)
     ctx.fillStyle=ink;ctx.beginPath();ctx.arc(X(t),Y(c,y),3.7,0,2*Math.PI);ctx.fill()
     read.push(name+' '+tag+' ≈ '+(c?fmt(y)+' mAU':(y!==0&&Math.abs(y)<=.5?(y<0?'> −1':'< 1'):fmt(y,0))+' ppb'))
     break
    }
   }
  }
  for(const t of marks)line(X(t),T,X(t),B,'#912f6a',1.8)
  ctx.restore()
  get('.read').textContent=!curves.length?'Sense senyals disponibles per a la selecció.':hover===null?'Mou el cursor per consultar els valors.':fmt(hover,3)+' min · '+(read.join(' · ')||'Sense dades')
  get('.measure').hidden=!marks.length
  get('.measure span').textContent=marks.map(t=>fmt(t,3)+' min').join(' → ')+(marks.length===2?' · Δt = '+fmt(Math.abs(marks[1]-marks[0])*60,1)+' s':' · Marca el segon punt')
 }
 function time(e){
  const {L,R,lo,hi}=frame
  return lo+Math.max(0,Math.min(1,(e.clientX-canvas.getBoundingClientRect().left-L)/(R-L)))*(hi-lo)
 }
 canvas.onpointermove=e=>{hover=time(e);draw()}
 canvas.onpointerdown=e=>{if(e.button!==0)return;start=time(e);canvas.setPointerCapture(e.pointerId)}
 canvas.onpointerup=e=>{
  if(start===null)return
  const t=time(e)
  if(Math.abs(t-start)*(frame.R-frame.L)/(frame.hi-frame.lo)>6){
   if(Math.abs(t-start)>.01)range=[Math.min(t,start),Math.max(t,start)]
  }else{
   if(marks.length===2)marks=[]
   marks.push(t)
  }
  start=null;hover=null;draw()
 }
 canvas.onpointerleave=()=>{hover=null;draw()}
 canvas.onpointercancel=()=>{start=null;hover=null;draw()}
 get('.measure button').onclick=()=>{clear();draw()}
 focus.onclick=()=>{
  if(!compare()){
   const a=articles[active()]
   if(!a.classList.contains('zoom'))a.querySelector('.mag').click()
   return
  }
  const peak=curves[0].peak,half=(extent[1]-extent[0])*.065
  range=[Math.max(extent[0],peak-half),Math.min(extent[1],peak+half)];draw()
 }
 restore.onclick=()=>{
  const a=articles[active()]
  if(a.classList.contains('zoom'))a.querySelector('.mag').click()
  a.querySelectorAll('.view button').forEach(b=>b.click())
  range=null;clear();draw()
 }
 source.onchange=channel.onchange=()=>{clear();refresh()}
 function unpin(){pins.forEach(p=>p.checked=false);reset.disabled=true}
 reset.onclick=()=>{unpin();clear();refresh()}
 pins.forEach((p,i)=>p.onchange=()=>{
  if(p.checked&&i!==active())pins[active()].checked=true
  if(!p.checked&&active()===i){
   const next=pins.findIndex(b=>b.checked)
   if(next>=0)rows[next].click()
  }
  clear();refresh()
 })
 articles.forEach((a,i)=>{
  a.querySelector('.joint').onclick=()=>{clear();refresh()}
  a.querySelectorAll('.switch:not(.joint)').forEach(b=>b.addEventListener('click',()=>{
   unpin();a.querySelector('.combined').hidden=true;a.querySelector('.mag').hidden=true;sync()
  }))
  rows[i].addEventListener('click',()=>{
   const wasCombined=!articles[home].querySelector('.combined').hidden
   if(pins.some(b=>b.checked))pins[i].checked=true
   home=i;clear()
   if(wasCombined)refresh()
   else a.querySelector('.switch:not(.joint)').click()
  })
 })
 new ResizeObserver(()=>draw()).observe(canvas)
 home=active()
 sync()
 if(data[home].doc.length&&data[home].rep['R'+data[home].dad]?.[1].length)refresh()
})
</script>"""
