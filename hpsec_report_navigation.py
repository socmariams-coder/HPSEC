"""Interacció local amb els cromatogrames, sense serveis externs."""
SCRIPT = r"""<script>
function showSample(i){
 const row=document.querySelectorAll('.pick')[i]
 if(!row)return
 row.click()
 row.closest('.picks').scrollTop=row.parentElement.offsetTop-70
 document.querySelector('.graphs').scrollIntoView({block:'nearest'})
}
function stepSample(delta){
 const rows=[...document.querySelectorAll('.pick')]
 const i=rows.findIndex(r=>r.getAttribute('aria-pressed')==='true')
 if(rows.length)showSample((i+delta+rows.length)%rows.length)
}
function showDetails(i){
 const name=document.querySelectorAll('.pick b:first-child')[i].textContent
 const item=document.getElementById('detail-'+name)
 if(item){item.hidden=false;item.open=true;item.scrollIntoView({block:'start'})}
}
document.addEventListener('keydown',e=>{
 if(e.target.closest('input,textarea,select')||e.altKey||e.ctrlKey||e.metaKey)return
 const desk=document.querySelector('.graphs')
 if(!desk||desk.getBoundingClientRect().bottom<60||desk.getBoundingClientRect().top>innerHeight)return
 if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();stepSample(e.key==='ArrowRight'?1:-1)}
})
document.addEventListener('DOMContentLoaded',()=>{
 for(const svg of document.querySelectorAll('.graphs svg')){
  const lo=+svg.dataset.lo, hi=+svg.dataset.hi
  const lines=[...svg.querySelectorAll('polyline')]
  const fmt=n=>n.toFixed(2).replace('.',',')
  const hint='Mou el cursor per llegir valors · Arrossega per ampliar un interval'
  const note=document.createElement('output')
  note.className='readout';note.textContent=hint
  svg.after(note)
  const reset=document.createElement('button')
  reset.textContent='Desfer ampliació';reset.hidden=true
  note.after(reset)
  const overlay=document.createElementNS(svg.namespaceURI,'rect')
  for(const [k,v] of Object.entries({y:29,height:235,width:0,fill:'#007f79',opacity:.23}))overlay.setAttribute(k,v)
  svg.append(overlay)
  const create=(tag,attrs)=>{
   const node=document.createElementNS(svg.namespaceURI,tag)
   for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v)
   return node
  }
  const layer=create('svg',{x:60,y:0,width:735,height:264,overflow:'hidden'})
  const scaled=create('g',{})
  svg.insertBefore(layer,overlay)
  layer.append(scaled)
  for(const node of [...svg.children]){
   if(node!==overlay && ['polygon','polyline','rect'].includes(node.tagName) ||
      node.tagName==='path' && node.getAttribute('stroke-width')==='3'){
    node.setAttribute('vector-effect','non-scaling-stroke')
    scaled.append(node)
   }
  }
  const labels=[...svg.querySelectorAll('text')].filter(n=>['285','19'].includes(n.getAttribute('y')))
  const ticks=create('g',{})
  svg.append(ticks)
  let origin=60,scale=1
  function range(left,width){
   scale=735/width;origin=left
   scaled.setAttribute('transform','scale('+scale+' 1) translate('+(-origin)+' 0)')
   labels.forEach(n=>n.style.display=scale===1?'':'none')
   ticks.replaceChildren()
   if(scale===1)return
   for(let i=0;i<=6;i++){
    const t=create('text',{x:60+720*i/6,y:285,'text-anchor':'middle'})
    t.textContent=fmt(lo+(origin-60+720*i/6/scale)*(hi-lo)/735)
    ticks.append(t)
   }
  }
  range(60,735)
  let start=null
  function xOf(e){return Math.max(60,Math.min(795,new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse()).x))}
  function restore(){
   range(60,735);reset.hidden=true;overlay.setAttribute('width',0);note.textContent=hint
  }
  reset.onclick=restore
  svg.ondblclick=restore
  svg.closest('article').querySelector('.mag').addEventListener('click',restore)
  svg.onpointerdown=e=>{
   if(e.button!==0)return
   start=xOf(e);svg.setPointerCapture(e.pointerId);e.preventDefault()
  }
  svg.onpointermove=e=>{
   const screen=xOf(e),x=origin+(screen-60)/scale
   if(start!==null){
    overlay.setAttribute('x',Math.min(start,screen));overlay.setAttribute('width',Math.abs(start-screen))
   }
   const values=[]
   for(const line of lines){
    const pts=line.points
    let a=0,b=pts.numberOfItems-1
    if(x<pts[0].x||x>pts[b].x)continue
    while(b-a>1){let mid=(a+b)>>1;if(pts[mid].x<x)a=mid;else b=mid}
    const p=x-pts[a].x<pts[b].x-x?pts[a]:pts[b]
    const y=+svg.dataset.bottom+(264-p.y)*(svg.dataset.top-svg.dataset.bottom)/218
    values.push(line.dataset.label+' ≈ '+fmt(y))
   }
   note.textContent=fmt(lo+(x-60)*(hi-lo)/735)+' min · '+(values.join('  /  ')||'Sense senyal')
  }
  svg.onpointerleave=()=>{if(start===null)note.textContent=hint}
  svg.onpointercancel=()=>{start=null;overlay.setAttribute('width',0)}
  svg.onpointerup=e=>{
   if(start===null)return
   const x=xOf(e),width=Math.abs(x-start),left=Math.min(x,start)
   start=null;overlay.setAttribute('width',0)
   if(width<8)return
   range(origin+(left-60)/scale,width/scale)
   reset.hidden=false
  }
 }
})
</script>"""
