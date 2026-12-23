// @ts-nocheck
/* Flagship interactions, ported from the approved design. PAGE is the current route name. */
export function initSite(PAGE: string) {

(function(){
"use strict";
var reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
var fine=matchMedia('(hover:hover) and (pointer:fine)').matches;
var PAGES=['home','projects','about','blog','photos'];
var TITLES={home:'Feroz Shah — Software & DevOps Engineer',projects:'Projects — Feroz Shah',about:'About — Feroz Shah',blog:'Writing — Feroz Shah',photos:'Photos — Feroz Shah'};
var LABELS={home:'Home',projects:'Projects',about:'About',blog:'Blog',photos:'Photos'};
var current=PAGE;

/* theme (persisted, as before) */
var themeBtn=document.getElementById('theme'),themeColor=document.getElementById('themeColor');
function isDark(){var t=document.documentElement.dataset.theme;
  if(t)return t==='dark';
  return matchMedia('(prefers-color-scheme: dark)').matches;}
function syncTheme(){var d=isDark();themeBtn.textContent=d?'☀':'☾';
  themeBtn.setAttribute('aria-pressed',d?'true':'false');
  themeBtn.setAttribute('aria-label',d?'Switch to light theme':'Switch to dark theme');
  if(themeColor)themeColor.content=d?'#101010':'#f2f2ef';}
themeBtn.addEventListener('click',function(){
  var d=!isDark();document.documentElement.dataset.theme=d?'dark':'light';
  try{localStorage.setItem('fs-theme',d?'dark':'light');}catch(e){}
  syncTheme();
});
syncTheme();

/* personal images: compressed data in /personal.json (see PR notes) */
fetch('/personal.json').then(function(r){return r.json();}).then(function(map){
  window.__personal=map;
  document.querySelectorAll('[data-asset]').forEach(function(el){
    var v=map[el.getAttribute('data-asset')]; if(!v)return;
    if(el.tagName==='IMG')el.src=v; else el.style.backgroundImage='url('+v+')';});
  document.querySelectorAll('.giant span').forEach(function(s){
    if(map['ig-gabin-jaba.jpg'])s.style.backgroundImage='url('+map['ig-gabin-jaba.jpg']+')';});
}).catch(function(){});

/* loader — home landing only */
(function(){var loader=document.getElementById('loader'),count=document.getElementById('load-count');
  if(!loader)return;
  if(reduced||PAGE!=='home'){loader.remove();return;}
  var t0=performance.now(),dur=680;
  (function step(t){var p=Math.min(1,(t-t0)/dur),e=1-Math.pow(1-p,3);
    count.innerHTML=Math.round(e*100)+'<small>%</small>';
    if(p<1)requestAnimationFrame(step);
    else{loader.classList.add('done');setTimeout(function(){loader.remove();},950);}})(t0);
  loader.addEventListener('click',function(){loader.classList.add('done');});
})();

/* clock + year + years shipping */
function tick(){try{var t=new Intl.DateTimeFormat('en-GB',{hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false,timeZone:'Asia/Karachi'}).format(new Date());
  document.querySelectorAll('.clock').forEach(function(el){el.textContent=t;});}catch(e){}}
tick();setInterval(tick,1000);
document.getElementById('year').textContent=new Date().getFullYear();
var yearsEl=document.getElementById('years');
if(yearsEl)yearsEl.dataset.count=Math.max(1,new Date().getFullYear()-2021);

/* scroll progress + header compact + about side progress + ghost drift */
var progress=document.getElementById('progress'),header=document.querySelector('header');
function onScroll(){var h=document.documentElement,max=h.scrollHeight-h.clientHeight;
  progress.style.transform='scaleX('+(max>0?h.scrollTop/max:0)+')';
  header.classList.toggle('scrolled',h.scrollTop>40);
  var sp=document.getElementById('sideProgress');
  if(sp&&current==='about')sp.style.width=(max>0?h.scrollTop/max*100:0)+'%';
  if(!reduced)document.querySelectorAll('#page-about.on .chapter .ghost').forEach(function(g){
    var r=g.parentElement.getBoundingClientRect();
    g.style.transform='translateY('+((r.top-innerHeight/2)*-0.06)+'px)';});}
document.addEventListener('scroll',onScroll,{passive:true});

/* reveals + home count-up */
var io=('IntersectionObserver' in window)?new IntersectionObserver(function(es){
  es.forEach(function(en){if(!en.isIntersecting)return;
    en.target.classList.add('in');io.unobserve(en.target);
    en.target.querySelectorAll('[data-count]').forEach(function(el){
      var target=+el.dataset.count;
      if(reduced){el.textContent=target;return;}
      var t0=performance.now();
      (function step(t){var p=Math.min(1,(t-t0)/1100),e=1-Math.pow(1-p,3);
        el.textContent=Math.round(target*e);
        if(p<1)requestAnimationFrame(step);})(t0);});});
},{threshold:.12}):null;
document.querySelectorAll('.reveal,.rows,#journey,#giant,.route').forEach(function(el){
  if(io)io.observe(el);else el.classList.add('in');});

/* inner stat count-up */
function countUp(name){
  document.querySelectorAll('#page-'+name+' .stat b').forEach(function(b){
    if(!b.dataset.orig)b.dataset.orig=b.innerHTML;
    var m=b.dataset.orig.match(/^(\d+)(.*)$/);
    if(!m||reduced)return;
    var end=parseInt(m[1],10),rest=m[2],pad=m[1].length,t0=null;
    if(end>=1900)return;
    function step(t){if(!t0)t0=t;var k=Math.min(1,(t-t0)/900);k=1-Math.pow(1-k,3);
      var v=String(Math.round(end*k));while(v.length<pad)v='0'+v;
      b.innerHTML=v+rest;if(k<1)requestAnimationFrame(step);}
    requestAnimationFrame(step);});}

/* router */
var ind=document.getElementById('section-ind');
function show(name,anchor){
  if(PAGES.indexOf(name)<0)name='home';
  current=name;
  PAGES.forEach(function(p){
    var _el=document.getElementById('page-'+p);if(_el)_el.classList.toggle('on',p===name);});
  document.querySelectorAll('header nav a[data-nav]').forEach(function(a){
    if(a.dataset.nav===name)a.setAttribute('aria-current','page');
    else a.removeAttribute('aria-current');});
  var next=PAGES[(PAGES.indexOf(name)+1)%PAGES.length];
  document.getElementById('nextTitle').textContent=LABELS[next];
  document.getElementById('nextPage').dataset.route=next;
  document.title=TITLES[name];
  if(name!=='home'&&ind)ind.textContent=LABELS[name];
  if(name==='home'&&ind&&!anchor)ind.textContent='00 / 05';
  countUp(name);
  onScroll();
}

function go(name){location.href=name==='home'?'/':'/'+name+'/';}
document.querySelectorAll('[data-route]').forEach(function(el){
  el.addEventListener('click',function(){go(el.dataset.route);});});
var stackGrid=document.getElementById('stack-grid');
if(stackGrid)stackGrid.querySelectorAll(':scope > div').forEach(function(col){
  col.addEventListener('mouseenter',function(){stackGrid.classList.add('dimming');});
  col.addEventListener('mouseleave',function(){stackGrid.classList.remove('dimming');});});

/* projects: expand + filter */
document.querySelectorAll('#projIndex .row').forEach(function(row){
  var head=row.querySelector('.row-head');
  head.addEventListener('click',function(){
    var open=row.classList.toggle('open');
    head.setAttribute('aria-expanded',open?'true':'false');
    head.dataset.cursor=open?'Close':'Open';
    var lbl=document.getElementById('cursor-label');
    if(lbl&&document.getElementById('cursor').classList.contains('big'))lbl.textContent=head.dataset.cursor;});});
document.querySelectorAll('[data-filter]').forEach(function(btn){
  btn.addEventListener('click',function(){
    document.querySelectorAll('[data-filter]').forEach(function(b){
      b.setAttribute('aria-pressed',b===btn?'true':'false');});
    var f=btn.dataset.filter,shown=0;
    document.querySelectorAll('#projIndex .row').forEach(function(row){
      var s=f==='all'||row.dataset.kind===f;
      row.hidden=!s;if(s){shown++;row.classList.add('in');}});
    document.getElementById('filterCount').textContent='Showing '+shown+' / 4';});});
if(matchMedia('(hover: none)').matches){var rh=document.getElementById('rowHint');
  if(rh)rh.textContent='Tap a row to open the detail';}

/* about: tap figures for colour */
document.querySelectorAll('#page-about .side figure,#page-about .chapter figure').forEach(function(f){
  f.addEventListener('click',function(){f.classList.toggle('colour');});});

/* floating previews (home work + projects index) */
var mx=innerWidth/2,my=innerHeight/2;
document.addEventListener('mousemove',function(e){mx=e.clientX;my=e.clientY;},{passive:true});
var icons={
 migrax:'<svg viewBox="0 0 64 64" aria-hidden="true"><rect x="0.75" y="0.75" width="62.5" height="62.5" rx="14" fill="#1c1c1c" stroke="#ffffff" stroke-opacity="0.14" stroke-width="1.5"/><rect x="9" y="41" width="22" height="13" rx="3.5" fill="#ffffff" fill-opacity="0.35"/><rect x="21" y="26" width="22" height="13" rx="3.5" fill="#ffffff" fill-opacity="0.7"/><rect x="33" y="11" width="22" height="13" rx="3.5" fill="#fbbf24"/></svg><span class="cap"><b>●</b> migrax.org — open source</span>',
 doctor:'<svg viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="6" fill="#1c1917"/><path fill="#faf7f2" d="M15 6h2v5h5v2h-5v13h-2V13h-5V11h5z"/><circle cx="16" cy="16" r="11" fill="none" stroke="#b45309" stroke-width="2"/></svg><span class="cap"><b>●</b> quarkusdoctor.github.io</span>',
 ishpata:'<img class="ph" data-asset="ig-gabin-jaba.jpg" src="" alt=""><span class="cap" style="background:rgba(0,0,0,.55);color:#fff;padding:4px 8px">ishpatanews.tv — live ●</span>'};
(function(){var preview=document.getElementById('preview-home'),workRows=document.getElementById('work-rows');
  var px=mx,py=my,rot=0,shown=false;
  document.querySelectorAll('#work-rows .row').forEach(function(row){
    row.addEventListener('mouseenter',function(e){
      preview.innerHTML=icons[row.dataset.preview]||'';
      preview.classList.add('show');shown=true;px=mx=e.clientX;py=my=e.clientY;
      workRows.classList.add('dimming');});
    row.addEventListener('mouseleave',function(){
      preview.classList.remove('show');shown=false;workRows.classList.remove('dimming');});});
  (function loop(){var dx=mx-px,dy=my-py;px+=dx*.11;py+=dy*.11;
    var tr=shown?Math.max(-9,Math.min(9,dx*.16)):0;rot+=(tr-rot)*.09;
    preview.style.transform='translate('+(px-170)+'px,'+(py-126)+'px) rotate('+rot.toFixed(2)+'deg) scale('+(shown?1:.86)+')';
    requestAnimationFrame(loop);})();})();
(function(){var preview=document.getElementById('preview-inner');
  var pvIcon=preview.querySelector('.pv-icon'),pvName=preview.querySelector('.pv-name'),pvMeta=preview.querySelector('.pv-meta');
  var px=0,py=0,tilt=0,on=false;
  document.querySelectorAll('#projIndex .row').forEach(function(row){
    row.addEventListener('mouseenter',function(){
      pvIcon.innerHTML=row.querySelector('.row-icon').innerHTML;
      pvName.textContent=row.dataset.pvName;pvMeta.textContent=row.dataset.pvMeta;
      on=true;preview.classList.add('show');});
    row.addEventListener('mouseleave',function(){on=false;preview.classList.remove('show');});});
  (function loop(){px+=(mx-px)*0.11;py+=(my-py)*0.11;
    var target=Math.max(-7,Math.min(7,(mx-px)*0.06));tilt+=(target-tilt)*0.08;
    preview.style.left=px+'px';preview.style.top=py+'px';
    preview.style.transform='translate(-50%,-58%) rotate('+(-3+tilt)+'deg) scale('+(on?1:0.92)+')';
    requestAnimationFrame(loop);})();})();

/* labelled cursor */
if(fine&&!reduced){
  var cursor=document.getElementById('cursor'),label=document.getElementById('cursor-label');
  var cx=mx,cy=my;
  (function cloop(){cx+=(mx-cx)*.22;cy+=(my-cy)*.22;
    var half=cursor.offsetWidth/2;
    cursor.style.transform='translate('+(cx-half)+'px,'+(cy-half)+'px)';
    requestAnimationFrame(cloop);})();
  document.querySelectorAll('[data-cursor]').forEach(function(el){
    el.addEventListener('mouseenter',function(){label.textContent=el.dataset.cursor;cursor.classList.add('big');});
    el.addEventListener('mouseleave',function(){cursor.classList.remove('big');});});
  document.querySelectorAll('a,button').forEach(function(el){
    if(el.hasAttribute('data-cursor'))return;
    el.addEventListener('mouseenter',function(){cursor.classList.add('mini');});
    el.addEventListener('mouseleave',function(){cursor.classList.remove('mini');});});
  document.addEventListener('mousedown',function(){cursor.classList.add('press');});
  document.addEventListener('mouseup',function(){cursor.classList.remove('press');});
}else{document.getElementById('cursor').style.display='none';}

/* magnetic buttons */
if(fine&&!reduced)document.querySelectorAll('.magnetic').forEach(function(el){
  el.addEventListener('mousemove',function(e){var r=el.getBoundingClientRect();
    el.style.transform='translate('+((e.clientX-r.left-r.width/2)*.16)+'px,'+((e.clientY-r.top-r.height/2)*.3)+'px)';});
  el.addEventListener('mouseleave',function(){el.style.transform='';});});

/* photos index: data fetched from /photos.json (synced from Instagram) */
var PHOTOS=[];
function renderPhotos(){
var host=document.getElementById('photoYears');
var years=[];PHOTOS.forEach(function(p){if(years.indexOf(p.year)<0)years.push(p.year);});
var fig=0;
years.forEach(function(year){
  var items=PHOTOS.filter(function(p){return p.year===year;});
  var block=document.createElement('div');block.className='year-block';
  var rail=document.createElement('div');rail.className='year-rail';
  rail.innerHTML='<div class="yr">'+year+'<i>.</i></div><span class="mono">'+items.length+(items.length===1?' photo':' photos')+'</span><div class="bar"><i style="width:'+Math.round(items.length/42*100)+'%"></i></div>';
  var grid=document.createElement('div');grid.className='photo-grid';
  items.forEach(function(p,pi){
    fig++;var idx=PHOTOS.indexOf(p);
    var f=document.createElement('figure');f.className='photo'+(pi===0?' featured':'');
    var label='P.'+(fig<10?'0':'')+fig;
    f.innerHTML='<button class="photo-btn" type="button" data-cursor="Zoom" data-fig="'+label+'" aria-label="View larger photo: '+p.title.replace(/"/g,'&quot;')+'"><img src="'+p.img+'" alt="'+p.alt.replace(/"/g,'&quot;')+'" width="'+p.w+'" height="'+p.h+'" loading="lazy" decoding="async"><span class="cap-overlay">'+p.title+'</span></button>'+
      '<figcaption><span class="pt">'+p.title+'</span><span class="pm">'+p.meta+(p.link?' · <a href="'+p.link+'" target="_blank" rel="noopener" aria-label="Open on Instagram">IG ↗</a>':'')+'</span></figcaption>';
    f.querySelector('.photo-btn').addEventListener('click',function(){openLb(PHOTOS,idx);});
    grid.appendChild(f);});
  block.id='year-'+year;block.dataset.year=year;
  block.appendChild(rail);block.appendChild(grid);host.appendChild(block);});
var jump=document.getElementById('yearJump');
years.forEach(function(year){
  var b=document.createElement('button');b.type='button';b.textContent=year;b.dataset.year=year;
  b.addEventListener('click',function(){var el=document.getElementById('year-'+year);
    if(el)el.scrollIntoView({behavior:reduced?'auto':'smooth',block:'start'});});
  jump.appendChild(b);});
if('IntersectionObserver' in window){
  var yio=new IntersectionObserver(function(es){es.forEach(function(e){
    if(e.isIntersecting){
      document.querySelectorAll('.year-block').forEach(function(x){x.classList.toggle('active',x===e.target);});
      jump.querySelectorAll('button').forEach(function(b){b.classList.toggle('on',b.dataset.year===e.target.dataset.year);});}});
  },{rootMargin:'-30% 0px -55% 0px'});
  document.querySelectorAll('.year-block').forEach(function(el){yio.observe(el);});}
/* cursor labels for dynamically built photo buttons */
if(fine&&!reduced){var cur=document.getElementById('cursor'),lab=document.getElementById('cursor-label');
  document.querySelectorAll('.photo-btn[data-cursor]').forEach(function(el){
    el.addEventListener('mouseenter',function(){lab.textContent='Zoom';cur.classList.add('big');});
    el.addEventListener('mouseleave',function(){cur.classList.remove('big');});});}

}
if(document.getElementById('photoYears')){
  fetch('/photos/index.json').then(function(r){return r.json();}).then(function(years){return Promise.all(years.map(function(y){return fetch('/photos/'+y+'.json').then(function(r){return r.json();});}));}).then(function(parts){PHOTOS=[].concat.apply([],parts);renderPhotos();}).catch(function(){});
}
/* unified lightbox (home mosaic + photos index) */
var lb=document.getElementById('lightbox'),lbImg=document.getElementById('lbImg'),
    lbTitle=document.getElementById('lbTitle'),lbMeta=document.getElementById('lbMeta'),
    lbLink=document.getElementById('lbLink'),lbIdx=0,lbList=PHOTOS,lbFocus=null;
function showLb(){var p=lbList[lbIdx];
  lbImg.classList.add('swap');lbImg.src=p.img||(window.__personal&&p.asset?window.__personal[p.asset]:'');lbImg.alt=p.alt;
  if(lbImg.complete)lbImg.classList.remove('swap');
  else lbImg.onload=function(){lbImg.classList.remove('swap');};
  lbTitle.textContent=p.title;lbMeta.textContent=p.meta?'· '+p.meta:'';
  document.getElementById('lbCount').textContent='P.'+(lbIdx+1<10?'0':'')+(lbIdx+1)+' / '+lbList.length+(p.year?' · '+p.year:'');
  document.getElementById('lbProgress').style.width=((lbIdx+1)/lbList.length*100)+'%';
  [1,-1].forEach(function(d){var n=lbList[(lbIdx+d+lbList.length)%lbList.length];var im=new Image();im.src=n.img;});
  if(p.link){lbLink.href=p.link;lbLink.textContent='Open on Instagram ↗';lbLink.target='_blank';lbLink.style.display='';}
  else{lbLink.href='/photos/';lbLink.textContent='All photos →';lbLink.removeAttribute('target');lbLink.style.display='';}}
function openLb(list,i){lbList=list;lbIdx=i;lbFocus=document.activeElement;showLb();
  lb.classList.add('on');document.body.style.overflow='hidden';
  document.getElementById('lbClose').focus();}
function closeLb(){lb.classList.remove('on');document.body.style.overflow='';
  if(lbFocus&&lbFocus.focus)lbFocus.focus();}
document.getElementById('lbClose').addEventListener('click',closeLb);
document.getElementById('lbPrev').addEventListener('click',function(){lbIdx=(lbIdx-1+lbList.length)%lbList.length;showLb();});
document.getElementById('lbNext').addEventListener('click',function(){lbIdx=(lbIdx+1)%lbList.length;showLb();});
lbLink.addEventListener('click',function(){if(!lbList[lbIdx].link)closeLb();});
lb.addEventListener('click',function(e){if(e.target===lb)closeLb();});
var touchX=null;
lb.addEventListener('touchstart',function(e){touchX=e.changedTouches[0].clientX;},{passive:true});
lb.addEventListener('touchend',function(e){if(touchX===null)return;
  var dx=e.changedTouches[0].clientX-touchX;touchX=null;
  if(Math.abs(dx)>48){lbIdx=(lbIdx+(dx<0?1:-1)+lbList.length)%lbList.length;showLb();}},{passive:true});
document.addEventListener('keydown',function(e){
  if(!lb.classList.contains('on'))return;
  if(e.key==='Escape')closeLb();
  if(e.key==='ArrowLeft')document.getElementById('lbPrev').click();
  if(e.key==='ArrowRight')document.getElementById('lbNext').click();});
var homePhotos=Array.prototype.slice.call(document.querySelectorAll('.ph-btn')).map(function(b){
  var im=b.querySelector('img');
  return {img:im.getAttribute('src'),alt:im.alt,title:b.dataset.cap,meta:'',link:'',asset:im.getAttribute('data-asset')};});
document.querySelectorAll('.ph-btn').forEach(function(b,i){
  b.addEventListener('click',function(){openLb(homePhotos,i);});});

/* copy email */
document.getElementById('copy-mail').addEventListener('click',function(){
  var btn=this,mail='ishpata@hotmail.com';
  function done(){btn.textContent='Copied ✓';setTimeout(function(){btn.textContent='Copy email';},1700);}
  if(navigator.clipboard&&navigator.clipboard.writeText){
    navigator.clipboard.writeText(mail).then(done).catch(function(){btn.textContent=mail;});
  }else{var ta=document.createElement('textarea');ta.value=mail;document.body.appendChild(ta);
    ta.select();try{document.execCommand('copy');done();}catch(e){btn.textContent=mail;}
    ta.remove();}});

/* giant footer letters */
(function(){var g=document.getElementById('giant'),name='Feroz Shah';
  g.innerHTML=name.split('').map(function(c,i){
    return '<span style="--i:'+i+'">'+(c===' '?'&nbsp;':c)+'</span>';}).join('');})();

/* home motion: band, journey dot, marquee skew, parallax, hero drift, footer crop */
(function(){
  var band=document.getElementById('band'),bimg=document.getElementById('band-img');
  var photos=Array.prototype.slice.call(document.querySelectorAll('.ph-btn img'));
  var mq=document.querySelector('.marquee'),lastY=scrollY,skew=0;
  if('IntersectionObserver' in window&&band){
    new IntersectionObserver(function(es){es.forEach(function(en){
      if(en.isIntersecting)en.target.classList.add('in');});},{threshold:.18}).observe(band);
  }else if(band)band.classList.add('in');
  var lines=document.querySelectorAll('.name .line .inner');
  var sections=Array.prototype.slice.call(document.querySelectorAll('section.idx'));
  var giant=document.getElementById('giant');
  function frame(){var vh=innerHeight,y=scrollY;
    if(current==='home'&&band&&bimg){
      var r=band.getBoundingClientRect(),p=(vh-r.top)/(vh+r.height);
      p=Math.max(0,Math.min(1,p));
      if(!reduced){bimg.style.transform='translateY('+((p-.5)*-56)+'px) scale(1.06)';
        bimg.style.filter='grayscale('+(1-p).toFixed(3)+') contrast(1.04)';}}
    if(!reduced&&current==='home'){
      photos.forEach(function(im){var pr=im.parentElement.getBoundingClientRect();
        if(pr.bottom<0||pr.top>vh)return;
        var pp=(vh-pr.top)/(vh+pr.height);
        im.style.transform='translateY('+((pp-.5)*-22)+'px) scale(1.08)';});
      var dy=y-lastY;lastY=y;
      var target=Math.max(-2.2,Math.min(2.2,dy*.045));skew+=(target-skew)*.08;
      if(mq)mq.style.transform='skewY('+skew.toFixed(3)+'deg)';
      var d=Math.min(46,y*.07);
      if(lines[0])lines[0].style.transform='translateX('+(-d)+'px)';
      if(lines[1])lines[1].style.transform='translateX('+d+'px)';
      sections.forEach(function(sec){var r2=sec.getBoundingClientRect();
        if(r2.bottom<0||r2.top>vh)return;
        var off=((r2.top+r2.height/2)-vh/2)*-.055;
        sec.style.setProperty('--gy',Math.max(-70,Math.min(70,off)).toFixed(1)+'px');});
    }
    if(giant&&!reduced){var gr=giant.getBoundingClientRect(),gp=(vh-gr.top)/(vh+gr.height);
      gp=Math.max(0,Math.min(1,gp));
      giant.style.setProperty('--gp',(28+gp*44).toFixed(1)+'%');}
    requestAnimationFrame(frame);}
  requestAnimationFrame(frame);
  var journey=document.getElementById('journey'),dot=document.getElementById('j-dot');
  var path=journey?journey.querySelector('.j-line'):null;
  if(path&&dot&&path.getTotalLength){
    var len=path.getTotalLength(),started=false;
    function travel(){
      if(reduced){var e=path.getPointAtLength(len);
        dot.style.left=(e.x/1200*100)+'%';dot.style.top=(e.y/118*100)+'%';return;}
      var t0=performance.now(),dur=2100;
      (function step(t){var p=Math.min(1,(t-t0)/dur),
          e2=p<.5?2*p*p:1-Math.pow(-2*p+2,2)/2;
        var pt=path.getPointAtLength(len*e2);
        dot.style.left=(pt.x/1200*100)+'%';dot.style.top=(pt.y/118*100)+'%';
        if(p<1)requestAnimationFrame(step);})(t0);}
    if('IntersectionObserver' in window){
      new IntersectionObserver(function(es){es.forEach(function(en){
        if(en.isIntersecting&&!started){started=true;travel();}});},{threshold:.35}).observe(journey);
    }else travel();}
})();

show(PAGE);onScroll();

})();
}
