// @ts-nocheck
/* Flagship interactions, ported from the approved design. PAGE is the current route name. */
export function initSite(PAGE: string) {
/* initSite re-runs on every soft navigation; cancel rAF loops from the
   previous page or they accumulate forever (CPU/battery leak). */
var _raf=window.__fsRaf||{};Object.keys(_raf).forEach(function(k){cancelAnimationFrame(_raf[k]);});
/* one id per named loop (was an array that grew by one entry per frame) */
window.__fsRaf={};

(function(){
"use strict";
var reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
var fine=matchMedia('(hover:hover) and (pointer:fine)').matches;
var PAGES=['home','projects','blog','photos','about'];
var TITLES={home:'Feroz Shah — Software & DevOps Engineer',projects:'Projects — Feroz Shah',about:'About — Feroz Shah',blog:'Blog — Feroz Shah',photos:'Photos — Feroz Shah'};
var LABELS={home:'Home',projects:'Projects',about:'About',blog:'Blog',photos:'Photos'};
var current=PAGE;

/* theme (persisted, as before) */
var themeBtn=document.getElementById('theme'),themeColor=document.getElementById('themeColor');
function isDark(){var t=document.documentElement.dataset.theme;
  if(t)return t==='dark';
  return true; /* dark is the default theme */}
function syncTheme(){var d=isDark();themeBtn.textContent=d?'☀':'☾';
  themeBtn.setAttribute('aria-pressed',d?'true':'false');
  themeBtn.setAttribute('aria-label',d?'Switch to light theme':'Switch to dark theme');
  if(themeColor)themeColor.content=d?'#101010':'#f2f2ef';}
if(themeBtn&&!themeBtn.dataset.bound){themeBtn.dataset.bound='1';themeBtn.addEventListener('click',function(){
  var d=!isDark();document.documentElement.dataset.theme=d?'dark':'light';
  try{localStorage.setItem('fs-theme',d?'dark':'light');}catch(e){}
  syncTheme();
});}
syncTheme();

/* personal images: 1.57 MB data-URI map — defer until footer giant nears
   viewport or a mosaic tile needs it, instead of every page load. */
var loadPersonal=function(){if(window.__personalP)return window.__personalP;
window.__personalP=fetch('/personal.json').then(function(r){return r.json();}).then(function(map){
  window.__personal=map;
  document.querySelectorAll('.giant span').forEach(function(s){
    if(map['ig-gabin-jaba.jpg'])s.style.backgroundImage='url('+map['ig-gabin-jaba.jpg']+')';});
}).catch(function(){});return window.__personalP;};
window.__loadPersonal=loadPersonal;
(function(){var g=document.getElementById('giant');if(!g)return;
 if('IntersectionObserver' in window){var gio=new IntersectionObserver(function(es){if(es[0].isIntersecting){loadPersonal();gio.disconnect();}},{rootMargin:'600px'});gio.observe(g);}
 else loadPersonal();})();

/* loader — home landing only */
(function(){var loader=document.getElementById('loader'),count=document.getElementById('load-count');
  if(!loader)return;
  var seen=false;try{seen=sessionStorage.getItem('fs-loader')==='1';sessionStorage.setItem('fs-loader','1');}catch(e){}
  if(reduced||PAGE!=='home'||seen){loader.style.display='none';return;}
  var t0=performance.now(),dur=680;
  (function step(t){var p=Math.min(1,(t-t0)/dur),e=1-Math.pow(1-p,3);
    count.innerHTML=Math.round(e*100)+'<small>%</small>';
    if(p<1)requestAnimationFrame(step);
    else{loader.classList.add('done');setTimeout(function(){loader.style.display='none';},950);}})(t0);
  loader.addEventListener('click',function(){loader.classList.add('done');});
})();

/* year + years shipping */
var yearEl=document.getElementById('year');if(yearEl)yearEl.textContent=new Date().getFullYear();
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
if(!window.__fsScroll){window.__fsScroll=1;document.addEventListener('scroll',function(){try{onScroll()}catch(e){}},{passive:true});}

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
setTimeout(function(){document.querySelectorAll('.reveal,.rows').forEach(function(el){
  var r=el.getBoundingClientRect();if(r.top<innerHeight)el.classList.add('in');});},1200);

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
  /* unknown page (404): no nav item is current, keep its own title */
  var known=PAGES.indexOf(name)>-1;
  current=name;
  PAGES.forEach(function(p){
    var _el=document.getElementById('page-'+p);if(_el)_el.classList.toggle('on',p===name);});
  document.querySelectorAll('header nav a[data-nav]').forEach(function(a){
    if(a.dataset.nav===name)a.setAttribute('aria-current','page');
    else a.removeAttribute('aria-current');});
  /* next-page Link label/href rendered by SiteFooter via usePathname */
  if(known)document.title=TITLES[name];
  if(known&&name!=='home'&&ind)ind.textContent=LABELS[name];
  if(name==='home'&&ind&&!anchor)ind.textContent='00 / 05';
  if(!known&&ind)ind.textContent='404';
  if(known)countUp(name);
  onScroll();
}

/* internal navigation is next/link (client-side); no location.href router */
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
    var pv=document.getElementById('preview-inner');if(pv)pv.classList.remove('show');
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

/* home experience: expand rows (delegated, bind-once — survives soft nav;
   whole row incl. the + toggles, keyboard Enter/Space too) */
if(!window.__fsExp){window.__fsExp=1;
  var toggleExp=function(row){
    var item=row.closest('.exp-item');if(!item)return;
    var open=item.classList.toggle('open');
    row.setAttribute('aria-expanded',open?'true':'false');
    var det=item.querySelector('.exp-detail');if(det)det.setAttribute('aria-hidden',open?'false':'true');
    row.dataset.cursor=open?'Close −':'Open +';
    var lbl=document.getElementById('cursor-label');
    var cur=document.getElementById('cursor');
    if(lbl&&cur&&cur.classList.contains('big'))lbl.textContent=row.dataset.cursor;};
  document.addEventListener('click',function(e){
    var row=e.target.closest&&e.target.closest('#exp-rows .exp-item .row');
    if(row)toggleExp(row);});
  document.addEventListener('keydown',function(e){
    if(e.key!=='Enter'&&e.key!==' ')return;
    var row=e.target.closest&&e.target.closest('#exp-rows .exp-item .row');
    if(row){e.preventDefault();toggleExp(row);}});}

/* about: tap figures for colour */
document.querySelectorAll('#page-about .side figure,#page-about .chapter figure').forEach(function(f){
  f.addEventListener('click',function(){f.classList.toggle('colour');});});

/* floating previews (home work + projects index) */
/* Shared pointer position on window: initSite re-runs on soft nav, and a
   bind-once listener closing over per-init mx/my froze the cursor disc at
   its pre-navigation spot while CSS kept the native cursor hidden. */
var pos=window.__fsPos||(window.__fsPos={x:innerWidth/2,y:innerHeight/2,seen:false});
var mx=pos.x,my=pos.y;
if(!window.__fsMouse){window.__fsMouse=1;document.addEventListener('pointermove',function(e){if(e.pointerType&&e.pointerType!=='mouse')return;pos.x=e.clientX;pos.y=e.clientY;pos.seen=true;},{passive:true});}
var icons={
 migrax:'<svg viewBox="0 0 64 64" aria-hidden="true"><rect x="0.75" y="0.75" width="62.5" height="62.5" rx="14" fill="#1c1c1c" stroke="#ffffff" stroke-opacity="0.14" stroke-width="1.5"/><rect x="9" y="41" width="22" height="13" rx="3.5" fill="#ffffff" fill-opacity="0.35"/><rect x="21" y="26" width="22" height="13" rx="3.5" fill="#ffffff" fill-opacity="0.7"/><rect x="33" y="11" width="22" height="13" rx="3.5" fill="#fbbf24"/></svg><span class="cap"><b>●</b> migrax.org — open source</span>',
 doctor:'<svg viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="6" fill="#1c1917"/><path fill="#faf7f2" d="M15 6h2v5h5v2h-5v13h-2V13h-5V11h5z"/><circle cx="16" cy="16" r="11" fill="none" stroke="#b45309" stroke-width="2"/></svg><span class="cap"><b>●</b> quarkusdoctor.github.io</span>',
 ishpata:'<img class="ph" data-asset="ig-gabin-jaba.jpg" src="" alt=""><span class="cap" style="background:rgba(0,0,0,.55);color:#fff;padding:4px 8px">ishpatanews.tv — live ●</span>'};
(function(){var preview=document.getElementById('preview-home'),workRows=document.getElementById('work-rows'); if(!preview||!fine)return;
  var px=mx,py=my,rot=0,shown=false;
  document.querySelectorAll('#work-rows .row').forEach(function(row){
    row.addEventListener('mouseenter',function(e){
      var _h=icons[row.dataset.preview]||'';if(preview.dataset.h!==row.dataset.preview){preview.dataset.h=row.dataset.preview;preview.innerHTML=_h;}
      preview.classList.add('show');shown=true;px=pos.x=e.clientX;py=pos.y=e.clientY;pos.seen=true;
      workRows.classList.add('dimming');});
    row.addEventListener('mouseleave',function(){
      preview.classList.remove('show');shown=false;workRows.classList.remove('dimming');});});
  (function loop(){var dx=pos.x-px,dy=pos.y-py;px+=dx*.11;py+=dy*.11;
    var tr=shown?Math.max(-9,Math.min(9,dx*.16)):0;rot+=(tr-rot)*.09;
    preview.style.transform='translate('+(px-170)+'px,'+(py-126)+'px) rotate('+rot.toFixed(2)+'deg) scale('+(shown?1:.86)+')';
    window.__fsRaf.previewHome=requestAnimationFrame(loop);})();})();
(function(){var preview=document.getElementById('preview-inner'); if(!preview||!fine)return;
  var pvIcon=preview.querySelector('.pv-icon'),pvName=preview.querySelector('.pv-name'),pvMeta=preview.querySelector('.pv-meta');
  var px=0,py=0,tilt=0,on=false;
  document.querySelectorAll('#projIndex .row').forEach(function(row){
    row.addEventListener('mouseenter',function(){
      if(row.classList.contains('open'))return;
      pvIcon.innerHTML=row.querySelector('.row-icon').innerHTML;
      pvName.textContent=row.dataset.pvName;pvMeta.textContent=row.dataset.pvMeta;
      on=true;preview.classList.add('show');});
    row.addEventListener('mouseleave',function(){on=false;preview.classList.remove('show');});});
  (function loop(){px+=(pos.x-px)*0.11;py+=(pos.y-py)*0.11;
    var target=Math.max(-7,Math.min(7,(pos.x-px)*0.06));tilt+=(target-tilt)*0.08;
    preview.style.left=px+'px';preview.style.top=py+'px';
    preview.style.transform='translate(-50%,-58%) rotate('+(-3+tilt)+'deg) scale('+(on?1:0.92)+')';
    window.__fsRaf.previewInner=requestAnimationFrame(loop);})();})();

/* labelled cursor: 1:1 tracking, native cursor hidden only while disc live */
(function(){
  var cursor=document.getElementById('cursor'),label=document.getElementById('cursor-label');
  if(!cursor)return;
  if(!fine||reduced){cursor.style.display='none';document.documentElement.classList.remove('has-cursor');return;}
  cursor.style.display='';
  function place(){cursor.style.transform='translate3d('+pos.x+'px,'+pos.y+'px,0) translate(-50%,-50%)';}
  function show(){place();cursor.classList.add('on');document.documentElement.classList.add('has-cursor');}
  function hide(){cursor.classList.remove('on','big','mini','press');document.documentElement.classList.remove('has-cursor');}
  if(pos.seen)show();
  /* document/window listeners: bind once (initSite re-runs on every soft
     navigation and #cursor lives in the root layout, so it is the same node) */
  if(!window.__fsCursor){window.__fsCursor=1;
  document.addEventListener('pointermove',function(e){
    if(e.pointerType&&e.pointerType!=='mouse'){hide();return;}
    pos.x=e.clientX;pos.y=e.clientY;pos.seen=true;show();
  },{passive:true});
  document.addEventListener('scroll',function(){cursor.classList.remove('big','mini');},{passive:true});
  document.addEventListener('pointerdown',function(e){if(!e.pointerType||e.pointerType==='mouse')cursor.classList.add('press');});
  document.addEventListener('pointerup',function(){cursor.classList.remove('press');});
  document.documentElement.addEventListener('mouseleave',hide);
  window.addEventListener('blur',hide);
  document.addEventListener('visibilitychange',function(){if(document.hidden)hide();});
  }
  /* per-element listeners: header/footer nodes survive navigation, so mark them */
  document.querySelectorAll('[data-cursor]').forEach(function(el){
    if(el.dataset.cb)return;el.dataset.cb='1';
    el.addEventListener('mouseenter',function(){if(label)label.textContent=el.dataset.cursor;cursor.classList.add('big');});
    el.addEventListener('mouseleave',function(){cursor.classList.remove('big');});});
  document.querySelectorAll('a,button').forEach(function(el){
    if(el.hasAttribute('data-cursor')||el.dataset.cb)return;el.dataset.cb='1';
    el.addEventListener('mouseenter',function(){cursor.classList.add('mini');});
    el.addEventListener('mouseleave',function(){cursor.classList.remove('mini');});});
})();

/* magnetic buttons */
if(fine&&!reduced)document.querySelectorAll('.magnetic').forEach(function(el){
  el.addEventListener('mousemove',function(e){var r=el.getBoundingClientRect();
    el.style.transform='translate('+((e.clientX-r.left-r.width/2)*.16)+'px,'+((e.clientY-r.top-r.height/2)*.3)+'px)';});
  el.addEventListener('mouseleave',function(){el.style.transform='';});});

var PHOTOS=[]; /* photos grid: PhotosGallery component */
/* unified lightbox (home mosaic + photos index)
   Delegated, bind-once handlers + fresh DOM lookups + window state:
   initSite re-runs on every soft navigation and page DOM is replaced,
   so per-init element bindings and captured photo lists went stale and
   mosaic clicks did nothing. Everything below resolves at event time. */
var lbState=window.__fsLb||(window.__fsLb={list:PHOTOS,idx:0,focus:null});
function lbEl(id){return document.getElementById(id);}
function resolveSrc(p){
  /* Tile img src at click time is the data-URI fallback once SiteImage
     has swapped it in; /images/<asset> 404s for personal photos (only
     hero.png is committed), so it must be the last resort, not first. */
  if(p.img&&p.img.indexOf('data:')===0)return p.img;
  if(window.__personal&&p.asset&&window.__personal[p.asset])return window.__personal[p.asset];
  if(p.asset&&window.__loadPersonal)window.__loadPersonal().then(function(){showLb();});
  return p.img||(p.asset?'/images/'+p.asset:'');}
function showLb(){var p=lbState.list[lbState.idx];if(!p)return;
  var lbImg=lbEl('lbImg');if(!lbImg)return;
  var src=resolveSrc(p);
  lbImg.alt=p.alt||'';
  /* next/image srcset would override a plain .src assignment */
  lbImg.removeAttribute('srcset');lbImg.removeAttribute('sizes');
  if(src&&lbImg.getAttribute('src')!==src){
    lbImg.classList.add('swap');
    var clear=function(){lbImg.classList.remove('swap');};
    lbImg.onload=clear;lbImg.onerror=clear;setTimeout(clear,800);
    lbImg.src=src;
    if(lbImg.complete&&lbImg.naturalWidth)clear();
  }else lbImg.classList.remove('swap');
  var t=lbEl('lbTitle'),m=lbEl('lbMeta'),c=lbEl('lbCount'),
      pr=lbEl('lbProgress'),lk=lbEl('lbLink');
  if(t)t.textContent=p.title||'';
  if(m)m.textContent=p.meta?'· '+p.meta:'';
  if(c)c.textContent='P.'+(lbState.idx+1<10?'0':'')+(lbState.idx+1)+' / '+lbState.list.length+(p.year?' · '+p.year:'');
  if(pr)pr.style.width=((lbState.idx+1)/lbState.list.length*100)+'%';
  [1,-1].forEach(function(d){var n=lbState.list[(lbState.idx+d+lbState.list.length)%lbState.list.length];
    if(n){var im=new Image();im.src=resolveSrc(n);}});
  if(lk){if(p.link){lk.href=p.link;lk.textContent='Open on Instagram ↗';lk.target='_blank';}
    else{lk.href='/photos/';lk.textContent='All photos →';lk.removeAttribute('target');}
    lk.style.display='';}}
function openLb(list,i){lbState.list=list;lbState.idx=i;lbState.focus=document.activeElement;
  var lb=lbEl('lightbox');
  /* Open first: a showLb error must never veto the preview appearing. */
  try{if(lb)lb.classList.add('on');document.body.style.overflow='hidden';}
  finally{try{showLb();}catch(e){if(window.console)console.warn('lightbox',e);}}
  var cl=lbEl('lbClose');if(cl)cl.focus();}
function closeLb(){var lb=lbEl('lightbox');if(lb)lb.classList.remove('on');
  document.body.style.overflow='';
  if(lbState.focus&&lbState.focus.focus)lbState.focus.focus();}
function stepLb(d){if(!lbState.list.length)return;
  lbState.idx=(lbState.idx+d+lbState.list.length)%lbState.list.length;showLb();}
function mosaicPhotos(){
  return Array.prototype.slice.call(document.querySelectorAll('.ph-btn')).map(function(b){
    var im=b.querySelector('img');
    return {img:im?im.getAttribute('src'):'',alt:im?im.alt:'',
      title:b.dataset.cap||'',meta:'',link:'',
      asset:im?im.getAttribute('data-asset'):null};});}
if(!window.__fsLbBound){window.__fsLbBound=1;
  var swipeClickUntil=0;
  document.addEventListener('click',function(e){
    if(Date.now()<swipeClickUntil)return;
    var t=e.target;
    var btn=t&&t.closest?t.closest('.ph-btn'):null;
    if(btn){var list=mosaicPhotos();
      var i=Array.prototype.indexOf.call(document.querySelectorAll('.ph-btn'),btn);
      openLb(list,Math.max(0,i));return;}
    if(t&&t.closest&&t.closest('#lbClose')){closeLb();return;}
    if(t&&t.closest&&t.closest('#lbPrev')){stepLb(-1);return;}
    if(t&&t.closest&&t.closest('#lbNext')){stepLb(1);return;}
    if(t&&t.id==='lightbox'){closeLb();return;}
    if(t&&t.closest&&t.closest('#lbLink')){
      var cur=lbState.list[lbState.idx];if(!cur||!cur.link)closeLb();}
  });
  /* preload viewer image on hover/focus so first open is instant */
  var pre=function(e){var b=e.target&&e.target.closest?e.target.closest('.ph-btn'):null;
    if(!b)return;var im=b.querySelector('img');if(!im)return;
    var src=resolveSrc({img:im.getAttribute('src'),asset:im.getAttribute('data-asset')});
    if(src){var p=new Image();p.src=src;}};
  document.addEventListener('mouseenter',pre,true);
  document.addEventListener('focusin',pre);
  /* Swipe/drag in the viewer: left = next, right = previous. Pointer
     Events cover phone touch, desktop mouse drag and pen in one path
     (touch-only handlers left desktop drag dead). Only a clearly
     horizontal primary-pointer drag counts; drags starting on
     buttons/links/video are left alone so taps, clicks and any
     controls keep working, and vertical movement never steps. */
  var dragStart=null;
  document.addEventListener('pointerdown',function(e){
    var t=e.target,lb=lbEl('lightbox');
    if(!lb||!lb.classList.contains('on')||!e.isPrimary||
       (e.pointerType==='mouse'&&e.button!==0)||
       !t||!t.closest||!t.closest('#lightbox')||
       t.closest('video,button,a,input,select,textarea')){dragStart=null;return;}
    dragStart={x:e.clientX,y:e.clientY,id:e.pointerId};},{passive:true});
  document.addEventListener('pointerup',function(e){
    var start=dragStart;dragStart=null;
    if(!start||start.id!==e.pointerId)return;
    var dx=e.clientX-start.x,dy=e.clientY-start.y;
    if(Math.abs(dx)>=48&&Math.abs(dx)>=Math.abs(dy)*1.5){
      /* swallow the click that ends the drag (backdrop close) */
      swipeClickUntil=Date.now()+400;
      stepLb(dx<0?1:-1);}},{passive:true});
  document.addEventListener('pointercancel',function(){dragStart=null;},{passive:true});
  /* native image drag would hijack the mouse drag */
  document.addEventListener('dragstart',function(e){
    var t=e.target;
    if(t&&t.closest&&t.closest('#lightbox'))e.preventDefault();});
  document.addEventListener('keydown',function(e){
    var lb=lbEl('lightbox');if(!lb||!lb.classList.contains('on'))return;
    if(e.key==='Escape')closeLb();
    if(e.key==='Tab'){var f=Array.prototype.filter.call(lb.querySelectorAll('a[href],button,video[controls]'),function(x){return x.offsetParent!==null;});
      if(f.length){var first=f[0],last=f[f.length-1];
        if(!lb.contains(document.activeElement)){e.preventDefault();first.focus();}
        else if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus();}
        else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus();}}}
    if(e.key==='ArrowLeft')stepLb(-1);
    if(e.key==='ArrowRight')stepLb(1);});
}

/* back to top (was a dead button — no handler anywhere) */
var _topBtn=document.getElementById('top-btn');
if(_topBtn&&!_topBtn.dataset.bound){_topBtn.dataset.bound='1';
 _topBtn.addEventListener('click',function(){window.scrollTo({top:0,behavior:reduced?'auto':'smooth'});});}

/* copy email */
var _b_copy_mail=document.getElementById('copy-mail');if(_b_copy_mail&&!_b_copy_mail.dataset.bound){_b_copy_mail.dataset.bound='1';_b_copy_mail.addEventListener('click',function(){
  var btn=this,mail='ishpata@hotmail.com';
  var state=btn.querySelector('.copy-state');
  function done(){if(state){state.textContent='Copied ✓';setTimeout(function(){state.textContent='Copy ↗';},1700);}}
  if(navigator.clipboard&&navigator.clipboard.writeText){
    navigator.clipboard.writeText(mail).then(done).catch(function(){if(state)state.textContent=mail;});
  }else{var ta=document.createElement('textarea');ta.value=mail;document.body.appendChild(ta);
    ta.select();try{document.execCommand('copy');done();}catch(e){if(state)state.textContent=mail;}
    ta.remove();}});}

/* giant footer letters */
(function(){var g=document.getElementById('giant'),name='Feroz Shah';
  if(!g.children.length)g.innerHTML=name.split('').map(function(c,i){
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
    window.__fsRaf.frame=requestAnimationFrame(frame);}
  window.__fsRaf.frame=requestAnimationFrame(frame);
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
