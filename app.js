'use strict';
const $ = selector => document.querySelector(selector);
const $$ = selector => Array.from(document.querySelectorAll(selector));
const svg = {
  paper:'<path d="M6 2h8l4 4v15H6zM14 2v5h4M9 12h6m-6 4h5"/>',
  code:'<path d="m8 6-6 6 6 6m8-12 6 6-6 6m-3-16-2 20"/>',
  expand:'<path d="M9 3H3v6m12-6h6v6M3 15v6h6m6 0h6v-6"/>',
  slide:'<path d="m8 7-5 5 5 5m8-10 5 5-5 5"/>',plus:'<path d="M12 4v16M4 12h16"/>',minus:'<path d="M4 12h16"/>',
  play:'<path d="m7 4 13 8-13 8Z" fill="currentColor" stroke="none"/>',pause:'<path d="M8 4v16m8-16v16" stroke-width="3"/>'
};
function icon(name){return '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">'+svg[name]+'</svg>';}
$$('[data-icon]').forEach(el=>el.replaceWith(document.createRange().createContextualFragment(icon(el.dataset.icon))));
const film=$('#hero-film'),motionControl=$('#motion-control'),phaseLabel=$('#hero-phase');
const reduceMotion=matchMedia('(prefers-reduced-motion: reduce)');
let wantsMotion=!reduceMotion.matches,heroVisible=true;

// 画面状态取自视频时间轴。暂停、恢复和循环回到首帧时，文字均跟随当前镜头。
function showPhase(){
  const t=film.currentTime;
  const label=t>=Number(film.dataset.loopBack)||t<Number(film.dataset.reconstruction)?'Capture sequence':
    t<Number(film.dataset.shake)?'Reconstructed scene':'Illustrative ground motion';
  if(phaseLabel.textContent!==label)phaseLabel.textContent=label;
}
function showPlayback(){
  const playing=!film.paused;
  const label=playing?'Pause scene video':'Play scene video';
  motionControl.title=label;motionControl.setAttribute('aria-label',label);
  motionControl.innerHTML=icon(playing?'pause':'play');
}
// 仅在用户允许动效、页面可见且首屏在视口内时播放。浏览器拦截自动播放时保留可操作的播放键。
function updateMotion(){
  if(!wantsMotion||!heroVisible||document.hidden){film.pause();return;}
  film.play().catch(error=>{if(error.name!=='AbortError')showPlayback();});
}
film.addEventListener('timeupdate',showPhase);
film.addEventListener('seeked',showPhase);
film.addEventListener('play',showPlayback);film.addEventListener('pause',showPlayback);
motionControl.addEventListener('click',()=>{wantsMotion=film.paused;updateMotion();});
reduceMotion.addEventListener('change',()=>{wantsMotion=!reduceMotion.matches;updateMotion();});
document.addEventListener('visibilitychange',updateMotion);
if('IntersectionObserver' in window)new IntersectionObserver(entries=>{
  heroVisible=entries[0].intersectionRatio>=0.025;updateMotion();
},{threshold:[0,0.025]}).observe($('#showcase'));
updateMotion();
const iframe=$('#explorer-frame'),picks=$$('.pick');
let selectedRoom=iframe.dataset.scene;
function markScene(id){
  selectedRoom=id;
  $('#standalone').href='explorer/index.html?v=sceneOrder4#'+id;
  for(const button of picks){
    const active=button.dataset.scene===id;
    button.classList.toggle('active',active);
    button.setAttribute('aria-pressed',String(active));
  }
}
// 主页面持有唯一的目标场景。复用已加载的 WebGL 文档，同一点击事件内遮住旧画布。
// iframe 尚在懒加载时，由启动器直接读取 data-scene，从最后一次选择开始加载。
picks.forEach(button=>button.addEventListener('click',()=>{
  const id=button.dataset.scene;if(id===selectedRoom)return;
  iframe.dataset.scene=id;markScene(id);
  if(location.protocol==='file:')iframe.src='explorer/index.html?v=sceneOrder4#'+id;
  else iframe.contentDocument?.dispatchEvent(new Event('games:select-scene'));
}));
$('#explore-featured').addEventListener('click',()=>{$('.pick[data-scene="39f36da05b"]').click();});
function buildComparison(scene,view){
  const fig=document.createElement('figure');const pane=document.createElement('div');pane.className='compare-pane';
  function image(path,cls,description){
    const im=new Image();im.className=cls;im.src=path;im.alt=description+' of '+view.name.toLowerCase();im.loading='lazy';im.decoding='async';return im;
  }
  const renderLabel='GAMES render';
  pane.append(image(view.render,'render',renderLabel),image(view.rgb,'photo','RGB observation'));
  const tags=document.createElement('div');tags.className='tags';tags.innerHTML='<span>RGB view</span><span></span>';tags.lastElementChild.textContent=renderLabel;
  const divider=document.createElement('div');divider.className='divider';divider.setAttribute('aria-hidden','true');divider.innerHTML='<i>'+icon('slide')+'</i>';
  const range=document.createElement('input');range.type='range';range.min=0;range.max=100;range.step=1;range.value=50;range.setAttribute('aria-label','Compare '+scene+' '+view.name+' — percentage of RGB view');
  const update=()=>{pane.style.setProperty('--split',range.value+'%');range.setAttribute('aria-valuetext',range.value+' percent RGB view');};range.addEventListener('input',update);update();
  let pointer=null;
  function scrub(event){
    const bounds=range.getBoundingClientRect();
    range.value=Math.round(100*Math.max(0,Math.min(1,(event.clientX-bounds.left)/bounds.width)));
    update();
  }
  range.addEventListener('pointerdown',event=>{
    if(event.button!==0||pointer!==null)return;
    event.preventDefault();range.focus({preventScroll:true});pointer=event.pointerId;
    range.setPointerCapture(pointer);scrub(event);
  });
  range.addEventListener('pointermove',event=>{if(event.pointerId===pointer)scrub(event);});
  range.addEventListener('lostpointercapture',()=>{pointer=null;});
  pane.append(tags,divider,range);
  const cap=document.createElement('figcaption');
  cap.textContent=view.name;
  cap.title=scene+' / '+view.frame;
  fig.append(pane,cap);return fig;
}

// 以场景为单位排版，窄屏换行时两个机位仍归在同一标题下。
for(const {scene,dataset,views,showFullFrame} of comparisonScenes){
  const group=document.createElement('section'),heading=document.createElement('h3');
  const label=document.createElement('small'),pair=document.createElement('div');
  heading.id='comparison-'+scene;
  heading.textContent=scene;
  label.textContent=dataset;
  heading.append(label);
  group.setAttribute('aria-labelledby',heading.id);
  pair.className='view-pair';
  if(showFullFrame)pair.classList.add('full-frame');
  pair.append(...views.map(view=>buildComparison(scene,view)));
  group.append(heading,pair);
  $('#gallery').append(group);
}

// 独立的机器人演示播放器。按钮只控制本模块中的定稿视频，进入视口时播放，离开时暂停。
const motionSection = document.querySelector('#scenes-in-motion');
const demoButtons = [...motionSection.querySelectorAll('button[aria-controls]')];
let selectedDemo = motionSection.querySelector('figure:not([hidden]) video');
let demoInView = false;
let shouldStartDemo = true;

function updateDemoPlayback() {
  if (!demoInView || document.hidden) {
    if (!selectedDemo.paused) shouldStartDemo = true;
    selectedDemo.pause();
  } else if (shouldStartDemo && !reduceMotion.matches) {
    shouldStartDemo = false;
    selectedDemo.play().catch(error => {
      if (error.name !== 'AbortError' && error.name !== 'NotAllowedError') console.warn('Robot demo playback:', error);
    });
  }
}

// 手动选择和片尾自动切换共用同一入口，保证视频、说明和缩略图同步更新。
function selectDemo(button) {
  if (button.getAttribute('aria-pressed') === 'true') return;
  selectedDemo.pause();
  demoButtons.forEach(item => {
    const active = item === button;
    const figure = document.getElementById(item.getAttribute('aria-controls'));
    item.setAttribute('aria-pressed', String(active));
    figure.hidden = !active;
    if (active) selectedDemo = figure.querySelector('video');
  });
  if (selectedDemo.readyState > 0) selectedDemo.currentTime = 0;
  shouldStartDemo = true;
  updateDemoPlayback();
}

demoButtons.forEach((button, index) => {
  button.addEventListener('click', () => selectDemo(button));
  const video = document.getElementById(button.getAttribute('aria-controls')).querySelector('video');
  video.addEventListener('ended', () => {
    if (video !== selectedDemo) return;
    selectDemo(demoButtons[(index + 1) % demoButtons.length]);
  });
});

if ('IntersectionObserver' in window) {
  new IntersectionObserver(([entry]) => {
    demoInView = entry.isIntersecting;
    updateDemoPlayback();
  }, {threshold: 0}).observe(motionSection);
}
document.addEventListener('visibilitychange', updateDemoPlayback);
reduceMotion.addEventListener('change', () => {
  if (reduceMotion.matches) selectedDemo.pause();
  else updateDemoPlayback();
});

const copyBibTeX = document.getElementById('copy-bibtex');
copyBibTeX.hidden = false;
let resetCopyLabel;
copyBibTeX.addEventListener('click', async () => {
  const entry = document.getElementById('bibtex');
  const selectEntry = () => {
    const range = document.createRange();
    range.selectNodeContents(entry);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
  };
  let copied = false;
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(entry.textContent);
      copied = true;
    }
  } catch { /* A browser permission can disable clipboard access. */ }
  if (!copied) {
    selectEntry();
    copied = document.execCommand('copy');
    if (copied) window.getSelection().removeAllRanges();
  }
  copyBibTeX.textContent = copied ? 'Copied' : 'Selected · copy manually';
  clearTimeout(resetCopyLabel);
  resetCopyLabel = setTimeout(() => { copyBibTeX.textContent = 'Copy BibTeX'; }, 2200);
});
