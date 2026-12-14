'use strict';
(() => {
  const film = document.querySelector('#overview-film');
  const steps = Array.from(document.querySelectorAll('.method-step'));
  const left = document.querySelector('#method-left');
  const right = document.querySelector('#method-right');
  const play = document.querySelector('#method-play');
  const slider = document.querySelector('#method-time');
  const clock = document.querySelector('#method-clock');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const player = document.querySelector('.method-player');
  const fullscreen = document.querySelector('#method-fullscreen');
  const duration = Number(slider.max);
  // 时间均为成片秒数。单画幅采用单条说明，双画幅的标签与左右素材一一对应。
  const shots = [
    [0, 0, 'Posed input views'],
    [0.8, 0, 'Instance masks and 3D localization'],
    [2.7, 0, 'Object-level evidence'],
    [3.85, 0, 'Support and attachment relations'],
    [6.55, 0, 'Visual verification'],
    [8, 1, 'Input views', 'Isolated object references'],
    [10.3, 1, 'Procedural assets', 'TRELLIS.2 meshes'],
    [14, 1, 'Orientation alignment across views'],
    [16.7, 1, 'Graph-guided assembly'],
    [21.73, 1, 'Initial scene'],
    [23, 2, 'Room structure refinement'],
    [27.5, 2, 'Parent-to-child object refinement'],
    [35, 2, 'Object completion'],
    [23 + 566/30, 2, 'Material and lighting refinement'],
  ];
  let activeShot = null;
  let visible = false;
  let wantsPlayback = !motion.matches;
  let pendingTime = null;
  let loading = null;

  // 局域网静态服务可能不处理 HTTP Range。仅在概览进入视口或用户操作时取得概览短片，
  // 一次缓存为可随机访问的本地 Blob，使播放器的章节跳转、末帧定位和重播不依赖服务器分段请求。
  function loadFilm() {
    if (!loading) {
      loading = (async () => {
        if (location.protocol === 'file:') {
          film.src = film.dataset.src;
        } else {
          const response = await fetch(film.dataset.src);
          if (!response.ok) throw new Error('Overview video: HTTP '+response.status);
          film.src = URL.createObjectURL(await response.blob());
        }
        film.preload = 'auto';
        film.load();
      })().catch(error => {
        loading = null;
        console.error(error);
        play.title = 'Video could not be loaded. Retry playback.';
        throw error;
      });
    }
    return loading;
  }

  // 视频帧号驱动章节入口与画面标签，使拖动、暂停和播放结束时显示同一时刻。
  function showFrame(time) {
    let index = shots.length-1;
    while (index > 0 && shots[index][0] > time + 0.0001) index--;
    const shot = shots[index];
    if (activeShot !== shot) {
      const [, stage, a, b] = shot;
      steps.forEach((step, index) => step.setAttribute('aria-pressed', String(index === stage)));
      left.textContent = a;
      right.hidden = !b;
      right.textContent = b || '';
      activeShot = shot;
    }
    slider.value = time;
    slider.style.setProperty('--elapsed', (100*time/duration)+'%');
    const totalSeconds = Math.round(duration);
    const seconds = time >= duration - 0.001 ? totalSeconds : Math.floor(time);
    slider.setAttribute('aria-valuetext', seconds+' of '+totalSeconds+' seconds');
    clock.textContent = '0:'+String(seconds).padStart(2,'0')+' / 0:'+totalSeconds;
  }

  function showPlayback() {
    const ended = film.ended || film.currentTime >= duration;
    const label = ended ? 'Replay method overview' : film.paused ? 'Play method overview' : 'Pause method overview';
    play.setAttribute('aria-label', label);
    play.title = label;
    play.innerHTML = ended
      ? '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 10a8 8 0 1 1 .6 6M4 4v6h6"/></svg>'
      : icon(film.paused ? 'play' : 'pause');
  }

  // 仅在舞台可见且用户允许播放时推进；离开后原位暂停，结尾保留末帧，显式重播才从头开始。
  function updatePlayback() {
    if (!visible || document.hidden || !wantsPlayback) {
      film.pause();
      return;
    }
    loadFilm().then(() => {
      if (visible && !document.hidden && wantsPlayback) return film.play();
    }).catch(error => {
      if (error.name !== 'AbortError') {
        wantsPlayback = false;
        showPlayback();
      }
    });
  }

  function seek(time) {
    if (!film.readyState) {
      pendingTime = time;
      loadFilm().catch(() => { wantsPlayback = false; });
    } else {
      film.currentTime = time;
    }
    showFrame(time);
  }

  film.addEventListener('loadedmetadata', () => {
    if (pendingTime !== null) {
      film.currentTime = pendingTime;
      pendingTime = null;
    }
  });
  steps.forEach((step,index) => step.addEventListener('click', () => {
    const stillOffsets = [7.7,4.1,1.5];
    wantsPlayback = !motion.matches;
    seek(Number(step.dataset.start) + (motion.matches ? stillOffsets[index] : 0));
    updatePlayback();
  }));
  slider.addEventListener('input', () => seek(Number(slider.value)));
  play.addEventListener('click', () => {
    wantsPlayback = film.paused;
    if (wantsPlayback && (film.ended || film.currentTime >= duration)) seek(0);
    updatePlayback();
  });
  if (document.fullscreenEnabled || film.webkitEnterFullscreen) {
    fullscreen.hidden = false;
    fullscreen.addEventListener('click', async () => {
      try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else if (document.fullscreenEnabled) await player.requestFullscreen();
        else film.webkitEnterFullscreen();
      } catch (error) {
        console.error('Could not change overview fullscreen mode', error);
      }
    });
    document.addEventListener('fullscreenchange', () => {
      const title = document.fullscreenElement === player ? 'Exit full screen' : 'Full screen';
      fullscreen.title = title;
      fullscreen.setAttribute('aria-label', title);
    });
  }
  film.addEventListener('ended', () => {
    wantsPlayback = false;
    showFrame(duration);
    showPlayback();
  });
  for (const event of ['play','pause','seeked']) film.addEventListener(event, showPlayback);
  film.addEventListener('timeupdate', () => showFrame(film.currentTime));
  if (film.requestVideoFrameCallback) {
    const synchronize = (_, metadata) => {
      if (!film.ended) showFrame(metadata.mediaTime);
      film.requestVideoFrameCallback(synchronize);
    };
    film.requestVideoFrameCallback(synchronize);
  }
  motion.addEventListener('change', () => {
    wantsPlayback = !motion.matches && !film.ended;
    updatePlayback();
  });
  document.addEventListener('visibilitychange', updatePlayback);
  new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting && entries[0].intersectionRatio >= .45;
    updatePlayback();
  }, {threshold:[0,.45]}).observe(document.querySelector('.method-player'));
  showFrame(0);
  showPlayback();
})();
