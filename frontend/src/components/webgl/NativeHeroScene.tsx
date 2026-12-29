'use client';
import { useEffect, useRef, useState } from 'react';

export default function NativeHeroScene() {
  const video = useRef<HTMLVideoElement>(null);
  const drag = useRef<{x:number; start:number} | null>(null);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    const target=video.current!;
    const motion=window.matchMedia('(prefers-reduced-motion: reduce)');
    let resume=!motion.matches;
    const observer=new IntersectionObserver(([entry])=>{
      if(!entry.isIntersecting){resume=!target.paused;target.pause()}
      else if(resume && !motion.matches)target.play().catch(()=>{});
    });
    observer.observe(target);
    const reduce=()=>{if(motion.matches)target.pause()};
    motion.addEventListener('change',reduce);
    return ()=>{observer.disconnect();motion.removeEventListener('change',reduce)};
  }, []);
  return (
    <div className="relative overflow-hidden bg-white">
      <video ref={video} muted playsInline loop preload="metadata" poster="/lego.webp"
        aria-label="A rendered turntable of the loader reconstructed from 100 views"
        onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
        onPointerDown={e=>{
          const v=e.currentTarget;
          if(!Number.isFinite(v.duration))return;
          v.setPointerCapture(e.pointerId);v.pause();
          drag.current={x:e.clientX,start:v.currentTime/v.duration};
        }}
        onLostPointerCapture={()=>{drag.current=null}}
        onPointerMove={e=>{
          if(!drag.current)return;
          const v=e.currentTarget;
          const f=drag.current.start+(e.clientX-drag.current.x)/v.clientWidth;
          v.currentTime=(f-Math.floor(f))*v.duration;
        }}
        src="/lego.mp4" />
      <span className="pointer-events-none absolute bottom-6 left-6 text-xs font-semibold tracking-wide text-stone-700">&larr; &nbsp; Drag to rotate &nbsp; &rarr;</span>
      <button type="button" onClick={() => {
          if (playing) video.current?.pause();
          else video.current?.play().catch(() => {});
        }}
        aria-label={playing ? 'Pause preview' : 'Play preview'}
        className="absolute bottom-4 right-4 grid place-items-center h-11 w-11 border border-white/40 bg-black/75 hover:bg-black text-white rounded-full cursor-pointer backdrop-blur-sm">
        <svg width="17" height="17" viewBox="0 0 18 18" fill="currentColor" aria-hidden="true">
          <path d={playing ? 'M4 3h3v12H4zM11 3h3v12h-3z' : 'M4 2l12 7-12 7z'}/>
        </svg>
      </button>
    </div>
  );
}
