'use client';


import Brand from '../Brand';
import Link from 'next/link';
import { useSearchParams } from 'next/navigation';
import { Suspense, useEffect, useState } from 'react';

const demos: Record<string,string> = {
  job_Lego:'loader', job_Chair:'chair', job_Mic:'microphone', job_Buddha:'buddha'
};
const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? 'http://127.0.0.1:8000';

function ViewerContent() {
  const params = useSearchParams();
  const id = params.get('job');
  const job = id;
  const root = API_BASE + '/api/jobs/' + encodeURIComponent(job || '');
  const [state, setState] = useState<{root: string; mode: string; warning?: string; zip?: boolean; title?:string} | null>(null);
  useEffect(() => {
    if (!job) return;
    const controller = new AbortController();
    fetch(root, {signal:controller.signal, cache:'no-store'}).then(async r => {
      if(r.status===404 && Object.hasOwn(demos,job)){
        setState({root,mode:'demo'});
        return;
      }
      if (!r.ok) throw Error();
      const data = await r.json();
      if (data.status !== 'completed') throw Error();
      setState({root, mode:data.viewer_ready===false ? 'missing' : (data.mode || 'scene'),
        zip:data.web_ready, title:data.title, warning:[data.isolation_warning,data.training_warning].filter(Boolean).join(' ')});
    }).catch(() => { if(!controller.signal.aborted) setState({root,mode:'error'}) });
    return () => controller.abort();
  }, [root,job]);
  const mode = !job ? 'error' : state?.root === root ? state.mode : 'loading';
  const ready = mode === 'object' || mode === 'scene';
  const view = Number(params.get('view')) || 0;
  return <main className="flex h-dvh flex-col bg-[var(--sand)] text-[var(--ink)]">
    <header className="studio-header">
      <Brand/>
      <Link href="/#gallery" className="hidden sm:inline">Gallery</Link>
      <Link href="/upload">Studio</Link>
      {ready && <span className="hidden md:inline text-xs text-stone-600">{mode === 'scene' ? 'Full scene' : 'Object only'}</span>}
      {ready && state?.zip && <a className="primary" href={root+'/web.zip'}>Web ZIP</a>}
      {ready && !state?.zip && <a className="primary" href={root+'/model.ply'}>PLY</a>}
    </header>
    {ready && state?.warning && <p className="px-5 py-2 bg-amber-100 text-xs" role="status">{state.warning}</p>}
    {mode==='demo' && job ? <iframe className="flex-1 min-h-0 w-full border-0" title="Interactive demo"
      allowFullScreen src={API_BASE+'/gallery/viewer/?scene='+demos[job]}/> : ready ?
      <iframe className="flex-1 min-h-0 w-full border-0" title="Interactive reconstruction" allowFullScreen
        src={root+'/web/index.html?view='+view+'&title='+encodeURIComponent(state?.title||'')}/> :
      <div className="m-auto text-center p-6">
        {mode==='missing' ? <p>The interactive export is missing. <a className="underline" href={root+'/model.ply'}>Download the PLY</a></p>
        : mode === 'error' ? <Link href="/upload">Choose a completed model in Studio &rarr;</Link> : 'Opening reconstruction…'}
      </div>}
  </main>;
}

export default function ViewerPage() {
  return <Suspense><ViewerContent /></Suspense>;
}
