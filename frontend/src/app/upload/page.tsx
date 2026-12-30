'use client';

import Brand from '../Brand';
import './studio.css';
import Link from 'next/link';
import { ChangeEvent, DragEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react';

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? 'http://127.0.0.1:8000';
const MIN_IMAGES = 3;
const ACCEPTED_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png']);

type PresetKey = 'standard' | 'high';

interface QualityPreset {
  key: PresetKey;
  label: string;
  description: string;
  iterations: number;
  resolution: number;
  sh_degree: number;
}

const QUALITY_PRESETS: readonly QualityPreset[] = [
  {
    key: 'standard',
    label: 'Balanced',
    description: '4,000 steps. Adaptive resolution.',
    iterations: 4000,
    resolution: 4,
    sh_degree: 3,
  },
  {
    key: 'high',
    label: 'High Quality',
    description: '7,000 steps. More detail, longer wait.',
    iterations: 7000,
    resolution: 4,
    sh_degree: 3,
  },
] as const;

interface JobStatus {
  job_id: string;
  title?: string;
  isolation_warning?: string;
  original_available?: boolean;
  viewer_ready?: boolean;
  foreground_count?: number;
  scene_count?: number;
  thumbnail?: boolean;
  control?: string;
  retryable?: boolean;
  eta_seconds?: number;
  gpu_peak_mib?: number;
  model_bytes?: number;
  splat_bytes?: number;
  largest_gap?: number;
  training_steps?: number;
  training_seconds?: number;
  metrics?: {psnr?: number; ssim?: number; seconds?: number; steps?: number};
  mode?: string;
  quality?: string;
  flagged?: string[];
  duplicates?: number;
  resized?: number;
  status: 'queued' | 'running' | 'completed' | 'failed' | string;
  stage: string;
  progress_percent: number;
  first?: number;
  registered?: number;
  camera_source?: string;
  features_extracted?: number;
  partial?: boolean;
  coverage_warning?: string;
  training_warning?: string;
  web_ready?: boolean;
  step?: number;
  target?: number;
  started_at?: string;
  updated_at?: string;
  input_image_count?: number;
  output_ply?: string | null;
  error?: string | null;
  model_url?: string | null;
}

const STAGE_LABELS: Record<string, string> = {
  queued: 'Queued for GPU worker',
  validating: 'Validating uploaded images',
  colmap_features: 'Extracting and checking image features',
  colmap_matching: 'COLMAP feature matching',
  colmap_mapper: 'Estimating cameras and recovering partial views',
  colmap_undistort: 'COLMAP image undistortion',
  training: '3D Gaussian Splatting optimization',
  isolating: 'Removing background across camera views',
  packaging: 'Preparing web download',
  exporting: 'Exporting model.ply',
  completed: 'Reconstruction complete',
};

function isAcceptedImage(filename: string): boolean {
  const dotIdx = filename.lastIndexOf('.');
  if (dotIdx === -1) return false;
  return ACCEPTED_EXTENSIONS.has(filename.slice(dotIdx).toLowerCase());
}

function statusBadgeClass(status: string): string {
  switch (status) {
    case 'completed':
      return 'border-emerald-500/40 bg-emerald-50 text-emerald-900';
    case 'failed':
      return 'border-red-500/40 bg-red-50 text-red-900';
    case 'running':
      return 'border-sky-500/40 bg-sky-50 text-sky-900';
    default:
      return 'border-teal-500/40 bg-teal-50 text-teal-900';
  }
}

function Settings({job}: {job: JobStatus}) {
  return <div className="flex flex-wrap gap-1.5 my-2 text-[11px] font-medium">
    <span className="rounded-md bg-sky-300/10 text-sky-900 px-2 py-1">{job.mode === 'scene' ? 'Full scene' : job.mode === 'object' ? 'Object only' : 'Mode unknown'}</span>
    <span className="rounded-md bg-violet-300/10 text-violet-900 px-2 py-1">{job.quality || 'Quality unknown'}</span>
  </div>
}

async function sendBatch(url: string, init: RequestInit) {
  for (let i=0; i<3; i++) {
    let response: Response;
    try {
      response = await fetch(url, {...init, signal: AbortSignal.timeout(120000)});
    } catch {
      if (i===2) throw new Error('Studio connection interrupted. Check the studio connection and retry.');
      await new Promise(resolve => setTimeout(resolve, 1000 * (i+1)));
      continue;
    }
    const body = await response.json().catch(()=>({}));
    if (response.ok) return body;
    if (response.status===404) throw new Error('Upload service unavailable. Restart the updated Neo3D launcher.');
    if (response.status>=500 && response.status!==507 && i<2) continue;
    throw new Error(typeof body.detail==='string' ? body.detail : 'Upload failed ('+response.status+').');
  }
}

async function videoFrames(file:File, progress:(value:string)=>void){
  const video=document.createElement('video');
  const url=URL.createObjectURL(file);
  const frames:File[]=[];
  const wait=(name:string)=>new Promise<void>((resolve,reject)=>{
    const timer=window.setTimeout(()=>reject(new Error('Video decoding timed out. Try a shorter MP4.')),15000);
    video.addEventListener(name,()=>{clearTimeout(timer);resolve()},{once:true});
    video.onerror=()=>{clearTimeout(timer);reject(new Error('Unsupported video codec. Try H.264 MP4.'))};
  });
  try{
    video.muted=true;video.preload='auto';
    const ready=wait('loadeddata');video.src=url;await ready;
    if(!Number.isFinite(video.duration)||video.duration<1)throw new Error('Choose a video at least one second long.');
    const count=Math.min(120,Math.max(6,Math.round(video.duration*3)));
    const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d')!;
    const scale=Math.min(1,1600/Math.max(video.videoWidth,video.videoHeight));
    canvas.width=Math.round(video.videoWidth*scale);canvas.height=Math.round(video.videoHeight*scale);
    const tiny=document.createElement('canvas');tiny.width=48;tiny.height=32;
    const sample=tiny.getContext('2d',{willReadFrequently:true})!;
    let last:Uint8ClampedArray|undefined;
    for(let i=0;i<count;i++){
      progress('Sampling video '+(i+1)+' / '+count);
      const sought=wait('seeked');video.currentTime=video.duration*(i+.5)/count;await sought;
      sample.drawImage(video,0,0,48,32);
      const pixels=sample.getImageData(0,0,48,32).data;
      let diff=0;
      if(last){
        for(let j=0;j<pixels.length;j+=4)diff+=Math.max(...[0,1,2].map(c=>Math.abs(last![j+c]-pixels[j+c])));
        if(diff<48*32*1.5)continue;
      }
      last=pixels;
      ctx.drawImage(video,0,0,canvas.width,canvas.height);
      const blob=await new Promise<Blob>((ok,fail)=>canvas.toBlob(b=>b?ok(b):fail(Error('Frame encoding failed.')),'image/jpeg',.95));
      frames.push(new File([blob],'frame-'+String(i).padStart(4,'0')+'.jpg',{type:'image/jpeg'}));
    }
    if(frames.length<3)throw new Error('Too few distinct frames. Move around the subject while recording.');
    return frames;
  }finally{video.removeAttribute('src');video.load();URL.revokeObjectURL(url)}
}

function JobAdvice({job}:{job:JobStatus}){
  const gap=job.largest_gap;
  return <>
    {job.isolation_warning && <p className="advisory">{job.isolation_warning}</p>}
    {gap!=null && gap>55 && <p className="advisory">Estimated {gap}° gap around the subject. The unseen side may look incomplete.</p>}
    {job.viewer_ready===false && <p className="advisory">Viewer files are missing. Download the saved PLY instead.</p>}
    {job.original_available && (job.mode==='object'||job.status!=='completed') &&
      <a className="text-xs underline text-teal-800" href={API_BASE+'/api/jobs/'+job.job_id+'/original.ply'}>Download unfiltered scene PLY</a>}
  </>;
}

function jobName(job:JobStatus){
  if(job.title)return job.title;
  if(!job.started_at)return job.job_id.replace('job_', '');
  const stamp=new Date(job.started_at);
  return (job.mode==='object'?'Object':'Scene')+' · '+stamp.toLocaleString('en-GB',{day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'});
}

function Evaluation({job}:{job:JobStatus}){
  const seconds=job.training_seconds??job.metrics?.seconds;
  return <details className="mt-3 rounded-lg border border-stone-300 p-3 text-xs text-stone-700">
    <summary className="cursor-pointer font-medium text-stone-900">Research &amp; ML evaluation</summary>
    <div className="grid gap-2 mt-3">
      {job.registered!=null && !!job.input_image_count && <p>Camera coverage {job.registered}/{job.input_image_count} ({Math.round(job.registered*100/job.input_image_count)}%)</p>}
      {job.largest_gap!=null && <p>Largest estimated gap around the subject: {job.largest_gap}&deg;. {job.largest_gap>45?'Add intermediate side views for better coverage.':'Check the top and underside separately.'}</p>}
      {job.foreground_count!=null && <p>{job.foreground_count.toLocaleString()} of {job.scene_count?.toLocaleString()} Gaussians retained after isolation.</p>}
      {job.model_bytes!=null && <p>PLY {(job.model_bytes/1048576).toFixed(2)} MiB {job.splat_bytes ? ' / SPLAT '+(job.splat_bytes/1048576).toFixed(2)+' MiB':''}</p>}
      {(job.training_steps||job.metrics?.steps) && <p>{job.training_steps||job.metrics?.steps} optimization steps</p>}
      {seconds!=null && <p>Training through export {seconds.toFixed(1)} s</p>}
      {job.gpu_peak_mib!=null && <p>Peak sampled GPU usage across all processes {job.gpu_peak_mib} MiB</p>}
      <p>{job.metrics?.psnr!=null?'PSNR '+job.metrics.psnr.toFixed(2)+' dB / SSIM '+job.metrics.ssim?.toFixed(3):'No held-out PSNR or SSIM available.'} LPIPS unavailable.</p>
    </div>
  </details>
}

export default function UploadPage() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [gpu,setGpu]=useState<{ready:boolean|null,name?:string,memoryMiB?:number,cuda?:string,error?:string}>();
  useEffect(()=>{
    const controller=new AbortController();
    fetch(API_BASE+'/api/device',{cache:'no-store',signal:AbortSignal.any([controller.signal,AbortSignal.timeout(15000)])})
      .then(response=>{if(!response.ok) throw Error(); return response.json()})
      .then(setGpu).catch(()=>{if(!controller.signal.aborted) setGpu({ready:null})});
    return ()=>controller.abort();
  },[]);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [fileWarning, setFileWarning] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [mode, setMode] = useState<'object' | 'scene'>('object');
  const [presetKey, setPresetKey] = useState<PresetKey>('standard');

  const [sampling,setSampling]=useState('');
  const [sent,setSent] = useState(0);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [syncError, setSyncError] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [recentJobs, setRecentJobs] = useState<JobStatus[]>([]);
  const [recentJobsError, setRecentJobsError] = useState<string | null>(null);

  const activePreset = useMemo(
    () => QUALITY_PRESETS.find((p) => p.key === presetKey) ?? QUALITY_PRESETS[0],
    [presetKey]
  );

  const fetchRecentJobs = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/api/jobs`, { cache: 'no-store' });
      if (!response.ok) {
        throw new Error(`Failed to fetch jobs (${response.status})`);
      }
      const data = (await response.json()) as { jobs?: JobStatus[] };
      setRecentJobs(Array.isArray(data.jobs) ? data.jobs : []);
      setRecentJobsError(null);
    } catch (err) {
      setRecentJobsError(
        err instanceof Error ? err.message : 'Unable to reach reconstruction backend.'
      );
    }
  }, []);

  const activeJobId = activeJob?.job_id ?? null;
  const activeJobStatus = activeJob?.status ?? null;

  useEffect(() => {
    if (!gpu) return;
    let cancelled = false;
    fetch(`${API_BASE}/api/jobs`, { cache: 'no-store' })
      .then(async (response) => {
        if (!response.ok) {
          throw new Error(`Failed to fetch jobs (${response.status})`);
        }
        return (await response.json()) as { jobs?: JobStatus[] };
      })
      .then((data) => {
        if (cancelled) return;
        setRecentJobs(Array.isArray(data.jobs) ? data.jobs : []);
        setActiveJob(current=>current??data.jobs?.find(j=>j.status==='running'||j.status==='queued')??null);
        setRecentJobsError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setRecentJobsError(
          err instanceof Error ? err.message : 'Unable to reach reconstruction backend.'
        );
      });
    return () => {
      cancelled = true;
    };
  }, [activeJobStatus,gpu]);

  useEffect(() => {
    if (!activeJobId) return;
    if (activeJobStatus === 'completed' || activeJobStatus === 'failed' || activeJobStatus === 'cancelled') {
      return;
    }

    let cancelled = false;
    const poll = async () => {
      try {
        const response = await fetch(
          `${API_BASE}/api/jobs/${encodeURIComponent(activeJobId)}`,
          { cache: 'no-store' }
        );
        if (!response.ok) throw new Error('Job status unavailable');
        const data = (await response.json()) as JobStatus;
        if (!cancelled) {
          setSyncError(false);
          setActiveJob(data);
        }
      } catch {
        if (!cancelled) setSyncError(true);
      }
    };

    const intervalId = window.setInterval(() => {
      void poll();
    }, 1500);

    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [activeJobId, activeJobStatus]);

  const addIncomingFiles = useCallback((incoming: FileList | File[]) => {
    const all = Array.from(incoming);
    const accepted = all.filter((file) => isAcceptedImage(file.name));
    const rejectedCount = all.length - accepted.length;

    if (rejectedCount > 0) {
      setFileWarning(
        `Skipped ${rejectedCount} unsupported file(s). Only .jpg, .jpeg, and .png images are accepted.`
      );
    } else {
      setFileWarning(null);
    }

    if (accepted.length === 0) return;

    setSelectedFiles(prev => [...prev, ...accepted]);
    setSubmitError(null);
  }, []);

  const handleFileInputChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      if (event.target.files && event.target.files.length > 0) {
        addIncomingFiles(event.target.files);
      }
      event.target.value = '';
    },
    [addIncomingFiles]
  );

  const handleDragOver = useCallback((event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback(
    (event: DragEvent<HTMLDivElement>) => {
      event.preventDefault();
      setIsDragging(false);
      if (event.dataTransfer.files && event.dataTransfer.files.length > 0) {
        addIncomingFiles(event.dataTransfer.files);
      }
    },
    [addIncomingFiles]
  );

  const handleSubmit = useCallback(async () => {
    if (selectedFiles.length < MIN_IMAGES) {
      setSubmitError(`Select at least ${MIN_IMAGES} images before starting reconstruction.`);
      return;
    }

    if (selectedFiles.length>300) { setSubmitError('Choose up to 300 photos per job.'); return; }
    setSent(0);
    setIsSubmitting(true);
    setSubmitError(null);
    const url = API_BASE + '/api/uploads/' + crypto.randomUUID().replaceAll('-','');
    try {
      await sendBatch(API_BASE+'/health', {cache:'no-store'});
      for (let start=0; start<selectedFiles.length;) {
        const form = new FormData();
        let end=start, bytes=0;
        while (end<selectedFiles.length && end-start<8) {
          const file = selectedFiles[end];
          if(file.size>128*1024**2) throw new Error(file.name+' exceeds 128 MiB.');
          if(end>start && bytes+file.size>96*1024**2) break;
          bytes+=file.size;
          form.append('files',file);
          end++;
        }
        form.append('total', String(selectedFiles.length));
        form.append('mode',mode);
        form.append('iterations',String(activePreset.iterations));
        const result = await sendBatch(url+'/'+start,{method:'PUT',body:form});
        setSent(result.received);
        start=end;
      }
      const payload: JobStatus = await sendBatch(url+'/finish',{method:'POST'});
      setSyncError(false);
      setActiveJob(payload);
      void fetchRecentJobs();
    } catch (err) {
      void fetch(url,{method:'DELETE'}).catch(()=>{});
      setSubmitError(
        err instanceof Error ? err.message : 'Failed to submit reconstruction job.'
      );
    } finally {
      setIsSubmitting(false);
    }
  }, [selectedFiles, activePreset, fetchRecentJobs, mode]);

  const totalBytes = selectedFiles.reduce((n,f)=>n+f.size,0);
  const selectionIssue = selectedFiles.length>300 ? 'Select up to 300 photos per job.'
    : selectedFiles.some(f=>f.size>128*1024**2) ? 'Remove files larger than 128 MiB before uploading.' : '';
  const busy = activeJobStatus === 'queued' || activeJobStatus === 'running';
  const canSubmit = (API_BASE === '' ? gpu?.ready === true : !!gpu && gpu.ready !== false) && !selectionIssue && !sampling && selectedFiles.length >= MIN_IMAGES && !isSubmitting && !busy;

  return (
    <div className="studio min-h-screen">
      <header className="studio-header">
        <Brand/>
        <Link href="/#gallery" className="hidden sm:inline">Gallery</Link>
        <a href={API_BASE+'/gallery/try/index.html'}>Browser lab</a>
        <span aria-current="page" className="primary">Studio</span>
      </header>
      <div className="studio-intro">
        <h1>Reconstruction studio<span>.</span></h1>
        <p>{API_BASE === '' ? 'Photos are sent to the studio GPU for processing. Keep this browser session to access your results.' : 'Photos and videos stay on this computer.'}</p>
        <div role="status" className="mt-3 flex flex-wrap items-center gap-2 text-sm text-stone-700">
          {gpu?.ready ? <>
            <strong className="rounded-full bg-teal-900 px-3 py-1 text-xs text-white">{API_BASE === '' ? 'Studio GPU · ' : ''}CUDA {gpu.cuda}</strong>
            <span>{gpu.name} · {((gpu.memoryMiB??0)/1024).toFixed(1)} GB</span>
            <span className="text-stone-600"> · COLMAP + 3D Gaussian Splatting</span>
          </> : !gpu ? 'Checking the local GPU…' : API_BASE === '' ? 'Studio GPU unavailable. Try again later.' : gpu.error || 'GPU status unavailable. Run StartNeo3D.cmd for the CUDA check.'}
        </div>
      </div>
      <main className="mx-auto grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left 2 columns: Upload + Preset + Live Tracker */}
        <section className="lg:col-span-2 flex flex-col gap-6">
          <div className="rounded-2xl border border-stone-300 studio-card p-6">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
              <div>
                <h2 className="text-base font-semibold text-stone-900">
                  01 &nbsp; Add photos or video
                </h2>
                <p className="text-xs text-stone-600 mt-0.5">
                  Walk around a still subject with fixed zoom. Aim for 60-80% overlap between neighboring views. Three photos allow an attempt. Extra angles help fill gaps.
                </p>
              </div>
              {selectedFiles.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    if (isSubmitting||sampling) return;
                    setSelectedFiles([]);
                    setFileWarning(null);
                  }}
                  className="text-xs text-stone-600 hover:text-stone-800 underline cursor-pointer"
                >
                  Clear selection
                </button>
              )}
            </div>

            <div
              role="button" aria-label="Choose photos" tabIndex={0}
              onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') {e.preventDefault();fileInputRef.current?.click()} }}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={isSubmitting || sampling ? e=>e.preventDefault() : handleDrop}
              onClick={() => fileInputRef.current?.click()}
              className={`rounded-xl border-2 border-dashed p-8 text-center transition-colors cursor-pointer ${
                isDragging
                  ? 'border-zinc-300 bg-teal-100'
                  : 'border-stone-300 bg-white/40 hover:border-zinc-500'
              }`}
            >
              <input
                ref={fileInputRef} disabled={isSubmitting||!!sampling}
                type="file"
                accept=".jpg,.jpeg,.png"
                multiple
                onChange={handleFileInputChange}
                className="hidden"
              />
              <svg aria-hidden="true" viewBox="0 0 32 32" className="mx-auto mb-2 w-9" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinejoin="round">
                <rect x="3" y="7" width="23" height="21" rx="4"/><path d="m4 23 6-7 6 6 4-4 6 6M23 6h8m-4-4v8"/><circle cx="17" cy="13" r="2"/>
              </svg>
              <p className="text-sm font-semibold">
                Drop photos here or <u>browse files</u>
              </p>
              <p className="text-xs text-stone-600 mt-1">
                JPG and PNG &middot; {MIN_IMAGES}-300 photos &middot; 128 MiB each
              </p>
            </div>

            <div className="flex items-center gap-3 mt-3 text-xs text-stone-600">
              <label className="cursor-pointer text-teal-900 underline">Use a video
                <input className="sr-only" type="file" accept="video/*" disabled={!!sampling||busy||isSubmitting}
                  onChange={async e=>{
                    const file=e.target.files?.[0];e.target.value='';if(!file)return;
                    setSubmitError(null);setSampling('Reading video');
                    try{const frames=await videoFrames(file,setSampling);setSelectedFiles(frames);setFileWarning(null)}
                    catch(err){setSubmitError(err instanceof Error?err.message:'Video failed')}
                    finally{setSampling('')}
                  }}/>
              </label>
              <span role="status">{sampling||'Samples up to 120 frames and replaces the photo selection.'}</span>
            </div>
            {fileWarning && (
              <p className="mt-3 text-xs text-teal-900 bg-teal-50 border border-teal-500/30 rounded-lg px-3 py-2">
                {fileWarning}
              </p>
            )}

            <div className="mt-4 flex items-center justify-between text-xs">
              <span
                className={
                  selectedFiles.length >= MIN_IMAGES ? 'text-emerald-900' : 'text-stone-600'
                }
              >
                {selectedFiles.length} image{selectedFiles.length === 1 ? '' : 's'} selected
                {selectedFiles.length > 0 && selectedFiles.length < MIN_IMAGES
                  ? ` (need at least ${MIN_IMAGES - selectedFiles.length} more)`
                  : ''}
              </span>
            </div>

            {selectionIssue && <p role="alert" className="advisory">{selectionIssue}</p>}
            {selectedFiles.length > 0 && <p className="text-xs text-stone-600">{(totalBytes/1048576).toFixed(1)} MiB total</p>}
            {selectedFiles.length > 0 && (
              <div className="mt-3 max-h-28 overflow-y-auto rounded-lg border border-stone-300 bg-white/60 p-2.5">
                <ul className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 text-xs text-stone-700">
                  {selectedFiles.map((file,index) => (
                    <li
                      key={index}
                      className="truncate px-2 py-1 rounded bg-stone-100/80 border border-stone-300/80"
                      title={file.name}
                    >
                      <button type="button" className="float-right px-1" disabled={isSubmitting||!!sampling} aria-label={'Remove '+file.name} onClick={()=>setSelectedFiles(list=>list.filter((_,i)=>i!==index))}>&times;</button>
                      {file.name}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className="mt-6">
              <h3 className="text-sm font-semibold text-stone-900 mb-2.5">
                02 &nbsp; What should stay in the model?
              </h3>
              <div className="grid gap-3 sm:grid-cols-2">
                {(['object', 'scene'] as const).map(option => (
                  <button key={option} type="button" disabled={busy || isSubmitting}
                    aria-pressed={option === mode} onClick={() => setMode(option)}
                    className="cursor-pointer rounded-2xl border border-stone-300 p-4 text-left text-stone-700 transition hover:border-zinc-500 aria-pressed:border-teal-300 aria-pressed:bg-teal-300/5 aria-pressed:text-teal-900">
                    <strong className="block text-sm">{option === 'object' ? 'Object only' : 'Full scene'}</strong>
                    <span className="block text-xs mt-1">{option === 'object'
                      ? 'Isolate one centred subject. Thin or reflective parts may be lost.'
                      : 'Keep the surroundings. Best for rooms and outdoor spaces.'}</span>
                  </button>
                ))}
              </div>
              <h3 className="mt-6 text-sm font-semibold mb-2.5">
                03 &nbsp; Choose quality
              </h3>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {QUALITY_PRESETS.map((preset) => {
                  const selected = preset.key === presetKey;
                  return (
                    <button
                      key={preset.key} aria-pressed={selected} disabled={isSubmitting || busy}
                      type="button"
                      onClick={() => setPresetKey(preset.key)}
                      className={`text-left rounded-lg border p-3 transition-colors cursor-pointer ${
                        selected
                          ? 'border-zinc-200 bg-white/60 text-stone-900'
                          : 'border-stone-300 bg-white/40 text-stone-700 hover:border-zinc-600'
                      }`}
                    >
                      <div className="text-xs font-semibold">{preset.label}</div>
                      <div className="text-[11px] text-stone-600 mt-1">{preset.description}</div>
                    </button>
                  );
                })}
              </div>
            </div>

            {isSubmitting && <progress aria-label="Photos prepared" className="w-full mt-4 accent-teal-300" value={sent} max={selectedFiles.length}/>}
            {submitError && (
              <div className="mt-4 rounded-lg border border-red-500/40 bg-red-50 px-3.5 py-2.5 text-xs text-red-900">
                {submitError}
              </div>
            )}

            <div className="mt-6 flex items-center justify-end">
              <button
                type="button"
                onClick={handleSubmit}
                disabled={!canSubmit}
                className="px-5 py-2.5 rounded-lg bg-amber-300 text-stone-900 text-sm font-semibold hover:bg-amber-400 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
              >
                {isSubmitting ? 'Preparing '+sent+' / '+selectedFiles.length : busy ? 'Reconstruction in progress' : 'Start Reconstruction'}
              </button>
            </div>
          </div>

          {activeJob && (
            <div className="rounded-2xl border border-stone-300 studio-card p-6">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                <div>
                  <h2 className="text-base font-semibold text-stone-900">
                    {jobName(activeJob)}
                  </h2>
                  <p className="text-xs font-mono break-all text-stone-600 mt-0.5">{activeJob.job_id}</p>
                </div>
                <span
                  className={`px-2.5 py-1 rounded-full border text-xs font-medium uppercase tracking-wider ${statusBadgeClass(
                    activeJob.status
                  )}`}
                >
                  {activeJob.status}
                </span>
              </div>

              <div className="flex items-center justify-between text-xs text-stone-700 mb-2">
                <span>
                  Stage:{' '}
                  <span className="font-medium text-stone-900">
                    {STAGE_LABELS[activeJob.stage] ?? activeJob.stage}
                  </span>{' '}
                  <span className="font-mono text-stone-600">({activeJob.stage})</span>
                </span>
                <span className="font-mono font-semibold text-stone-900">
                  {activeJob.step != null && activeJob.target && (
                    <span className="mr-3">{activeJob.step.toLocaleString()} / {activeJob.target.toLocaleString()} steps</span>
                  )}
                  {activeJob.progress_percent}%
                </span>
              </div>

              <div className="w-full h-2.5 rounded-full bg-stone-100 border border-stone-300 overflow-hidden">
                <div
                  className={`h-full transition-all duration-300 ${
                    activeJob.status === 'failed'
                      ? 'bg-red-500'
                      : activeJob.status === 'completed'
                        ? 'bg-emerald-400'
                        : 'bg-amber-300'
                  }`}
                  style={{ width: `${Math.min(100, Math.max(0, activeJob.progress_percent))}%` }}
                />
              </div>

              {syncError && busy && (
                <p role="alert" className="mt-3 text-xs text-teal-900">Waiting for the studio. Retrying automatically...</p>
              )}
              <Settings job={activeJob}/>
              {activeJob.eta_seconds!=null && <p className="text-xs text-stone-600">About {activeJob.eta_seconds} seconds left in this stage</p>}
              {activeJob.control && <p className="text-xs text-teal-900">{activeJob.control==='paused'?'Paused':activeJob.control==='pause.request'?'Pausing at the next stage boundary':'Cancelling'}</p>}
              <div className="flex gap-2 mt-3">
                {(busy ? (activeJob.control==='cancel.request'?[]:[activeJob.control?'resume':'pause','cancel']) : activeJob.retryable && ['failed','cancelled'].includes(activeJob.status)?['retry']:[]).map(action=>
                  <button key={action} className="rounded-lg border border-stone-300 px-3 py-2 text-xs capitalize hover:bg-stone-200" onClick={async()=>{
                    try{setActiveJob(await sendBatch(API_BASE+'/api/jobs/'+activeJob.job_id+'/control/'+action,{method:'POST'}));void fetchRecentJobs()}
                    catch(e){setSubmitError(e instanceof Error?e.message:'Control unavailable')}
                  }}>{action==='pause'?'Pause after stage':action}</button>)}
              </div>
              <JobAdvice job={activeJob}/>
              {activeJob.status==='completed' && <Evaluation job={activeJob}/>}
              {activeJob.flagged && <details className="rounded-lg bg-white/5 p-3 my-3 text-xs text-stone-700" open={activeJob.flagged.length>0}>
                <summary className="cursor-pointer font-medium text-stone-900">Capture checks · {activeJob.duplicates} exact duplicates skipped · {activeJob.resized} resized</summary>
                <p className="mt-2">{activeJob.flagged.length ? 'Possible blur, low texture or extreme exposure in photos '+activeJob.flagged.join(', ')+'. All flagged photos were kept.' : 'No severe blur or exposure warnings.'}</p>
              </details>}
              {activeJob.registered != null && (
                <p className="mt-3 text-xs text-stone-700">
                   {activeJob.registered} of {activeJob.input_image_count} photos {activeJob.camera_source ? 'use verified supplied camera poses' : 'aligned' }.
                </p>
              )}
              {activeJob.features_extracted != null && (
                <p className="mt-2 text-xs text-stone-600">Features extracted from {activeJob.features_extracted}/{activeJob.input_image_count} photos.</p>
              )}
              {activeJob.registered != null && activeJob.registered < (activeJob.input_image_count ?? 0) && (
                <p role="status" className="mt-3 rounded-lg border border-teal-500/30 bg-teal-50 p-3 text-xs text-teal-900">
                  {activeJob.coverage_warning ?? 'Partial reconstruction. Unmatched views were excluded; some angles may be missing.'}
                </p>
              )}
              {activeJob.training_warning && (
                <p role="status" className="mt-3 rounded-lg border border-teal-500/30 bg-teal-50 p-3 text-xs text-teal-900">{activeJob.training_warning}</p>
              )}
              {activeJob.status === 'failed' && activeJob.error && (
                <div className="mt-4 rounded-lg border border-red-500/40 bg-red-50 p-3 text-xs text-red-900 whitespace-pre-wrap break-words">
                   {activeJob.error.split('Log tail:')[0]}
                   {activeJob.error.includes('Log tail:') && <details><summary className="mt-2 cursor-pointer">Technical log</summary>{activeJob.error.split('Log tail:')[1]}</details>}
                </div>
              )}

              {activeJob.status === 'completed' && (
                <div className="mt-5 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-emerald-500/30 bg-emerald-50 p-4">
                  <div className="text-xs text-emerald-900">
                    Scene ready.{' '}
                    <a className="underline" href={API_BASE + activeJob.model_url} download>Download PLY</a>
                  </div>
                  {activeJob.web_ready && <a className="text-xs text-emerald-900 underline" href={API_BASE + '/api/jobs/' + activeJob.job_id + '/web.zip'} download>Website ZIP</a>}
                  <Link
                    href={`/viewer?job=${encodeURIComponent(activeJob.job_id)}&view=${activeJob.first ?? 0}`}
                    className="px-4 py-2 rounded-lg bg-emerald-400 text-stone-900 text-xs font-semibold hover:bg-emerald-300 transition-colors"
                  >
                    {activeJob.viewer_ready===false ? 'View download options' : 'Open in 3D Viewer'}
                  </Link>
                </div>
              )}
            </div>
          )}
        </section>

        {/* Right column: Your reconstructions */}
        <aside className="rounded-2xl border border-stone-300 studio-card p-5 flex flex-col h-fit">
          <div className="flex items-center justify-between gap-2 mb-4">
            <h2 className="text-sm font-semibold text-stone-900">Reconstruction history</h2>
            <button
              type="button"
              onClick={() => void fetchRecentJobs()}
              className="text-xs text-stone-600 hover:text-stone-800 cursor-pointer"
            >
              Refresh
            </button>
          </div>

          {recentJobsError && (
            <p className="text-xs text-red-900 bg-red-50 border border-red-500/30 rounded-lg px-3 py-2 mb-3">
              {recentJobsError}
            </p>
          )}

          {recentJobs.length === 0 && !recentJobsError ? (
            <p className="text-xs text-stone-600">No reconstruction jobs found yet.</p>
          ) : (
            <ul className="flex flex-col gap-2.5 max-h-[540px] overflow-y-auto">
              {recentJobs.map((job) => (
                <li
                  key={job.job_id}
                  className="rounded-lg border border-stone-300 bg-white/50 p-3 flex flex-col gap-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-stone-800 truncate" title={job.job_id}>
                      {jobName(job)}
                    </span>
                    <span
                      className={`px-2 py-0.5 rounded-full border text-[10px] font-medium uppercase ${statusBadgeClass(
                        job.status
                      )}`}
                    >
                      {job.status}
                    </span>
                  </div>

                  <div className="flex items-center justify-between text-[11px] text-stone-600">
                    <span>
                      {job.registered != null ? job.registered + '/' : ''}{job.input_image_count ?? 0} images &middot; {job.stage}
                    </span>
                    <span>{job.partial && job.status === 'completed' ? 'Partial' : job.progress_percent + '%'}</span>
                  </div>

                  {job.thumbnail && <div role="img" aria-label="Model point preview" className="w-16 h-16 rounded-lg bg-cover" style={{backgroundImage:'url('+API_BASE+'/api/jobs/'+job.job_id+'/thumbnail)'}}/>}
                  <Settings job={job}/>
                  <JobAdvice job={job}/>
                  {job.status==='completed' && <Evaluation job={job}/>}
                  {job.job_id.startsWith('job_') && !['job_Buddha','job_Truck','job_Chair','job_Lego','job_Mic'].includes(job.job_id) && <button type="button" className="text-xs text-stone-600 hover:text-teal-800 underline" onClick={async()=>{
                    const name=window.prompt('Reconstruction name', job.title || '');
                    if(!name?.trim()) return;
                    const body = new FormData(); body.append('title',name.trim());
                    try {
                      await sendBatch(API_BASE+'/api/jobs/'+job.job_id+'/title',{method:'PATCH',body});
                      await fetchRecentJobs();
                    } catch(e) {setRecentJobsError(e instanceof Error ? e.message : 'Rename failed');}
                  }}>Rename</button>}
                  <div className="flex items-center gap-2 pt-1">
                    {job.web_ready && <a className="text-xs text-emerald-900 underline" href={API_BASE + '/api/jobs/' + job.job_id + '/web.zip'} download>Website ZIP</a>}
                    {job.status === 'completed' && job.viewer_ready===false ? (
                      <a className="underline text-xs" href={API_BASE+job.model_url}>Download PLY</a>
                    ) : job.status === 'completed' ? (
                      <Link
                        href={`/viewer?job=${encodeURIComponent(job.job_id)}&view=${job.first ?? 0}`}
                        className="flex-1 text-center px-3 py-1.5 rounded-md bg-amber-300 text-stone-900 text-[11px] font-semibold hover:bg-white transition-colors"
                      >
                        Open in Viewer
                      </Link>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setActiveJob(job)}
                        className="flex-1 text-center px-3 py-1.5 rounded-md border border-stone-300 bg-stone-100 text-stone-800 text-[11px] font-medium hover:bg-stone-200 transition-colors cursor-pointer"
                      >
                        Track Status
                      </button>
                    )}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </aside>
      </main>
    </div>
  );
}
