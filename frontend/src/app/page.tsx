import Brand from './Brand';
import Image from 'next/image';
import Link from 'next/link';
import NativeHeroScene from '@/components/webgl/NativeHeroScene';
import styles from './home.module.css';

const models = [
  ['Lego', 'Loader', '100 views', '71 s', '32.09 dB', '0.969'],
  ['Chair', 'Chair', '100 views', '41 s', '32.92 dB', '0.978'],
  ['Mic', 'Microphone', '100 views', '43 s', '33.28 dB', '0.982'],
  ['Buddha', 'Buddha', '67 photos', 'Refined crop'],
];

export default function Home() {
  return <main className={styles.page}>
    <header className={styles.header}>
      <Brand/>
      <nav><a href="#gallery">Gallery</a>
        <a href={(process.env.NEXT_PUBLIC_API_URL ?? 'http://127.0.0.1:8000')+'/gallery/try/index.html'}>Browser lab</a>
        <Link className={styles.studio} href="/upload">Studio &#8599;</Link>
      </nav>
    </header>
    <section className={styles.hero}>
      <div className={styles.copy}>
        <div className={styles.kicker}><span/> 3D Gaussian splatting</div>
        <h1>Photos <br/>into 3D<span>.</span></h1>
        <p>Turn overlapping photos or a short video into a model you can rotate, inspect and share.</p>
        <div className={styles.actions}>
          <Link className={styles.cta} href="/upload">Build with your own photos <span>&rarr;</span></Link>
          <a href="#gallery">Open gallery &darr;</a>
        </div>
      </div>
      <figure>
        <NativeHeroScene/>
        <figcaption><span>01 / Loader</span><span>100 views</span></figcaption>
      </figure>
    </section>
    <section className={styles.gallery} id="gallery">
      <div className={styles.row}><h2>Object gallery</h2><span>{models.length} models</span></div>
      <div className={styles.grid}>
        {models.map(([id,name,views,detail,psnr,ssim]) =>
          <Link key={id} href={'/viewer?job=job_'+id} className={styles.tile}>
            <div><Image width={448} height={448} unoptimized src={'/'+id.toLowerCase()+'.webp'} alt={name+' reconstruction'}/></div>
            <h3>{name}<span>&#8599;</span></h3>
            <p>{views} &middot; {detail}</p>
            {psnr && <small>{psnr} PSNR &middot; {ssim} SSIM</small>}
          </Link>
        )}
      </div>
      <div className={styles.notes}>
        <div><h3>Capture</h3><p>In Studio, add overlapping photos or a short video. Keep the subject still and walk around it. Choose Object only to isolate it or Full scene to keep the surroundings.</p></div>
        <div><h3>Reconstruct</h3><p>COLMAP matches features and estimates camera positions. PyTorch and CUDA optimize colored 3D Gaussians. For real objects, U2-Netp masks from multiple views help separate the foreground.</p></div>
        <div><h3>Explore</h3><p>Drag to orbit and scroll to zoom. Open How it works to inspect points and estimated surfaces. Use Export to save the model or record a turntable.</p></div>
      </div>
      <details className={styles.research}>
        <summary>Research &amp; ML evaluation</summary>
        <div className={styles.notes}>
          <div><h3>PSNR and dB</h3><p>Peak signal-to-noise ratio measures pixel accuracy in decibels (dB). Higher is better. At the same image range, a 3 dB gain roughly halves mean squared error.</p></div>
          <div><h3>SSIM</h3><p>Structural similarity compares brightness, contrast and patterns. A score of 1 means a perfect match. Neither metric guarantees accurate 3D geometry.</p></div>
          <div><h3>Test conditions</h3><p>Each <a href="https://www.matthewtancik.com/nerf">synthetic object</a> used 100 calibrated views with alpha masks and 10 unseen test views. Renders were 560 px square, or 480 for Chair. Times include training through PLY export on an RTX 3050 4 GB.</p></div>
        </div>
        <p>The <a href="https://doi.org/10.5281/zenodo.1203283">Buddha</a> crop was refined by hand. No held-out scores were measured for it. LPIPS measures perceptual difference using neural features. Lower is better. LPIPS was not measured for this gallery.</p>
      </details>
    </section>
  </main>;
}
