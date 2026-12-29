import Link from 'next/link';

export default function Brand() {
  return <Link href="/" aria-label="Neo3D home" className="brand">
    <svg width="31" height="33" viewBox="0 0 32 34" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinejoin="round">
          <path d="M16 2 30 10 16 18 2 10Z" fill="currentColor"/>
          <path d="m2 16 14 8 14-8M2 22l14 8 14-8"/>
        </svg>Neo3D
  </Link>;
}
