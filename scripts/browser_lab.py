"""Loopback-only preview of the static website, without CUDA or the job API."""
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'docs'
MODEL = ROOT / 'scratch/browser-ml/object.gguf'
SIZE = 624785280
SHA = '6764f1e0352e05ada6175b8549e77ce1281bbe03882ce1369df1b0e2134fe0f9'
URL = ('https://huggingface.co/LocalAI-io/free-splatter.cpp/resolve/'
       '96500d122d391cf039ec6105070198b813ab9a85/freesplatter-object-f16.gguf')


def cache_model():
    """Optional download for offline tests. Never overwrite an existing file."""
    digest = sha256()
    if MODEL.exists():
        with MODEL.open('rb') as source:
            for chunk in iter(lambda: source.read(2**20), b''):
                digest.update(chunk)
        if digest.hexdigest() != SHA:
            raise ValueError('Existing model does not match. Move it aside before downloading again.')
        print('Verified cached FreeSplatter-O model.')
        return
    MODEL.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=MODEL.parent,delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with urlopen(URL, timeout=120) as response, tmp.open('wb') as out:
            for chunk in iter(lambda: response.read(2**20), b''):
                if out.tell()+len(chunk)>SIZE:
                    raise ValueError('Unexpected model length')
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest()!=SHA:
            raise ValueError('Model verification failed')
        MODEL.hardlink_to(tmp)
        print('Downloaded and verified FreeSplatter-O.')
    finally:
        tmp.unlink(missing_ok=True)


class LocalServer(ThreadingHTTPServer):
    # Windows allows two listeners to bind the same port with SO_REUSEADDR.
    allow_reuse_address = False


class Site(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, '.mjs':'text/javascript'}

    def __init__(self,*args,**kwargs):
        super().__init__(*args,directory=str(SITE),**kwargs)

    def list_directory(self, path):
        self.send_error(404)

    def send_head(self):
        if self.headers.get('Host') not in ('127.0.0.1:3030','localhost:3030'):
            self.send_error(403)
            return
        if self.path != '/try/object.gguf':
            if not Path(self.translate_path(self.path)).resolve().is_relative_to(SITE):
                self.send_error(403)
                return
            return super().send_head()
        if not MODEL.is_file() or MODEL.is_symlink() or MODEL.stat().st_size!=SIZE:
            self.send_error(404)
            return
        if self.command=='HEAD':
            self.send_response(200)
            self.send_header('Content-Length',str(SIZE))
        else:
            match = re.fullmatch(r'bytes=(\d{1,10})-(\d{1,10})',self.headers.get('Range',''))
            start,end = map(int,match.groups()) if match else (-1,-1)
            if not (0<=start<=end<SIZE and end-start<26*1024**2):
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header('Content-Range',f'bytes {start}-{end}/{SIZE}')
            self.send_header('Content-Length',str(end-start+1))
        self.send_header('Content-Type','application/octet-stream')
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        if self.command=='GET':
            with MODEL.open('rb') as f:
                f.seek(start)
                self.wfile.write(f.read(end-start+1))


if __name__=='__main__':
    if '--cache-model' in sys.argv:
        cache_model()
    url='http://127.0.0.1:3030/try/index.html'
    try:
        server = LocalServer(('127.0.0.1',3030),Site)
    except OSError:
        # Reuse only a matching lab instance on a repeated double-click.
        with urlopen(url,timeout=2) as response:
            if response.read(65536)!=(SITE/'try/index.html').read_bytes():
                raise
        print('Neo3D Browser lab is already running at',url)
        if '--no-browser' not in sys.argv:
            webbrowser.open(url)
        sys.exit(0)
    with server:
        print('Neo3D Browser lab',url,flush=True)
        if '--no-browser' not in sys.argv:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
