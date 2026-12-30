// Static preview only. No upload endpoints or access to project files outside docs.
import {createServer} from 'node:http'
import {readFile,realpath} from 'node:fs/promises'
import path from 'node:path'
import {fileURLToPath} from 'node:url'

const root=await realpath(fileURLToPath(new URL('../docs',import.meta.url)))
const types={'.html':'text/html; charset=utf-8','.css':'text/css','.js':'text/javascript',
  '.mjs':'text/javascript','.json':'application/json','.png':'image/png','.webp':'image/webp',
  '.splat':'application/octet-stream','.md':'text/plain; charset=utf-8'}
const port=Number(process.env.PORT||4177)
createServer(async(req,res)=>{
  try{
    if(req.method!=='GET'||!['localhost:'+port,'127.0.0.1:'+port].includes(req.headers.host))throw Error()
    let pathname=decodeURIComponent(new URL(req.url,'http://localhost').pathname)
    if(!/^\/[\w.\/-]*$/.test(pathname)||pathname.includes('..'))throw Error()
    if(pathname.endsWith('/'))pathname+='index.html'
    const file=await realpath(path.join(root,pathname))
    if(!file.startsWith(root+path.sep)||!Object.hasOwn(types,path.extname(file)))throw Error()
    const data=await readFile(file)
    res.writeHead(200,{'Content-Type':types[path.extname(file)],'Cache-Control':'no-cache',
      'X-Content-Type-Options':'nosniff'})
    res.end(data)
  }catch{res.writeHead(404);res.end('Not found')}
}).listen(port,'127.0.0.1',()=>console.log('Neo3D · http://127.0.0.1:'+port+'/lab/'))
