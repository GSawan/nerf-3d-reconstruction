// Only the pinned FreeSplatter-O FP16 conversion has this exact tensor layout.
// Validate each group before sending its bytes to a shader. Never trust arbitrary
// GGUF metadata for buffer sizes or shader generation.
export const MODEL_URL = 'https://huggingface.co/LocalAI-io/free-splatter.cpp/resolve/96500d122d391cf039ec6105070198b813ab9a85/freesplatter-object-f16.gguf';
export const MODEL_SIZE = 624785280;
const HEADER = 12416, SHARED = 20596480, BLOCK = 25174016;
const hashes = [
  '536d82a01414dccc9b11f901ecc2fed6c91473b139ec31d9e152a49e689decfa',
  'c34da5be6a4e2aef151e184a4023c59d04f3083c015ce6ce598090370dcaaa7a',
  'e6a62b3f24bdd9366f22a46115f499d12e992096dd2fe63f73b1077508e4fa58',
  'f0fc316bb048c54086f6c52328718e93472b5e2d67d05c0a2cc7e14cecfb0a70',
  'dab53cc209d87c148a1e136c913b82b08715ce9f85c6bf2b4a64399f81ad1f68',
  '6e0ab9b5f0edcf8adba488f6995b7192d0b32166f6c2dadca95ec5a302916e2a',
  '9fb8c926fb1c8ebe2bcc45b5c844c2265e895058c9d5f00144f2f98ec04e91bb',
  '920917cd75a7f3a768f435bb722da28ecad72147b277eed9750dbf1efa46a688',
  'ec368a3b0f402106275ebaf31caad95b6355c10c7a036aaff13a8769807a09fb',
  '72a9eb70be07820e4510236f11950985834f80ec0686fe72377431910854ab76',
  '346afcd277be7a87f5ea69e43b1f73a6b4a5fce1cc6e2d0ed33aaca7124bfe78',
  'eda8593313ec57a9d4f1254d4b53fd96bfbbfc8626926bd65ad033e1499e8d87',
  '373ee1886453eef6056d60f36ce73a378d7a675d5d7521ddf308a2b0dd80a66b',
  '36f8fbf4200397ed73240ded19459b560a1147bde4a29ac60ee00f9217eb4ca2',
  '42cd0523d625be5b22339d9d40a2f87b085e1eda18e55aa169033c44d62c5742',
  '762db7b1ca4575461dcf2bb7a5abd2c34cd0d3fe540553b03976fa5ecb38b944',
  '410338c3812b5e1d29646a03bcbabe07f5a7ff94d8e4dfa5e1ce5c23a7b95091',
  '1137984ce8b978e8eeae5f6bdbde87fdd36dfca5c6bec3f0977bda94af88773e',
  'cd6e7a2111a6e4d0ea50bfbc3ddbf7ab437768529c39c54b56398723eb3484e5',
  '440348748c69a1c3b69d17853573234a74609a71835d8c0fffe3ad66e12d1e2b',
  '73a89cd09b5b9a00be34cb3709b9ff2b62885042292d0d6c23ea5f791d9aa2e8',
  'f9a0bf64428e85646c9704e2e7754965057486801dd91a5c280d800d1cf94696',
  '91c3449eaea825ec9871c2c89a77882c168faf5219a826b95cb04141159a1135',
  '6c8e93b7016bc7a8c101a2c8ba7ac4ff631c43af8129e5367862d613e2f668b9',
  'b0080565593655b07f4151623c1a5af4142a85cf9ee8e7000720a26c48c60875'
];

export async function weights(file, layer) {
  if (file.size !== MODEL_SIZE || !Number.isInteger(layer) || layer < -1 || layer >= 24)
    throw Error('Choose the 625 MB FreeSplatter object FP16 GGUF file.');
  const start = layer === -1 ? 0 : HEADER + SHARED + layer * BLOCK;
  const bytes = await file.slice(start, layer === -1 ? HEADER + SHARED : start + BLOCK).arrayBuffer();
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const hex = Array.from(digest, x => x.toString(16).padStart(2,'0')).join('');
  if (hex !== hashes[layer+1]) throw Error('Model verification failed. Download the original object FP16 file again.');
  // Tensor offsets are relative to the start of this verified group.
  const vector = (offset, length) => new Uint8Array(bytes, offset, length);
  if (layer === -1) return {
    patch: vector(HEADER, 786432), position: vector(HEADER+786432, 16777216),
    views: vector(HEADER+17563648, 8192), norm: vector(HEADER+17571840, 4096),
    head: vector(HEADER+17575936, 3014656), bias: vector(HEADER+20590592, 5888)
  };
  return {
    norm1: vector(0,4096), q: vector(4096,2097152), k: vector(2101248,2097152),
    v: vector(4198400,2097152), out: vector(6295552,2097152), norm2: vector(8392704,4096),
    up: vector(8396800,8388608), down: vector(16785408,8388608)
  };
}
