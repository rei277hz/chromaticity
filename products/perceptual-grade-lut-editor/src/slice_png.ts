const PNG_SIGNATURE = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);

const M1 = 2610 / 16384;
const M2 = 2523 / 32;
const C1 = 3424 / 4096;
const C2 = 2413 / 128;
const C3 = 2392 / 128;

function encodePq(nits: number): number {
  const light = Math.max(0, Math.min(10000, nits)) / 10000;
  const powered = light ** M1;
  return ((C1 + C2 * powered) / (1 + C3 * powered)) ** M2;
}

function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit += 1) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (const byte of bytes) {
    a = (a + byte) % 65521;
    b = (b + a) % 65521;
  }
  return ((b << 16) | a) >>> 0;
}

function uint32(value: number): Uint8Array {
  return new Uint8Array([(value >>> 24) & 0xff, (value >>> 16) & 0xff, (value >>> 8) & 0xff, value & 0xff]);
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  const body = new Uint8Array(4 + data.length);
  for (let i = 0; i < 4; i += 1) body[i] = type.charCodeAt(i);
  body.set(data, 4);
  const result = new Uint8Array(12 + data.length);
  result.set(uint32(data.length), 0);
  result.set(body, 4);
  result.set(uint32(crc32(body)), 8 + data.length);
  return result;
}

function concat(parts: Uint8Array[]): Uint8Array {
  const result = new Uint8Array(parts.reduce((total, part) => total + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    result.set(part, offset);
    offset += part.length;
  }
  return result;
}

function zlibStored(data: Uint8Array): Uint8Array {
  const blocks: Uint8Array[] = [new Uint8Array([0x78, 0x01])];
  for (let offset = 0; offset < data.length || offset === 0; ) {
    const length = Math.min(65535, data.length - offset);
    const final = offset + length >= data.length;
    const block = new Uint8Array(5 + length);
    block[0] = final ? 1 : 0;
    block[1] = length & 0xff;
    block[2] = length >>> 8;
    const inverse = (~length) & 0xffff;
    block[3] = inverse & 0xff;
    block[4] = inverse >>> 8;
    block.set(data.subarray(offset, offset + length), 5);
    blocks.push(block);
    offset += length;
  }
  blocks.push(uint32(adler32(data)));
  return concat(blocks);
}

function sample(value: number): number {
  const normalized = Math.max(0, Math.min(10, value * 2.03));
  return Math.max(0, Math.min(65535, Math.round(encodePq(normalized * 100) * 65535)));
}

export function rec2020PqPng(values: Float32Array, width: number, height: number): Uint8Array {
  if (!Number.isInteger(width) || width < 1 || !Number.isInteger(height) || height < 1 || values.length !== width * height * 3) {
    throw new Error("The PNG preview dimensions do not match its RGB pixels.");
  }
  const rowBytes = width * 6 + 1;
  const raw = new Uint8Array(rowBytes * height);
  for (let y = 0; y < height; y += 1) {
    const row = y * rowBytes;
    raw[row] = 0;
    for (let x = 0; x < width; x += 1) {
      const source = 3 * (x + y * width);
      const target = row + 1 + 6 * x;
      for (let channel = 0; channel < 3; channel += 1) {
        const value = sample(values[source + channel]);
        raw[target + 2 * channel] = value >>> 8;
        raw[target + 2 * channel + 1] = value & 0xff;
      }
    }
  }
  const ihdr = new Uint8Array(13);
  ihdr.set(uint32(width), 0);
  ihdr.set(uint32(height), 4);
  ihdr[8] = 16;
  ihdr[9] = 2;
  const cicp = new Uint8Array([9, 16, 0, 1]);
  return concat([PNG_SIGNATURE, chunk("IHDR", ihdr), chunk("cICP", cicp), chunk("IDAT", zlibStored(raw)), chunk("IEND", new Uint8Array())]);
}

export function magentaRec2020PqPng(width: number, height: number): Uint8Array {
  const values = new Float32Array(width * height * 3);
  for (let i = 0; i < values.length; i += 3) {
    values[i] = 10;
    values[i + 1] = 0;
    values[i + 2] = 10;
  }
  return rec2020PqPng(values, width, height);
}
