// Fail-closed batch execution check for data-only ECharts options.
import fs from 'node:fs';
import readline from 'node:readline';
import * as echarts from 'echarts';

function arg(name) {
  const index = process.argv.indexOf(name);
  return index >= 0 ? process.argv[index + 1] : null;
}

const inputPath = arg('--input');
const outputPath = arg('--output');
if (!inputPath || !outputPath) throw new Error('Usage: node check_echarts_batch.mjs --input FILE --output FILE');

const reader = readline.createInterface({input: fs.createReadStream(inputPath, {encoding: 'utf8'}), crlfDelay: Infinity});
const output = fs.createWriteStream(outputPath, {encoding: 'utf8'});
for await (const line of reader) {
  if (!line.trim()) continue;
  let id = null;
  let status = {id, exec_ok: false, error: null};
  try {
    const row = JSON.parse(line);
    id = row.id;
    status.id = id;
    const option = row.echarts_option;
    const serialized = JSON.stringify(option);
    if (!option || typeof option !== 'object' || Array.isArray(option)) throw new Error('Option is not an object');
    if (serialized.length > 4000000) throw new Error('Option exceeds size guard');
    if (/https?:\/\/|file:\/\/|javascript:|data:image/i.test(serialized)) throw new Error('External asset is forbidden');
    const chart = echarts.init(null, null, {renderer: 'svg', ssr: true, width: 900, height: 600});
    try {
      chart.setOption({...option, animation: false}, {notMerge: true, lazyUpdate: false});
      const svg = chart.renderToSVGString();
      if (!svg.includes('<svg') || svg.length < 200) throw new Error('Empty render');
      status.exec_ok = true;
      status.svg_bytes = Buffer.byteLength(svg);
      status.echarts_version = echarts.version;
    } finally {
      chart.dispose();
    }
  } catch (error) {
    status.error = String(error?.message ?? error).slice(0, 500);
  }
  output.write(JSON.stringify(status) + '\n');
}
output.end();
