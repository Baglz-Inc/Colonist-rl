// Parity test: the exported ONNX model in onnxruntime-node must give the PyTorch outputs that
// colonist_rl.export_onnx stored in the fixture.
// Usage: node scripts/onnx-parity.mjs [model.onnx] [fixture.json]
import { readFileSync } from 'node:fs'
import * as ort from 'onnxruntime-node'

const model = process.argv[2] ?? '../models/hard.onnx'
const fixture = JSON.parse(readFileSync(process.argv[3] ?? '../models/onnx_fixture.json', 'utf8'))

const feeds = {}
for (const [name, t] of Object.entries(fixture.inputs)) {
  feeds[name] = new ort.Tensor('float32', Float32Array.from(t.data), t.shape)
}
const session = await ort.InferenceSession.create(model)
const out = await session.run(feeds)

const maxDiff = (a, b) => a.reduce((m, x, i) => Math.max(m, Math.abs(x - b[i])), 0)
const dl = maxDiff(out.logits.data, fixture.logits)
const dv = maxDiff(out.value.data, fixture.value)

// The arg-max over legal actions must also agree.
const n = fixture.inputs.tiles.shape[0]
const A = fixture.logits.length / n
let agree = 0
for (let i = 0; i < n; i++) {
  let bestRef = -1, bestGot = -1, vr = -Infinity, vg = -Infinity
  for (let a = 0; a < A; a++) {
    if (!fixture.mask[i * A + a]) continue
    if (fixture.logits[i * A + a] > vr) { vr = fixture.logits[i * A + a]; bestRef = a }
    if (out.logits.data[i * A + a] > vg) { vg = out.logits.data[i * A + a]; bestGot = a }
  }
  if (bestRef === bestGot) agree++
}

const ok = dl < fixture.tolerance && dv < fixture.tolerance && agree === n
console.log(JSON.stringify({ model, samples: n, max_abs_diff_logits: dl, max_abs_diff_value: dv, argmax_agree: `${agree}/${n}`, pass: ok }))
process.exit(ok ? 0 : 1)
