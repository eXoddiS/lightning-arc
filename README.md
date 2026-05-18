# LightningArc.js

A reusable procedural lightning-net effect for [Three.js](https://threejs.org/).

LightningArc builds a crackling net of electric arcs that thread between a set
of nodes — points, meshes, anything with a position. Arcs are organized into
multi-hop **chains** that walk from node to node, so the lightning snakes
through the scene like a real arc instead of drawing isolated point-to-point
strikes. A custom bolt shader gives each arc a hot white core, a two-axis color
gradient, and a glow that stays under control instead of blowing out.

It's a small drop-in: copy one file, give it a scene and some nodes, call
`update()` each frame.

## Demo

**▶ [Try it live](https://exoddis.github.io/lightning-arc/lightning_arc_demo.html)**

Or open `lightning_arc_demo.html` locally for an interactive showcase — a cluster of
black-chrome ball bearings with lightning arcing between them, full controls,
and a cursor node that the bolts reach toward when you move the mouse near the
cluster.

> **Note:** the demo loads `LightningArc.js` as an ES module, so it must be
> served over `http://`, not opened directly from disk. Run a local server in
> the project folder — for example `python -m http.server` — then visit
> `http://localhost:8000/lightning_arc_demo.html`.

## Requirements

- Three.js **r160** or compatible.

LightningArc bundles its only other dependency (the `LightningStrike` geometry
and `SimplexNoise`, both from the Three.js examples) directly inside the file,
so Three.js is the single thing you need to provide.

## Install

Copy `LightningArc.js` into your project. That's it.

## Usage

```js
import * as THREE from 'three';
import { LightningArc } from './LightningArc.js';

// some objects for the lightning to connect — anything with a .position
const nodes = myMeshes;   // Object3D[]  (or [{ position: Vector3 }, ...])

const arc = new LightningArc(scene, {
  nodes,
  gapMin: 1.0,    // a hop reaches a node between gapMin and gapMax away
  gapMax: 3.0,    // (scene units)
  glow:   5.0,
});

// in your animation loop:
function animate() {
  arc.update(clock.getElapsedTime());
  renderer.render(scene, camera);
}
```

The nodes can move freely — the bolts re-anchor to live positions every frame.

### Glow needs bloom

The bolts get their halo from a bloom post-processing pass. Without bloom they
render as flat colored tubes. If your project doesn't already have bloom, add a
standard `UnrealBloomPass` — the demo file shows the full setup.

## Options

All options are optional. Defaults shown.

| Option        | Default      | Description |
|---------------|--------------|-------------|
| `nodes`       | `[]`         | Nodes to connect — `Object3D[]` or `[{ position: Vector3 }]`. |
| `chainCount`  | `6`          | Number of independent arc chains. |
| `chainMaxLen` | `6`          | Max hops per chain. Pool size = `chainCount * chainMaxLen`. |
| `chainHops`   | `3`          | Active hops per chain. `1` gives single point-to-point bolts. |
| `gapMin`      | `1.0`        | Minimum hop distance, in scene units. |
| `gapMax`      | `3.0`        | Maximum hop distance, in scene units. |
| `crackle`     | `5`          | Retarget interval base — lower means faster, busier jumping. |
| `radius`      | `0.05`       | Bolt tube radius. |
| `glow`        | `5.0`        | Glow intensity. Saturates gracefully — high values won't wash out. |
| `blendMode`   | `'Additive'` | `'Additive'`, `'Normal'`, `'Multiply'`, `'Subtractive'`, or `'None'`. |
| `colorCore`   | `0xffffff`   | Hot core color (the bright center of each bolt). |
| `colorEdgeA`  | `0x4aa8ff`   | Fringe color at the source end of a bolt. |
| `colorEdgeB`  | `0xa64aff`   | Fringe color at the target end of a bolt. |
| `shellCull`   | `false`      | If `true`, only outer "surface" nodes emit — for dense packed clusters. |
| `shellDepth`  | `0.70`       | Shell cutoff, as a fraction of the maximum node contact count. |

### Inactive nodes

A node may carry an `active` property. Set it to `false` to make that node
dormant — no bolts will attach — without removing it from the set. Useful for
interactive nodes that come and go, such as a cursor-following node:

```js
const cursorNode = { position: new THREE.Vector3(), active: false };
// later, each frame: cursorNode.active = isCursorNearTheScene;
```

## API

| Method | Description |
|--------|-------------|
| `new LightningArc(scene, options)` | Create the effect and add it to the scene. |
| `update(t)` | Advance the effect. Call once per frame with an increasing time. |
| `setNodes(nodes)` | Replace the set of nodes the arcs connect. |
| `setOption(key, value)` | Live-change a single option, e.g. `setOption('glow', 8)`. |
| `setVisible(v)` | Show or hide the whole effect. |
| `dispose()` | Remove from the scene and free GPU resources. |

Most options are live-settable through `setOption` — `glow`, `chainHops`,
`crackle`, `gapMin`, `gapMax`, `radius`, `colorCore`, `colorEdgeA`,
`colorEdgeB`, and `blendMode`.

## How it works

Each frame, LightningArc picks emitter nodes and walks a path of hops through
the gap-distance band, assigning each hop to one bolt from a pooled set of
[`LightningStrike`](https://github.com/mrdoob/three.js) generators. Chains
retarget on independent, jittered timers so the net crackles asynchronously
rather than blinking in unison. Each bolt is drawn with a custom shader: the
tube's cross-section runs from a hot core color to an edge color, the edge
color itself shifts from source to target along the bolt's length, and the
glow is applied through a saturating curve so it brightens without ever
blowing out the frame.

## License

MIT.

This project bundles two unmodified components from the Three.js project,
used under Three.js's MIT license: `LightningStrike`
(`examples/jsm/geometries/LightningStrike.js`) and `SimplexNoise`
(`examples/jsm/math/SimplexNoise.js`). They are inlined verbatim — only their
import/export lines adjusted — so that Three.js remains the only external
dependency. All credit for those components belongs to their original authors
(yomboprime and the Three.js contributors). The `LightningArc` class itself —
the chain system, targeting, bolt shader, and API — is original work.
