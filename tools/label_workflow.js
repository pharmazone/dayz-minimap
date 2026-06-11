export const meta = {
  name: 'golden-label-minimaps',
  description: 'Vision-verify each DayZ minimap and write a per-image player-label JSON sidecar',
  phases: [{ title: 'Label', detail: 'agents view overlays, pick the player, write sidecars' }],
}

const DIR = '/Users/oleksii_myrnyi/projects/DayZ'
const SRC = `${DIR}/sources`
const TOTAL = (args && args.limit) || 1286
const BATCH = (args && args.batch) || 15
const OFFSET = (args && args.offset) || 0
const nbatches = Math.ceil(TOTAL / BATCH)

const GROUND = `
You are labeling the PLAYER position marker on DayZ minimap screenshots to build a GOLDEN (human-verified) dataset.

WHAT THE PLAYER MARKER LOOKS LIKE (verified):
- A SMALL SOLID CYAN/TEAL DISC (filled circle) with a LIGHTER (white / light-cyan) DIRECTIONAL ARROW inside it. The arrow shows facing.
- Marker diameter is ~3% of the image side (~14px at 467x467, ~10px at 312x312).
- There is EXACTLY ONE player per image (occasionally zero if off-map/absent).

DECOYS — DO NOT pick these:
- WAYPOINTS = HOLLOW cyan RINGS (dark center) usually with a TAIL / leader-line. Cyan but hollow + tailed. Often several per image.
- POI symbols = WHITE diamond-with-a-bar landmark icons (not cyan).
- Place LABELS = white Cyrillic text (not cyan).
- RED contamination-zone outlines, and the bottom-right "ZOOM/ПРИБЛИЖЕНИЕ" HUD.
KEY TEST: the player is the SOLID, high-fill cyan disc (often the one with the brightest/most-saturated center and an internal arrow); waypoints are hollow rings with tails.

TOOLS:
- A helper prints candidate cyan blobs (with EXACT pixel coords + fill ratio) and saves an overlay image showing them numbered, with a zoom strip. Higher 'fill' = more disc-like (player); low fill = hollow ring (waypoint).
`

function rangeFor(k) {
  const start = OFFSET + k * BATCH + 1            // 1-based line numbers for sed
  const end = Math.min(OFFSET + (k + 1) * BATCH, OFFSET + TOTAL)
  return { start, end }
}

const RESULT_SCHEMA = {
  type: 'object', additionalProperties: false,
  required: ['processed', 'skipped', 'results'],
  properties: {
    processed: { type: 'integer' },
    skipped: { type: 'integer' },
    results: {
      type: 'array',
      items: {
        type: 'object', additionalProperties: false,
        required: ['image', 'present', 'x', 'y', 'angle_deg', 'confidence', 'source', 'needs_review'],
        properties: {
          image: { type: 'string' },
          present: { type: 'boolean' },
          x: { type: ['integer', 'null'] },
          y: { type: ['integer', 'null'] },
          angle_deg: { type: ['number', 'null'] },
          confidence: { type: 'number' },
          source: { type: 'string', enum: ['vision', 'manual_estimate', 'absent'] },
          needs_review: { type: 'boolean' },
        },
      },
    },
  },
}

phase('Label')

const thunks = []
for (let k = 0; k < nbatches; k++) {
  const { start, end } = rangeFor(k)
  thunks.push(() => agent(`${GROUND}

YOUR BATCH: minimap images number ${start} to ${end} (1-based) in the sorted list.

STEP 1 — get your file list:
  ls ${SRC}/*.png | sort | sed -n '${start},${end}p'

STEP 2 — for EACH file path P (with stem = filename without .png):
  (a) IDEMPOTENT: if ${SRC}/<stem>.json already exists (check with: test -f ${SRC}/<stem>.json && echo EXISTS), SKIP it (count as skipped), do not redo.
  (b) Run the overlay helper:
        uv run --directory ${DIR} python tools/make_overlay.py "P" /tmp/dayz_overlays
      It prints one JSON line: {image,width,height,expected_marker_px,overlay,candidates:[{x,y,w,h,area,fill,sat}, ...]} (candidates are 0-indexed in the order printed, matching the numbers drawn on the overlay).
  (c) VIEW the overlay PNG (the "overlay" path) with the Read tool. Study the full map + the numbered zoom strip.
  (d) DECIDE which candidate index is the PLAYER (solid cyan disc + internal arrow; NOT a hollow ring/tail waypoint, NOT white POI/text):
      - If a candidate IS the player: use that candidate's EXACT x,y from the JSON. source="vision".
      - If the player is clearly visible but NOT among candidates: source="manual_estimate", needs_review=true, give your best (x,y) in REAL image pixels (note: for 312px images the overlay's top view is shown at 2x, so halve any pixel you read off it; coordinates in the printed JSON are already real pixels).
      - If NO player marker is visible anywhere: present=false, x=null, y=null, source="absent".
      - confidence in 0..1 (how sure you are it's the player vs a decoy).
  (e) FACING ANGLE (best-effort): direction the internal arrow points, as a COMPASS bearing in degrees (0=up/North, 90=right/East, 180=down, 270=left), clockwise. If you cannot tell, use null.
  (f) WRITE the sidecar with the Write tool to ${SRC}/<stem>.json with EXACTLY this shape:
      {"image":"<stem>.png","width":W,"height":H,"marker_px":<expected_marker_px>,
       "player":{"present":<bool>,"x":<int|null>,"y":<int|null>,"angle_deg":<num|null>,"confidence":<0..1>},
       "source":"vision|manual_estimate|absent","needs_review":<bool>,"note":"<short or empty>"}

Work carefully image-by-image. Prefer the SOLID high-fill cyan disc. When two cyan blobs touch/merge, pick the center of the solid disc part.

Return the schema: processed (newly written), skipped (already had sidecar), and the results array for images you wrote this run.`,
    { label: `label:${start}-${end}`, phase: 'Label', schema: RESULT_SCHEMA })
  )
}

const batches = await parallel(thunks)
const flat = batches.filter(Boolean).flatMap(b => b.results || [])
const processed = batches.filter(Boolean).reduce((s, b) => s + (b.processed || 0), 0)
const skipped = batches.filter(Boolean).reduce((s, b) => s + (b.skipped || 0), 0)
const present = flat.filter(r => r.present).length
const absent = flat.filter(r => !r.present).length
const review = flat.filter(r => r.needs_review).length
log(`processed=${processed} skipped=${skipped} present=${present} absent=${absent} needs_review=${review}`)

return { processed, skipped, present, absent, needs_review: review,
         batches_ok: batches.filter(Boolean).length, batches_total: nbatches,
         results: flat }
