import type { Turn } from './chat'

// Original pixel apprentice. One character per pixel; "." is transparent.
const ink: Record<string, string> = {
  o: '#1b1530',
  h: '#1f7a72',
  d: '#14534f',
  s: '#e8b58a',
  g: '#f2c14e',
  y: '#fff1a8',
  b: '#5a3a2a',
  p: '#f3e7c6',
  r: '#a8323e',
  w: '#ffffff',
}
const body = `
......oooo......
....oohhhhoo....
...ohhhhhhhho...
...ohhddddhho...
..ohhdssssdhho..
..ohdssssssdho..
..ohdssssssdho..
..ohhdssssdhho..
...ohhgggghho...
...ohhhgghhho...
..ohhhhhhhhhho..
..ohdhhhhhhdho..
.ohhdhhhhhhdhho.
.osddhhhhhhddso.
..odhhhhhhhhdo..
..odhhhhhhhhdo..
.odhhhhhhhhhhdo.
.oggggggggggggo.
...obbbo.obbbo..
...ooooo.ooooo..`
const props = {
  idle: [14, 10, '..o..\n.ooo.\noyyyo\noygyo\noyyyo\n.ooo.'],
  search: [4, 12, 'oooooooo\noppoopoo\nopooopoo\noppooppo\norrrrrro\noooooooo'],
  sort: [13, 11, 'oooooo\norrrro\noooooo\noggggo\noooooo\noppppo\noooooo'],
  write: [11, 10, '......w\n.....ww\noooooww\nopppwpo\nopooppo\nopppppo\nooooooo'],
  check: [13, 8, '.ooo..\nowyyo.\noyyyo.\noyyyo.\n.ooo..\n....oo'],
  happy: [0, 0, '.g................g.\nggg..............ggg\n.g................g.'],
  unsure: [15, 0, '.ggg.\ng...g\n...g.\n..g..\n.....\n..g..'],
} as const
export type Pose = keyof typeof props

function pixels(art: string, dx: number, dy: number) {
  return art
    .trim()
    .split('\n')
    .flatMap((row, y) =>
      [...row].map((c, x) =>
        ink[c] ? (
          <rect key={x + ',' + y} x={x + dx} y={y + dy} width="1.02" height="1.02" fill={ink[c]} />
        ) : null,
      ),
    )
}

const poses: Record<string, Pose> = {
  analyze: 'search',
  route: 'search',
  encode: 'search',
  retrieve: 'search',
  hybrid: 'search',
  raptor: 'search',
  graph: 'search',
  aggregate: 'sort',
  rerank: 'sort',
  optimize: 'sort',
  assess: 'check',
  generate: 'write',
  verify: 'check',
  correct: 'check',
}
export const poseFor = (stage?: string): Pose => poses[stage || ''] || 'idle'

export function poseOf(turn?: Turn): Pose {
  const result = turn?.events.at(-1)?.metadata.result
  // insufficient_evidence covers both abstention and a request to clarify.
  if (turn?.error || result?.failure || result?.insufficient_evidence) return 'unsure'
  if (result) return result.verified ? 'happy' : 'idle'
  return poseFor(turn?.events.findLast((e) => e.event === 'stage_started')?.stage)
}

export type Face = 'watch' | 'think' | 'talk'

export function Archivist({
  pose = 'idle',
  className = '',
  face,
  look = 0,
}: {
  pose?: Pose
  className?: string
  face?: Face
  look?: number
}) {
  const [x, y, art] = props[pose]
  const eyes = face === 'watch' ? [look, 1] : face === 'think' ? [1, -1] : [0, 0]
  return (
    <svg
      className={'archivist ' + pose + ' ' + className}
      viewBox="0 0 20 20"
      shapeRendering="crispEdges"
      aria-hidden="true"
    >
      <g transform="translate(2 0)">
        {pixels(body, 0, 0)}
        <g transform={`translate(${eyes[0]} ${eyes[1]})`}>
          <path fill={ink.o} d="M6 5h1v1h-1zM9 5h1v1h-1z" />
          <path className="blink" fill={ink.s} d="M6 5h1v1h-1zM9 5h1v1h-1z" />
        </g>
        {face === 'talk' && (
          <rect className="mouth" x="7" y="7" width="2" height="1" fill={ink.o} />
        )}
      </g>
      <g className="prop">{pixels(art, x, y)}</g>
    </svg>
  )
}
