// Original artwork: the school grounds at night. A bad-tempered willow swats a flying car.
// Car and striking limb share one loop, so their keyframe percentages in styles.css must match.

type Star = [number, number, number]
const stars: Star[] = [
  [40, 40, 1.6], [110, 95, 1], [170, 30, 1.2], [235, 70, 1], [300, 25, 1.8], [365, 90, 1],
  [430, 45, 1.3], [500, 20, 1], [560, 75, 1.5], [700, 30, 1], [760, 110, 1.4], [70, 160, 1],
  [330, 150, 1], [745, 200, 1.1],
] // prettier-ignore
const candles: [number, number][] = [
  [60, 110],
  [150, 190],
  [265, 55],
  [350, 120],
  [745, 75],
]
const towers: [number, number, number][] = [
  [62, 262, 26],
  [100, 228, 34],
  [146, 250, 22],
  [182, 272, 30],
  [226, 292, 18],
]

export function Grounds({ className = '' }: { className?: string }) {
  return (
    <svg
      className={'grounds ' + className}
      viewBox="0 0 800 450"
      // the hero shows the whole scene; sky and ground run on past the viewBox to fill the sides
      preserveAspectRatio={className === 'hero' ? 'xMidYMax meet' : 'xMidYMax slice'}
      aria-hidden="true"
    >
      {stars.map(
        ([x, y, r], i) =>
        <circle key={i} className="star" style={{ animationDelay: -i * 0.6 + 's' }} cx={x} cy={y} r={r} fill="#fff1c8" />, // prettier-ignore
      )}
      <g className="moon">
        <circle cx="690" cy="95" r="62" fill="#fff1c8" opacity="0.1" />
      <circle cx="690" cy="95" r="40" fill="#f6ebc4" />
      <circle cx="678" cy="85" r="8" fill="#dfd0a2" />
      <circle cx="702" cy="108" r="5" fill="#dfd0a2" />
      </g>

      {/* castle on its crag */}
      <g className="castle" fill="#141a36">
        <path d="M-600 450V350H0L40 318H250L300 360L330 450Z" />
        {towers.map(([x, y, w]) => (
          <path
            key={x}
            d={`M${x} 330V${y}l-4 0L${x + w / 2} ${y - 46}L${x + w + 4} ${y}h-4V330Z`}
          />
        ))}
        <path d="M50 330v-34h12v8h12v-8h12v34zM120 330v-48h62v48z" />
      </g>
      {towers.map(
        ([x, y, w], i) =>
        <rect key={x} className="window" style={{ animationDelay: -i * 1.3 + 's' }} x={x + w / 2 - 2} y={y + 12} width="4" height="9" rx="2" fill="#f2c14e" />, // prettier-ignore
      )}

      {candles.map(([x, y], i) => (
        <g key={i} className="candle" style={{ animationDelay: -i * 1.1 + 's' }}>
          <rect x={x - 2.5} y={y} width="5" height="24" rx="1.5" fill="#e9dcb8" />
          <circle cx={x} cy={y - 6} r="11" fill="#f2a93b" opacity="0.22" />
          <path className="flame" d={`M${x} ${y - 13}q5 8 0 11q-5-3 0-11z`} fill="#ffd36b" />
        </g>
      ))}

      <path d="M-600 450V404H0Q200 372 420 405T800 388H1400V450Z" className="ground" fill="#0a0d18" />

      {/* the willow */}
      <g className="loop tree" stroke="#090810" fill="none" strokeLinecap="round">
        <g className="sway a">
          <path d="M604 262Q600 190 640 140" strokeWidth="22" />
          <path d="M638 143Q655 100 632 62M638 145Q690 120 700 70M662 122l52 6" strokeWidth="7" />
          <path d="M632 62q-22-6-32 12M700 70q18-18 36-4M714 128q22 4 26 26" strokeWidth="3" />
        </g>
        <g className="sway b">
          <path d="M625 285Q690 250 705 195" strokeWidth="20" />
          <path d="M704 198Q745 180 775 120M702 205Q750 225 795 195" strokeWidth="7" />
          <path d="M775 120q-6-24 14-36M795 195q18 4 20 28M745 175l8-40" strokeWidth="3" />
        </g>
        <g className="sway c">
          <path d="M628 320Q690 320 725 290" strokeWidth="14" />
          <path d="M722 292Q760 285 790 310M722 292Q735 260 768 250" strokeWidth="5" />
        </g>
        <g className="sway d">
          <path d="M580 300Q530 290 505 250" strokeWidth="14" />
          <path d="M507 253Q495 215 510 190M507 253Q470 250 452 270" strokeWidth="5" />
          <path d="M510 190q-4-18-22-24M452 270q-18 6-22 26" strokeWidth="3" />
        </g>
        {/* striking limb */}
        <g className="loop limb">
          <path d="M594 262Q545 235 505 175" strokeWidth="24" />
          <g className="loop tip">
            <path d="M505 175Q478 140 430 150" strokeWidth="13" />
            <path
              d="M430 150q-30 6-42 32M434 150q-20-26-48-22M470 148q-6-34-30-48"
              strokeWidth="5"
            />
            <path
              d="M388 182q-14 4-18 18M386 128q-16-2-24 8M440 100q-2-14-18-18"
              strokeWidth="2.5"
            />
          </g>
        </g>
        <path
          fill="#090810"
          stroke="none"
          d="M522 420q48-14 52-62q6-48-14-100q30 14 44 2q14-8 14-32q14 36 6 62q28-10 42 2q-34 8-34 46q-4 58 62 82q-46-4-66-12l-14 18l-16-20l-30 16l2-18q-18 14-48 16z"
        />
        <path
          stroke="#2c2740"
          strokeWidth="3"
          d="M584 396q14-44 4-92M612 398q-8-40 6-84M592 345q10 8 22 0M590 318l8 6M620 314l-9 8"
        />
      </g>

      {/* impact */}
      <g transform="translate(452 182)">
        <path
          className="loop burst"
          fill="#ffe9a8"
          d="M0-46L9-13L40-30L17-2L48 12L13 12L22 44L0 18L-24 40L-13 10L-48 6L-16-5L-36-34L-8-14Z"
        />
        {[0, 1, 2, 3, 4, 5].map((i) => (
          <g key={i} transform={`rotate(${i * 60 + 20})`}>
            <path
              className="loop leaf"
              fill={i % 2 ? '#b98a3c' : '#7d9a55'}
              d="M0 0q9-9 18 0q-9 9-18 0z"
            />
          </g>
        ))}
      </g>

      {/* the car */}
      <g className="loop car">
        <g className="smoke" fill="#b9b6c8">
          <circle cx="-52" cy="10" r="8" />
          <circle cx="-68" cy="4" r="11" />
          <circle cx="-88" cy="-2" r="13" />
        </g>
        <path d="M42 4L120-12V34Z" fill="#ffe9a8" opacity="0.18" />
        <path
          d="M-44 14V-2q2-8 12-9l8-18q2-5 9-5h29q7 0 10 5l10 17l10 3q6 2 6 10v13z"
          fill="#5fb0c9"
        />
        <path d="M-20-12l6-14q1-3 4-3h9v17zM4-29h9q4 0 6 3l8 14H4z" fill="#142544" />
        <path d="M-44 6H50" stroke="#e8f4f8" strokeWidth="2.5" />
        <circle cx="45" cy="1" r="4" fill="#fff1a8" />
        <g fill="#0b0b12" stroke="#cfd6dd" strokeWidth="3">
          <circle cx="-25" cy="16" r="10" />
          <circle cx="29" cy="16" r="10" />
        </g>
      </g>
    </svg>
  )
}
