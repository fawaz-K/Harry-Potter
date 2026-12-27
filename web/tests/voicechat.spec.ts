import { test, expect, type Page } from '@playwright/test'
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'

const rate = 16000
// Silence, or one second of tone followed by silence.
function wav(seconds: number, tone: number) {
  const data = Buffer.alloc(rate * seconds * 2)
  for (let i = 0; i < rate * tone; i++)
    data.writeInt16LE(Math.round(9000 * Math.sin(i / 3) * (i % 3200 < 2400 ? 1 : 0.2)), i * 2)
  const head = Buffer.alloc(44)
  head.write('RIFF')
  head.writeUInt32LE(36 + data.length, 4)
  head.write('WAVEfmt ', 8)
  head.writeUInt32LE(16, 16)
  head.writeUInt16LE(1, 20)
  head.writeUInt16LE(1, 22)
  head.writeUInt32LE(rate, 24)
  head.writeUInt32LE(rate * 2, 28)
  head.writeUInt16LE(2, 32)
  head.writeUInt16LE(16, 34)
  head.write('data', 36)
  head.writeUInt32LE(data.length, 40)
  return Buffer.concat([head, data])
}
const file = join(tmpdir(), 'voicechat-test.wav')
writeFileSync(file, wav(5, 1))

test.use({
  permissions: ['microphone'],
  launchOptions: {
    args: [
      '--use-fake-device-for-media-stream',
      '--use-fake-ui-for-media-stream',
      '--use-file-for-fake-audio-capture=' + file,
    ],
  },
})

async function setup(page: Page, result: object) {
  const calls = { transcribe: 0, chat: 0, speech: 0 }
  await page.route('**/api/config', (route) =>
    route.fulfill({
      json: {
        profiles: { qwen: { enabled: true, model: 'Qwen' } },
        default: 'qwen',
        speech: true,
      },
    }),
  )
  await page.route('**/api/transcribe', (route) => {
    calls.transcribe++
    return route.fulfill({ json: { text: 'Who teaches Potions?' } })
  })
  await page.route('**/api/chat', (route) => {
    calls.chat++
    const { conversation_id } = route.request().postDataJSON()
    const event = (name: string, metadata: object) =>
      'data: ' +
      JSON.stringify({
        request_id: 'test' + calls.chat,
        conversation_id,
        timestamp: new Date().toISOString(),
        stage: 'pipeline',
        event: name,
        status: 'completed',
        metadata,
      }) +
      '\n\n'
    return route.fulfill({
      contentType: 'text/event-stream',
      body: event('pipeline_started', {}) + event('pipeline_completed', { result }),
    })
  })
  await page.route('**/api/speech', (route) => {
    calls.speech++
    return route.fulfill({ contentType: 'audio/wav', body: wav(1, 0) })
  })
  await page.goto('/')
  await page.getByTitle(/^Voice chat/).click()
  return calls
}

// An unverified reply is an abstention, which voice chat must still read aloud.
test('one click keeps the conversation going until End', async ({ page }) => {
  const calls = await setup(page, {
    verified: false,
    answer: 'No.',
    sources: [],
    evidence: [],
  })
  await expect.poll(() => calls.speech, { timeout: 40000 }).toBeGreaterThanOrEqual(2)
  expect(calls.chat).toBeGreaterThanOrEqual(2)
  await page.getByTitle('End voice chat').click()
  const sent = calls.transcribe
  await page.waitForTimeout(6000)
  expect(calls.transcribe).toBe(sent)
  await expect(page.getByTitle(/^Voice chat/)).toBeVisible()
})

test('a failed answer ends voice chat and says why', async ({ page }) => {
  await setup(page, { failure: 'Limit', answer: 'Timed out', verified: false })
  await expect(page.getByRole('status').filter({ hasText: 'Timed out' })).toBeVisible()
  await expect(page.getByTitle(/^Voice chat/)).toBeVisible()
})
