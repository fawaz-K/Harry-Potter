import { test, expect } from '@playwright/test'

test.use({
  permissions: ['microphone'],
  launchOptions: {
    args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'],
  },
})

test('a spoken question lands in the box without being sent', async ({ page }) => {
  await page.route('**/api/config', (route) =>
    route.fulfill({
      json: { profiles: { qwen: { enabled: true, model: 'Qwen' } }, default: 'qwen', speech: true },
    }),
  )
  let sent = 0
  await page.route('**/api/chat', (route) => {
    sent++
    return route.abort()
  })
  await page.route('**/api/transcribe', (route) => {
    expect(route.request().headers()['content-type']).toContain('audio/')
    expect(route.request().postDataBuffer()!.length).toBeGreaterThan(0)
    return route.fulfill({ json: { text: 'Who teaches Potions?' } })
  })
  await page.goto('/')
  await page.getByTitle('Speak a question (sends audio to ElevenLabs)').click()
  await page.waitForTimeout(500)
  await page.getByTitle('Stop recording').click()
  await expect(page.getByLabel('Question', { exact: true })).toHaveValue('Who teaches Potions?')
  expect(sent).toBe(0)
})
