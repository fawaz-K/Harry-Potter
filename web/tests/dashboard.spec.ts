import { test, expect } from '@playwright/test'
import { readFileSync } from 'node:fs'

test('Free Colab copies only the prepared question and passages on Send', async ({ page }) => {
  await page.route('**/api/config', (route) =>
    route.fulfill({
      json: { profiles: { colab: { enabled: true, model: 'Qwen' } }, default: 'colab' },
    }),
  )
  await page.route('**/api/chat', (route) => {
    const { conversation_id, provider } = route.request().postDataJSON()
    expect(provider).toBe('colab')
    const events = [
      ['pipeline', 'pipeline_started', 'running', { history: 'private' }],
      [
        'optimize',
        'stage_completed',
        'completed',
        {
          passages: [
            { book_id: 1, chapter_number: 2, start: 0, end: 4, text: 'Blue', extra: 'private' },
          ],
        },
      ],
      [
        'pipeline',
        'pipeline_completed',
        'completed',
        { result: { verified: false, answer: 'Ready' } },
      ],
    ]
    return route.fulfill({
      contentType: 'text/event-stream',
      body: events
        .map(
          ([stage, event, status, metadata]) =>
            'data: ' +
            JSON.stringify({
              request_id: 'test',
              conversation_id,
              timestamp: new Date().toISOString(),
              stage,
              event,
              status,
              metadata,
            }) +
            '\n\n',
        )
        .join(''),
    })
  })
  await page.goto('/')
  await page.getByLabel('Question', { exact: true }).fill('Which color?')
  await page.getByTitle('Send question').click()
  await expect(page.getByText('Copied for Colab', { exact: true })).toBeVisible()
  const input = page.getByLabel('Question', { exact: true })
  await input.press('Control+v')
  await expect(input).toHaveValue(
    'HP-RAG/1 ' +
      JSON.stringify({
        question: 'Which color?',
        evidence: [{ id: 'E1', source: 'b1:c2', start: 0, end: 4, text: 'Blue' }],
      }),
  )
})

test('Colab export recovers only prepared evidence after a timeout', async ({ page }) => {
  const question = 'Compare books 1 and 5.'
  await page.route('**/api/config', (route) =>
    route.fulfill({
      json: { profiles: { qwen: { enabled: true, model: 'test' } }, default: 'qwen' },
    }),
  )
  await page.route('**/api/chat', (route) => {
    const { conversation_id } = route.request().postDataJSON()
    const event = (stage: string, event: string, status: string, metadata: object) =>
      'data: ' +
      JSON.stringify({
        stage,
        event,
        status,
        metadata,
        conversation_id,
        request_id: 'test',
        duration: 1,
        timestamp: new Date().toISOString(),
      }) +
      '\n\n'
    const passages = Array.from({ length: 10 }, (_, i) => ({
      book_id: i < 9 ? 1 : 5,
      chapter_number: 1,
      start: i,
      end: i + 1,
      text: String(i),
      source_hash: 'private',
    }))
    return route.fulfill({
      contentType: 'text/event-stream',
      body:
        event('pipeline', 'pipeline_started', 'running', { history: 'private' }) +
        event('optimize', 'stage_completed', 'completed', { passages }) +
        event('pipeline', 'pipeline_failed', 'failed', {
          result: { failure: 'Limit', answer: 'Timed out' },
        }),
    })
  })
  await page.goto('/')
  await page.getByLabel('Question', { exact: true }).fill(question)
  await page.getByTitle('Send question').click()
  await expect(page.locator('.bubble')).toContainText('Timed out')
  await page.getByTitle('Chat history').click()
  await expect(page.locator('.history').first()).toContainText(question)
  await page.reload()
  const download = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Colab JSON' }).click()
  const file = await download
  expect(file.suggestedFilename()).toMatch(/^evidence-\w+\.json$/)
  const json = readFileSync(await file.path(), 'utf8')
  expect(json).not.toContain('private')
  const batch = JSON.parse(json)
  expect(batch.question).toBe(question)
  expect(batch.evidence).toHaveLength(8)
  expect(batch.evidence[1]).toEqual({ id: 'E2', source: 'b5:c1', start: 9, end: 10, text: '9' })
})

test('diagram controls, model, settings and mobile layout', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (err) => errors.push(err.message))
  await page.goto('/')
  await expect(page.getByLabel('Provider and model')).toBeEnabled()
  const graph = page.locator('.react-flow__viewport')
  const user = page.locator('.question')
  await expect(user).toBeInViewport()
  await expect(page.locator('.finish')).toBeInViewport()
  await expect(page.locator('.react-flow__edge')).toHaveCount(15)
  await page.evaluate(() => document.fonts.ready)
  if (process.env.CAPTURE) await page.screenshot({ path: '../docs/dashboard.png' })
  await page.getByLabel('Provider and model').selectOption('ollama')
  await expect(page.locator('.generate')).toContainText('Ollama')
  await page.getByTitle('Settings').click()
  await page.locator('dialog').getByLabel('Retrieval strategy').selectOption('both')
  await expect(page.getByLabel('Performance profile')).toHaveCSS('opacity', '1')
  await page.getByText(/Use (light|dark) theme/).click()
  await page.getByTitle('Close', { exact: true }).click()
  await expect(page.locator('form select')).toHaveValue('both')
  const initial = await graph.getAttribute('style')
  await page.getByTitle('Zoom in').click()
  await expect(graph).not.toHaveAttribute('style', initial!)
  const pos = await user.boundingBox()
  const box = await page.locator('.canvas').boundingBox()
  await page.mouse.move(box!.x + 25, box!.y + 45)
  await page.mouse.down()
  await page.mouse.move(box!.x + 105, box!.y + 120, { steps: 10 })
  await page.mouse.up()
  await expect.poll(async () => (await user.boundingBox())!.x).toBeGreaterThan(pos!.x + 50)
  await page.getByTitle('Fit to view').click()
  await expect(user).toBeInViewport()
  await page.getByRole('button', { name: 'Dense', exact: true }).click()
  await expect(page.locator('.inspector h3')).toHaveText('Dense')
  await page.getByTitle('Close details').click()
  await page.getByTitle('Full screen').click()
  await expect(page.locator('.full')).toBeVisible()
  await page.keyboard.press('Escape')
  await page.getByTitle('Hide workflow').click()
  await expect(graph).toHaveCount(0)
  await page.getByTitle('Show workflow').click()
  await page.setViewportSize({ width: 390, height: 844 })
  await page.getByRole('button', { name: 'Workflow', exact: true }).click()
  await expect(user).toBeInViewport()
  await expect(page.locator('.finish')).toBeInViewport()
  if (process.env.CAPTURE) await page.screenshot({ path: '../.runtime/mobile.png' })
  await page.getByRole('button', { name: 'Conversation', exact: true }).click()
  await expect(page.getByLabel('Question', { exact: true })).toBeVisible()
  expect(errors).toEqual([])
})

test('live loopback turn', async ({ page }) => {
  test.skip(!process.env.LIVE_QUESTION, 'Set LIVE_QUESTION to run local inference')
  test.setTimeout(640000)
  await page.goto('/')
  await page.getByLabel('Provider and model').selectOption('qwen')
  await page.locator('form select').selectOption(process.env.LIVE_STRATEGY || 'auto')
  await page.getByLabel('Question', { exact: true }).fill(process.env.LIVE_QUESTION!)
  await page.getByTitle('Send question').click()
  await expect(page.locator('.block.running').first()).toBeVisible({ timeout: 30000 })
  if (process.env.CAPTURE && process.env.LIVE_STRATEGY === 'both') {
    await expect(page.locator('.rerank.running')).toBeVisible({ timeout: 300000 })
    await expect(page.locator('.react-flow__edge.running')).toHaveCount(1)
    await page.screenshot({ path: '../docs/live-workflow.png' })
  }
  await expect(page.locator('.badge.completed,.badge.failed')).toBeVisible({ timeout: 610000 })
  await expect(page.locator('.badge')).toHaveText('Completed')
  await expect(page.locator('.finish.completed')).toBeVisible()
  await expect(page.locator('.bubble')).not.toBeEmpty()
  if (process.env.LIVE_STRATEGY === 'both') {
    await expect(page.locator('.raptor.completed')).toBeVisible()
    await expect(page.locator('.graph.completed')).toBeVisible()
  }
})

test('inspect a locally recorded stream and its citations', async ({ page }) => {
  test.skip(!process.env.TRACE, 'Set TRACE to a private SSE capture of a verified turn')
  const files = process.env.TRACE!.split(',')
  await page.goto('/')
  await page.getByLabel('Provider and model').selectOption('qwen')
  for (const file of files) {
    const data = readFileSync(file, 'utf8')
    const events = data
      .split('\n')
      .filter((l) => l.startsWith('data:'))
      .map((l) => JSON.parse(l.slice(5)))
    const question = events.find((e) => e.stage === 'question').metadata.question
    const result = events.at(-1).metadata.result
    await page.route(
      '**/api/chat',
      (route) => {
        const id = route.request().postDataJSON().conversation_id
        return route.fulfill({
          contentType: 'text/event-stream',
          body: data.replaceAll(events[0].conversation_id, id),
        })
      },
      { times: 1 },
    )
    await page.getByLabel('Question', { exact: true }).fill(question)
    await page.getByTitle('Send question').click()
    await expect(page.locator('article').last().locator('.bubble')).toContainText(result.answer)
    await expect(page.locator('.finish.completed')).toBeVisible()
  }
  if (process.env.CAPTURE)
    await page.screenshot({ path: '../docs/conversation.png', animations: 'disabled' })
  await page.locator('.source summary').first().click()
  await expect(page.locator('blockquote').first()).toBeVisible()
  await page.locator('.source summary').first().click()
  await page.getByText('Query processing', { exact: true }).click()
  await expect(page.locator('.inspector')).toContainText('standalone query')
  await page.getByTitle('Close details').click()
  await page.getByTitle('New chat').click()
  await expect(page.locator('article')).toHaveCount(0)
  await page.getByTitle('Chat history').click()
  await page.locator('.history').first().click()
  await expect(page.locator('.finish.completed')).toBeVisible()
  if (files.length > 1) await page.getByText('View trace', { exact: true }).first().click()
  await expect(page.locator('article').first()).toContainText('Viewing trace')
})

test('Listen appears on a verified answer and plays the returned audio', async ({ page }) => {
  await page.route('**/api/config', (route) =>
    route.fulfill({
      json: { profiles: { qwen: { enabled: true, model: 'Qwen' } }, default: 'qwen', speech: true },
    }),
  )
  await page.route('**/api/chat', (route) => {
    const { conversation_id } = route.request().postDataJSON()
    const result = { verified: true, answer: '**Blue** [E1].', sources: [], evidence: [] }
    const event = (name: string, metadata: object) =>
      'data: ' +
      JSON.stringify({
        request_id: 'test',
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
    expect(route.request().postDataJSON()).toEqual({ text: 'Blue.' })
    return route.fulfill({ contentType: 'audio/mpeg', body: Buffer.from('mp3') })
  })
  await page.goto('/')
  await page.getByLabel('Question', { exact: true }).fill('Which color?')
  await page.getByTitle('Send question').click()
  await page.getByRole('button', { name: 'Listen' }).click()
  await expect(page.getByLabel('Spoken answer')).toBeVisible()
})
