// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const connectButton = document.getElementById("connectButton")
const resetButton = document.getElementById("resetButton")
const statusText = document.getElementById("statusText")
const remoteVideo = document.getElementById("remoteVideo")
const firstFramePreview = document.getElementById("firstFramePreview")
const promptInput = document.getElementById("promptInput")
const imageInput = document.getElementById("imageInput")
const imageName = document.getElementById("imageName")
const updateInputButton = document.getElementById("updateInputButton")
const eventLog = document.getElementById("eventLog")
const logState = document.getElementById("logState")
const modelValue = document.getElementById("modelValue")
const resolutionValue = document.getElementById("resolutionValue")
const framesValue = document.getElementById("framesValue")
const fpsValue = document.getElementById("fpsValue")
const keyButtons = Array.from(document.querySelectorAll("[data-key]"))

const allowedKeys = new Set(["w", "a", "s", "d", "up", "down", "left", "right"])
const keyAliases = new Map([
  ["arrowup", "up"],
  ["arrowdown", "down"],
  ["arrowleft", "left"],
  ["arrowright", "right"],
])
const heartbeatIntervalMs = 2000
const connectFallbackTimeoutMs = 6000

let peerConnection = null
let controlChannel = null
let connectPromise = null
let heartbeatTimer = null
let connectTimeoutTimer = null
let httpPollTimer = null
let connected = false
let httpMode = false
let httpChunkRequestInFlight = false
let latestHttpChunkIndex = -1
let selectedImageFile = null
let keySequence = 0
let iceServers = []

let mediaSource = null
let sourceBuffer = null
let mseMime = null
let mseFailed = false
const mseAppendQueue = []
let mseFetchChain = Promise.resolve()

const activeKeys = new Set()
const heldKeyOrder = new Map()
const keySources = new Map()

const metrics = {
  model: "--",
  resolution: "--",
  frames: null,
  fps: null,
}

function normalizeKey(key) {
  const normalized = String(key || "").trim().toLowerCase()
  return keyAliases.get(normalized) || normalized
}

function setStatus(message, state = "idle") {
  statusText.textContent = message
  document.body.dataset.state = state
  if (logState) {
    logState.textContent = state === "idle" ? "Waiting" : message
  }
}

function logEvent(message, { level = "info" } = {}) {
  const entry = document.createElement("div")
  entry.className = "logEntry"
  if (level === "error") {
    entry.classList.add("is-error")
  }
  const time = document.createElement("time")
  time.textContent = `[${new Date().toLocaleTimeString([], { hour12: false })}]`
  const body = document.createElement("span")
  body.textContent = message
  entry.append(time, body)
  eventLog.prepend(entry)
  while (eventLog.children.length > 50) {
    eventLog.lastElementChild.remove()
  }
}

function renderMetrics() {
  modelValue.textContent = metrics.model
  resolutionValue.textContent = metrics.resolution
  framesValue.textContent = metrics.frames === null ? "--" : String(metrics.frames)
  fpsValue.textContent = metrics.fps === null ? "--" : String(Math.round(metrics.fps))
}

function preferHttpTransport() {
  const params = new URLSearchParams(window.location.search)
  const forcedTransport = String(params.get("transport") || "").trim().toLowerCase()
  if (forcedTransport === "http") {
    return true
  }
  if (forcedTransport === "webrtc") {
    return false
  }
  const host = window.location.hostname.toLowerCase()
  return host.endsWith("seetacloud.com") || window.location.port === "8443"
}

function applyInitialScene(scene) {
  if (typeof scene.prompt === "string") {
    promptInput.value = scene.prompt
  }
  if (typeof scene.model === "string") {
    metrics.model = scene.model
  }
  if (scene.resolution && typeof scene.resolution === "object") {
    const width = Number(scene.resolution.width)
    const height = Number(scene.resolution.height)
    if (Number.isFinite(width) && Number.isFinite(height)) {
      metrics.resolution = `${width}x${height}`
    }
  }
  if (scene.has_first_frame) {
    firstFramePreview.src = `${scene.first_frame_url}?t=${Date.now()}`
  }
  if (Array.isArray(scene.ice_servers)) {
    iceServers = scene.ice_servers
  }
  renderMetrics()
}

async function loadInitialScene() {
  const response = await fetch("/api/session/initial_scene")
  if (!response.ok) {
    throw new Error(`initial scene failed (${response.status})`)
  }
  applyInitialScene(await response.json())
}

async function updateSessionInput() {
  if (connected || peerConnection) {
    logEvent("input is locked after connecting", { level: "error" })
    return
  }
  const prompt = promptInput.value.trim()
  const hasPrompt = prompt.length > 0
  const hasImage = selectedImageFile !== null
  if (!hasPrompt && !hasImage) {
    logEvent("nothing to update", { level: "error" })
    return
  }
  const form = new FormData()
  if (hasPrompt) {
    form.append("prompt", prompt)
  }
  if (hasImage) {
    form.append("image", selectedImageFile, selectedImageFile.name)
  }
  updateInputButton.disabled = true
  try {
    const response = await fetch("/api/session/input", { method: "POST", body: form })
    if (!response.ok) {
      const text = (await response.text()).trim().replace(/^\d+:\s*/, "")
      throw new Error(text || `input update failed (${response.status})`)
    }
    applyInitialScene(await response.json())
    logEvent("input updated")
  } catch (error) {
    logEvent(`input update failed: ${error.message}`, { level: "error" })
  } finally {
    updateInputButton.disabled = false
  }
}

function waitForIceGatheringComplete(pc) {
  if (pc.iceGatheringState === "complete") {
    return Promise.resolve()
  }
  return new Promise((resolve) => {
    const onStateChange = () => {
      if (pc.iceGatheringState === "complete") {
        pc.removeEventListener("icegatheringstatechange", onStateChange)
        resolve()
      }
    }
    pc.addEventListener("icegatheringstatechange", onStateChange)
  })
}

function sendHeartbeat() {
  if (!controlChannel || controlChannel.readyState !== "open") {
    return
  }
  controlChannel.send(JSON.stringify({ type: "heartbeat", t: Date.now() }))
}

function startHeartbeat() {
  stopHeartbeat()
  sendHeartbeat()
  heartbeatTimer = window.setInterval(sendHeartbeat, heartbeatIntervalMs)
}

function stopHeartbeat() {
  if (heartbeatTimer !== null) {
    window.clearInterval(heartbeatTimer)
    heartbeatTimer = null
  }
}

function stopConnectTimeout() {
  if (connectTimeoutTimer !== null) {
    window.clearTimeout(connectTimeoutTimer)
    connectTimeoutTimer = null
  }
}

function startHttpPolling() {
  if (httpPollTimer !== null) {
    return
  }
  httpPollTimer = window.setInterval(() => {
    void pollHttpStatus()
  }, 300)
}

function stopHttpPolling() {
  if (httpPollTimer !== null) {
    window.clearInterval(httpPollTimer)
    httpPollTimer = null
  }
}

function updateControlHighlights() {
  activeKeys.clear()
  for (const [key, sources] of keySources.entries()) {
    if (sources.size > 0) {
      activeKeys.add(key)
    }
  }
  for (const button of keyButtons) {
    const key = normalizeKey(button.dataset.key)
    const active = activeKeys.has(key)
    button.classList.toggle("is-active", active)
    button.setAttribute("aria-pressed", active ? "true" : "false")
  }
}

function hasOpenControlChannel() {
  return connected && controlChannel && controlChannel.readyState === "open"
}

function heldControlKeys() {
  return Array.from(heldKeyOrder.entries())
    .sort((a, b) => a[1] - b[1])
    .map(([key]) => key)
    .filter((key) => {
      const sources = keySources.get(key)
      return sources && sources.size > 0
    })
}

function sendControlAction(action) {
  if (!hasOpenControlChannel()) {
    if (httpMode) {
      void sendHttpControlAction(action)
      return true
    }
    return false
  }
  setStatus("Streaming", "generating")
  controlChannel.send(
    JSON.stringify({
      type: "action",
      action,
    })
  )
  logEvent(`control ${action.event}:${action.key}`)
  return true
}

function tearDownClientSession() {
  releaseAllKeys()
  stopHeartbeat()
  stopConnectTimeout()
  stopHttpPolling()
  if (peerConnection && peerConnection.connectionState !== "closed") {
    peerConnection.close()
  }
  peerConnection = null
  controlChannel = null
  connectPromise = null
  connected = false
  httpMode = false
  httpChunkRequestInFlight = false
  latestHttpChunkIndex = -1
  connectButton.disabled = false
  resetMseState()
  remoteVideo.srcObject = null
  remoteVideo.removeAttribute("src")
  document.body.classList.remove("has-video")
  metrics.frames = null
  metrics.fps = null
  renderMetrics()
}

async function resetSession() {
  if (resetButton.disabled) {
    return
  }
  resetButton.disabled = true
  connectButton.disabled = true
  setStatus("Resetting", "generating")
  tearDownClientSession()
  try {
    const response = await fetch("/api/session/reset", { method: "POST" })
    if (!response.ok) {
      const text = (await response.text()).trim().replace(/^\d+:\s*/, "")
      throw new Error(text || `reset failed (${response.status})`)
    }
    applyInitialScene(await response.json())
    setStatus("Ready", "ready")
    logEvent("session reset")
    if (preferHttpTransport()) {
      startHttpMode("public HTTP transport")
    }
  } catch (error) {
    setStatus("Error", "error")
    logEvent(`reset failed: ${error.message}`, { level: "error" })
  } finally {
    resetButton.disabled = false
    connectButton.disabled = false
  }
}

function resetMseState() {
  if (mediaSource && remoteVideo.src && remoteVideo.src.startsWith("blob:")) {
    URL.revokeObjectURL(remoteVideo.src)
  }
  mediaSource = null
  sourceBuffer = null
  mseMime = null
  mseAppendQueue.length = 0
  mseFetchChain = Promise.resolve()
}

function mseSupported(mime) {
  return (
    typeof window.MediaSource === "function" &&
    typeof window.MediaSource.isTypeSupported === "function" &&
    window.MediaSource.isTypeSupported(mime)
  )
}

function flushMseQueue() {
  if (!sourceBuffer || sourceBuffer.updating || mseAppendQueue.length === 0) {
    return
  }
  const buffer = mseAppendQueue.shift()
  try {
    sourceBuffer.appendBuffer(buffer)
  } catch (error) {
    mseFailed = true
    logEvent(`mse append failed: ${error.message}`, { level: "error" })
    resetMseState()
  }
}

function ensureMediaSource(mime) {
  if (mediaSource && mseMime === mime) {
    return
  }
  resetMseState()
  mseMime = mime
  mediaSource = new MediaSource()
  remoteVideo.srcObject = null
  remoteVideo.src = URL.createObjectURL(mediaSource)
  mediaSource.addEventListener("sourceopen", () => {
    if (!mediaSource || sourceBuffer) {
      return
    }
    try {
      sourceBuffer = mediaSource.addSourceBuffer(mime)
      sourceBuffer.mode = "sequence"
      sourceBuffer.addEventListener("updateend", flushMseQueue)
      sourceBuffer.addEventListener("error", () => {
        mseFailed = true
        logEvent("mse source buffer error", { level: "error" })
        resetMseState()
      })
      flushMseQueue()
    } catch (error) {
      mseFailed = true
      logEvent(`mse setup failed: ${error.message}`, { level: "error" })
      resetMseState()
    }
  })
}

function playHttpChunk(chunkIndex, chunkUrl, mime) {
  document.body.classList.add("has-video")
  if (!mseFailed && typeof mime === "string" && mime.length > 0 && mseSupported(mime)) {
    ensureMediaSource(mime)
    mseFetchChain = mseFetchChain
      .then(() => fetch(`${chunkUrl}?t=${Date.now()}`))
      .then((response) => {
        if (!response.ok) {
          throw new Error(`chunk fetch failed (${response.status})`)
        }
        return response.arrayBuffer()
      })
      .then((buffer) => {
        mseAppendQueue.push(buffer)
        flushMseQueue()
        if (remoteVideo.paused) {
          void remoteVideo.play().catch(() => {})
        }
      })
      .catch((error) => {
        logEvent(`mse chunk ${chunkIndex} failed: ${error.message}`, { level: "error" })
      })
    return
  }
  remoteVideo.srcObject = null
  remoteVideo.src = `${chunkUrl}?t=${Date.now()}`
  void remoteVideo.play().catch((error) => {
    logEvent(`video playback failed: ${error.message}`, { level: "error" })
  })
}

function handleHttpStatus(payload) {
  if (!payload || typeof payload !== "object") {
    return
  }
  if (payload.error) {
    setStatus("Error", "error")
    logEvent(`http fallback failed: ${payload.error}`, { level: "error" })
    return
  }
  if (payload.status === "generating") {
    setStatus("HTTP Generating", "generating")
  } else if (payload.status === "ready") {
    setStatus("HTTP Controls", "connected")
  }

  const totalFrames = Number(payload.total_enqueued_frames)
  if (Number.isFinite(totalFrames) && totalFrames >= 0) {
    metrics.frames = totalFrames
  }
  metrics.fps = Number(payload.fps || metrics.fps)
  if (payload.resolution && typeof payload.resolution === "object") {
    const width = Number(payload.resolution.width)
    const height = Number(payload.resolution.height)
    if (Number.isFinite(width) && Number.isFinite(height)) {
      metrics.resolution = `${width}x${height}`
    }
  }
  if (typeof payload.model === "string") {
    metrics.model = payload.model
  }
  renderMetrics()

  const chunkIndex = Number(payload.latest_chunk_index)
  if (
    Number.isFinite(chunkIndex) &&
    chunkIndex > latestHttpChunkIndex &&
    typeof payload.latest_chunk_url === "string" &&
    payload.latest_chunk_url.length > 0
  ) {
    latestHttpChunkIndex = chunkIndex
    playHttpChunk(chunkIndex, payload.latest_chunk_url, payload.latest_chunk_mime)
    logEvent(`http chunk ${chunkIndex} ready`)
  }

  // Keep the generation pipeline full while keys are held: request the next
  // chunk as soon as the server reports it is idle again.
  if (payload.status === "ready") {
    maybeRequestNextHttpChunk()
  }

  // Self-heal stale server-side held keys (e.g. a keyup lost to a tab switch
  // or dropped request) so auto-generation cannot run away.
  if (Array.isArray(payload.held_keys)) {
    for (const key of payload.held_keys) {
      if (!activeKeys.has(key)) {
        void sendHttpControlAction({ event: "keyup", key })
      }
    }
  }
}

async function pollHttpStatus() {
  if (!httpMode) {
    return
  }
  try {
    const response = await fetch("/api/http/status")
    if (!response.ok) {
      throw new Error(`status failed (${response.status})`)
    }
    handleHttpStatus(await response.json())
  } catch (error) {
    logEvent(`http status failed: ${error.message}`, { level: "error" })
  }
}

async function requestHttpChunk() {
  if (!httpMode || httpChunkRequestInFlight) {
    return false
  }
  httpChunkRequestInFlight = true
  try {
    const response = await fetch("/api/http/chunk", { method: "POST" })
    if (!response.ok) {
      const text = (await response.text()).trim().replace(/^\d+:\s*/, "")
      throw new Error(text || `chunk request failed (${response.status})`)
    }
    handleHttpStatus(await response.json())
    return true
  } catch (error) {
    setStatus("Error", "error")
    logEvent(`http chunk request failed: ${error.message}`, { level: "error" })
    return false
  } finally {
    httpChunkRequestInFlight = false
  }
}

async function sendHttpControlAction(action) {
  if (!httpMode) {
    startHttpMode("control fallback")
  }
  try {
    const response = await fetch("/api/http/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action }),
    })
    if (!response.ok) {
      const text = (await response.text()).trim().replace(/^\d+:\s*/, "")
      throw new Error(text || `action failed (${response.status})`)
    }
    handleHttpStatus(await response.json())
    logEvent(`http control ${action.event}:${action.key}`)
    return true
  } catch (error) {
    setStatus("Error", "error")
    logEvent(`http control failed: ${error.message}`, { level: "error" })
    return false
  }
}

function startHttpMode(reason = "webrtc unavailable") {
  if (httpMode) {
    return
  }
  httpMode = true
  connected = false
  setStatus("HTTP Controls", "connected")
  connectButton.disabled = false
  logEvent(`${reason}; using HTTP fallback`)
  startHttpPolling()
  // Prime the server session (prompt encoding + first chunk) right away so
  // the first key press responds at steady-state chunk latency.
  void requestHttpChunk()
}

function maybeRequestNextHttpChunk() {
  if (!httpMode || activeKeys.size === 0) {
    return
  }
  void requestHttpChunk()
}

function flushHeldControls() {
  for (const key of heldControlKeys()) {
    sendControlAction({ event: "keydown", key })
  }
}

function setKeyHeld(key, source, held) {
  const normalized = normalizeKey(key)
  if (!allowedKeys.has(normalized)) {
    return
  }

  let sources = keySources.get(normalized)
  if (!sources) {
    sources = new Set()
    keySources.set(normalized, sources)
  }
  const wasActive = sources.size > 0
  if (held) {
    sources.add(source)
  } else {
    sources.delete(source)
  }
  const isActive = sources.size > 0

  if (held && !wasActive && isActive) {
    keySequence += 1
    heldKeyOrder.set(normalized, keySequence)
    if (!sendControlAction({ event: "keydown", key: normalized })) {
      void connectSession()
    }
  }
  if (!held && wasActive && !isActive) {
    heldKeyOrder.delete(normalized)
    sendControlAction({ event: "keyup", key: normalized })
  }
  updateControlHighlights()
}

function releaseAllKeys() {
  for (const [key, sources] of keySources.entries()) {
    if (sources.size === 0) {
      continue
    }
    sources.clear()
    heldKeyOrder.delete(key)
    sendControlAction({ event: "keyup", key })
  }
  updateControlHighlights()
}

function handleControlMessage(rawMessage) {
  let payload
  try {
    payload = JSON.parse(rawMessage)
  } catch {
    logEvent(`server sent invalid JSON: ${rawMessage}`, { level: "error" })
    return
  }
  if (payload.type === "chunk_done") {
    const totalFrames = Number(payload.total_enqueued_frames)
    const chunkFrames = Number(payload.enqueued_frames || payload.num_frames || 0)
    if (Number.isFinite(totalFrames) && totalFrames >= 0) {
      metrics.frames = totalFrames
    } else if (Number.isFinite(chunkFrames) && chunkFrames > 0) {
      metrics.frames = (metrics.frames || 0) + chunkFrames
    }
    metrics.fps = Number(payload.fps || metrics.fps)
    if (payload.resolution && typeof payload.resolution === "object") {
      const width = Number(payload.resolution.width)
      const height = Number(payload.resolution.height)
      if (Number.isFinite(width) && Number.isFinite(height)) {
        metrics.resolution = `${width}x${height}`
      }
    }
    if (typeof payload.model === "string") {
      metrics.model = payload.model
    }
    renderMetrics()
    setStatus("Streaming", "ready")
    logEvent(`chunk ${payload.chunk_index} ready, frames=${payload.enqueued_frames}`)
    return
  }
  if (payload.type === "server_log") {
    logEvent(payload.message || "server log")
    return
  }
  if (payload.type === "error") {
    setStatus("Error", "error")
    logEvent(payload.message || "server error", { level: "error" })
    return
  }
  logEvent(`server message: ${rawMessage}`)
}

async function connectSession() {
  if (httpMode) {
    return true
  }
  if (hasOpenControlChannel()) {
    return true
  }
  if (connectPromise) {
    return connectPromise
  }
  if (peerConnection) {
    return false
  }
  connectPromise = (async () => {
    setStatus("Connecting", "generating")
    logEvent("connecting session")
    connectButton.disabled = true
    try {
      peerConnection = new RTCPeerConnection({ iceServers })
      controlChannel = peerConnection.createDataChannel("controls", { ordered: true })
      peerConnection.addTransceiver("video", { direction: "recvonly" })
      stopConnectTimeout()
      connectTimeoutTimer = window.setTimeout(() => {
        connectTimeoutTimer = null
        if (hasOpenControlChannel() || httpMode) {
          return
        }
        logEvent("webrtc data channel timeout")
        const pc = peerConnection
        peerConnection = null
        controlChannel = null
        connected = false
        connectButton.disabled = false
        startHttpMode("webrtc data channel timeout")
        flushHeldControls()
        if (pc && pc.connectionState !== "closed") {
          pc.close()
        }
      }, connectFallbackTimeoutMs)

      peerConnection.addEventListener("track", (event) => {
        const [stream] = event.streams
        remoteVideo.srcObject = stream || new MediaStream([event.track])
        document.body.classList.add("has-video")
      })
      peerConnection.addEventListener("connectionstatechange", (event) => {
        const pc = event.currentTarget
        const state = pc.connectionState
        logEvent(`connection ${state}`)
        if (state === "connected") {
          connected = true
          setStatus("Waiting", "connected")
          return
        }
        if (["failed", "disconnected", "closed"].includes(state)) {
          stopConnectTimeout()
          stopHeartbeat()
          connected = false
          connectButton.disabled = false
          if (pc.connectionState !== "closed") {
            pc.close()
          }
          if (peerConnection === pc) {
            peerConnection = null
            controlChannel = null
          }
          if (state === "failed") {
            startHttpMode("webrtc connection failed")
            flushHeldControls()
            return
          }
          if (!httpMode) {
            setStatus("Disconnected", "idle")
            releaseAllKeys()
          }
        }
      })
      controlChannel.addEventListener("open", () => {
        stopConnectTimeout()
        connected = true
        setStatus("Waiting", "connected")
        startHeartbeat()
        flushHeldControls()
        logEvent("data channel open")
      })
      controlChannel.addEventListener("message", (event) => {
        handleControlMessage(event.data)
      })
      controlChannel.addEventListener("close", () => {
        stopHeartbeat()
        connected = false
        if (!httpMode) {
          releaseAllKeys()
        }
        if (peerConnection && peerConnection.connectionState === "closed") {
          peerConnection = null
          controlChannel = null
          connectButton.disabled = false
        }
        logEvent("data channel closed")
      })

      const offer = await peerConnection.createOffer()
      await peerConnection.setLocalDescription(offer)
      await waitForIceGatheringComplete(peerConnection)
      const localDescription = peerConnection.localDescription
      const response = await fetch("/api/webrtc/offer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sdp: localDescription.sdp,
          type: localDescription.type,
        }),
      })
      if (!response.ok) {
        const text = (await response.text()).trim().replace(/^\d+:\s*/, "")
        throw new Error(text || `offer failed (${response.status})`)
      }
      const answer = await response.json()
      await peerConnection.setRemoteDescription(answer)
      return true
    } catch (error) {
      logEvent(`webrtc connect failed: ${error.message}`)
      connectButton.disabled = false
      stopConnectTimeout()
      stopHeartbeat()
      if (peerConnection) {
        peerConnection.close()
      }
      peerConnection = null
      controlChannel = null
      connected = false
      startHttpMode("webrtc connect failed")
      flushHeldControls()
      return true
    } finally {
      connectPromise = null
    }
  })()
  return connectPromise
}

function isEditableTarget(target) {
  if (!target || !target.tagName) {
    return false
  }
  const tagName = target.tagName.toLowerCase()
  return tagName === "input" || tagName === "textarea" || target.isContentEditable
}

function handleKeyDown(event) {
  if (event.repeat || isEditableTarget(event.target)) {
    return
  }
  const key = normalizeKey(event.key)
  if (!allowedKeys.has(key)) {
    return
  }
  event.preventDefault()
  setKeyHeld(key, `keyboard:${key}`, true)
}

function handleKeyUp(event) {
  if (isEditableTarget(event.target)) {
    return
  }
  const key = normalizeKey(event.key)
  if (!allowedKeys.has(key)) {
    return
  }
  event.preventDefault()
  setKeyHeld(key, `keyboard:${key}`, false)
}

function attachPointerControls() {
  for (const button of keyButtons) {
    const key = normalizeKey(button.dataset.key)
    button.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) {
        return
      }
      event.preventDefault()
      button.setPointerCapture(event.pointerId)
      setKeyHeld(key, `pointer:${event.pointerId}`, true)
    })
    button.addEventListener("pointerup", (event) => {
      event.preventDefault()
      setKeyHeld(key, `pointer:${event.pointerId}`, false)
    })
    button.addEventListener("pointercancel", (event) => {
      setKeyHeld(key, `pointer:${event.pointerId}`, false)
    })
    button.addEventListener("lostpointercapture", (event) => {
      setKeyHeld(key, `pointer:${event.pointerId}`, false)
    })
  }
}

imageInput.addEventListener("change", () => {
  selectedImageFile = imageInput.files && imageInput.files.length > 0 ? imageInput.files[0] : null
  imageName.textContent = selectedImageFile ? selectedImageFile.name : "Choose image"
  if (selectedImageFile) {
    firstFramePreview.src = URL.createObjectURL(selectedImageFile)
  }
})

updateInputButton.addEventListener("click", () => {
  void updateSessionInput()
})

connectButton.addEventListener("click", () => {
  if (httpMode) {
    void requestHttpChunk()
    return
  }
  void connectSession()
})

resetButton.addEventListener("click", () => {
  void resetSession()
})

remoteVideo.addEventListener("loadedmetadata", () => {
  if (remoteVideo.videoWidth > 0 && remoteVideo.videoHeight > 0) {
    metrics.resolution = `${remoteVideo.videoWidth}x${remoteVideo.videoHeight}`
    renderMetrics()
  }
})

remoteVideo.addEventListener("ended", () => {
  maybeRequestNextHttpChunk()
})

window.addEventListener("keydown", handleKeyDown)
window.addEventListener("keyup", handleKeyUp)
window.addEventListener("blur", releaseAllKeys)
window.addEventListener("pagehide", releaseAllKeys)

attachPointerControls()
setStatus("Idle", "idle")
loadInitialScene()
  .then(() => {
    setStatus("Ready", "ready")
    logEvent("initial scene loaded")
    if (preferHttpTransport()) {
      startHttpMode("public HTTP transport")
    }
  })
  .catch((error) => {
    setStatus("Error", "error")
    logEvent(`initial scene failed: ${error.message}`, { level: "error" })
  })
