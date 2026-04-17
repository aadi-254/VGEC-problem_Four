import { useEffect, useMemo, useRef, useState } from 'react'
import { jsPDF } from 'jspdf'
import './App.css'

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

const COMMON_TARGET_LANGUAGES = [
  'English',
  'Arabic',
  'Chinese',
  'French',
  'Spanish',
  'Japanese',
  'Korean',
  'Hindi',
  'Russian',
  'Gujarati',
  'Turkish',
  'Portuguese',
  'German',
]

const BROWSER_TTS_LANG = {
  english: 'en-US',
  arabic: 'ar-SA',
  chinese: 'zh-CN',
  french: 'fr-FR',
  spanish: 'es-ES',
  japanese: 'ja-JP',
  korean: 'ko-KR',
  hindi: 'hi-IN',
  russian: 'ru-RU',
  gujarati: 'gu-IN',
  turkish: 'tr-TR',
  portuguese: 'pt-PT',
  german: 'de-DE',
}

const normalizeTargetLanguage = (value) => {
  const cleaned = (value || '').trim()
  return cleaned || 'English'
}

const getBrowserTtsLang = (value) => {
  const key = normalizeTargetLanguage(value).toLowerCase()
  if (BROWSER_TTS_LANG[key]) {
    return BROWSER_TTS_LANG[key]
  }
  if (/^[a-z]{2}$/i.test(key)) {
    const lang = key.toLowerCase()
    return `${lang}-${lang.toUpperCase()}`
  }
  if (/^[a-z]{2}-[a-z]{2}$/i.test(key)) {
    return key
  }
  return 'en-US'
}

const MAX_LIVE_HISTORY = 8

function App() {
  const [selectedFile, setSelectedFile] = useState(null)
  const [targetLanguage, setTargetLanguage] = useState('English')
  const [speechTargetLanguage, setSpeechTargetLanguage] = useState('English')
  const [includeBackTranslation, setIncludeBackTranslation] = useState(false)
  const [result, setResult] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [cameraActive, setCameraActive] = useState(false)
  const [liveDetecting, setLiveDetecting] = useState(false)
  const [liveBusy, setLiveBusy] = useState(false)
  const [cameraTranslateBusy, setCameraTranslateBusy] = useState(false)
  const [liveText, setLiveText] = useState('')
  const [liveStatus, setLiveStatus] = useState('Camera is off.')
  const [liveFramePreview, setLiveFramePreview] = useState('')
  const [capturedPhotoUrl, setCapturedPhotoUrl] = useState('')
  const [liveFrameHistory, setLiveFrameHistory] = useState([])
  const [recording, setRecording] = useState(false)
  const [recordedVideoUrl, setRecordedVideoUrl] = useState('')
  const [speechRecording, setSpeechRecording] = useState(false)
  const [speechBusy, setSpeechBusy] = useState(false)
  const [speechStatus, setSpeechStatus] = useState('Voice input is idle.')
  const [speechSourceText, setSpeechSourceText] = useState('')
  const [speechEnglishText, setSpeechEnglishText] = useState('')
  const [speechTranslatedText, setSpeechTranslatedText] = useState('')
  const [speechClipUrl, setSpeechClipUrl] = useState('')
  const [speechAudioUrl, setSpeechAudioUrl] = useState('')
  const [speechDurationSec, setSpeechDurationSec] = useState(0)

  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const detectTimerRef = useRef(null)
  const detectInFlightRef = useRef(false)
  const mediaRecorderRef = useRef(null)
  const mediaChunksRef = useRef([])
  const frameCounterRef = useRef(0)
  const speechStreamRef = useRef(null)
  const speechRecorderRef = useRef(null)
  const speechChunksRef = useRef([])
  const speechBlobRef = useRef(null)
  const speechStartMsRef = useRef(0)

  const imagePreview = useMemo(() => {
    if (!selectedFile) {
      return ''
    }
    if (previewUrl) {
      return previewUrl
    }
    return ''
  }, [selectedFile, previewUrl])

  const activeBlocks = result?.blocks || []
  const normalizedTargetLanguage = normalizeTargetLanguage(targetLanguage)
  const normalizedSpeechTargetLanguage = normalizeTargetLanguage(speechTargetLanguage)

  useEffect(() => {
    return () => {
      if (detectTimerRef.current) {
        clearInterval(detectTimerRef.current)
        detectTimerRef.current = null
      }
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
        mediaRecorderRef.current.stop()
      }
      if (speechRecorderRef.current && speechRecorderRef.current.state !== 'inactive') {
        speechRecorderRef.current.stop()
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop())
        streamRef.current = null
      }
      if (speechStreamRef.current) {
        speechStreamRef.current.getTracks().forEach((track) => track.stop())
        speechStreamRef.current = null
      }
    }
  }, [])

  useEffect(() => {
    return () => {
      if (recordedVideoUrl) {
        URL.revokeObjectURL(recordedVideoUrl)
      }
    }
  }, [recordedVideoUrl])

  useEffect(() => {
    return () => {
      if (speechClipUrl) {
        URL.revokeObjectURL(speechClipUrl)
      }
    }
  }, [speechClipUrl])

  useEffect(() => {
    return () => {
      if (speechAudioUrl) {
        URL.revokeObjectURL(speechAudioUrl)
      }
    }
  }, [speechAudioUrl])

  const stopLiveDetection = () => {
    if (detectTimerRef.current) {
      clearInterval(detectTimerRef.current)
      detectTimerRef.current = null
    }
    setLiveDetecting(false)
    setLiveStatus('Live detection stopped.')
  }

  const startRecording = () => {
    if (!cameraActive || !streamRef.current || recording) {
      return
    }

    if (recordedVideoUrl) {
      URL.revokeObjectURL(recordedVideoUrl)
      setRecordedVideoUrl('')
    }

    try {
      const preferredTypes = [
        'video/webm;codecs=vp9',
        'video/webm;codecs=vp8',
        'video/webm',
      ]
      const supportedType =
        preferredTypes.find((type) => MediaRecorder.isTypeSupported(type)) || ''
      const recorder = supportedType
        ? new MediaRecorder(streamRef.current, { mimeType: supportedType })
        : new MediaRecorder(streamRef.current)

      mediaChunksRef.current = []

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          mediaChunksRef.current.push(event.data)
        }
      }

      recorder.onstop = () => {
        const blob = new Blob(mediaChunksRef.current, {
          type: recorder.mimeType || 'video/webm',
        })
        if (blob.size > 0) {
          const url = URL.createObjectURL(blob)
          setRecordedVideoUrl(url)
        }
        mediaChunksRef.current = []
      }

      recorder.start(1000)
      mediaRecorderRef.current = recorder
      setRecording(true)
      setLiveStatus('Recording started.')
      setError('')
    } catch (err) {
      setError(err.message || 'Unable to start recording.')
    }
  }

  const stopRecording = () => {
    if (!mediaRecorderRef.current || mediaRecorderRef.current.state === 'inactive') {
      setRecording(false)
      return
    }

    mediaRecorderRef.current.stop()
    setRecording(false)
    if (liveDetecting) {
      setLiveStatus('Live detection running...')
    } else if (cameraActive) {
      setLiveStatus('Camera ready.')
    }
  }

  const clearLiveHistory = () => {
    setLiveFrameHistory([])
    setLiveFramePreview('')
    setCapturedPhotoUrl('')
    setLiveText('')
    setLiveStatus('Live history cleared.')
  }

  const stopCamera = () => {
    stopLiveDetection()
    stopRecording()
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
    setCameraActive(false)
    setLiveStatus('Camera is off.')
  }

  const waitForCameraReady = async (video, timeoutMs = 8000) => {
    const startedAt = Date.now()
    while (Date.now() - startedAt < timeoutMs) {
      if (video.videoWidth > 0 && video.videoHeight > 0 && video.readyState >= 2) {
        return true
      }
      await new Promise((resolve) => {
        setTimeout(resolve, 120)
      })
    }
    return false
  }

  const startCamera = async () => {
    if (cameraActive) {
      return true
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera API is not supported in this browser.')
      setLiveStatus('Camera unavailable in this browser.')
      return false
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
        },
        audio: false,
      })

      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        try {
          await videoRef.current.play()
        } catch {
          // Ignore autoplay rejections and continue with warm-up checks.
        }
      }

      setCameraActive(true)
      if (videoRef.current) {
        const ready = await waitForCameraReady(videoRef.current)
        setLiveStatus(ready ? 'Camera ready.' : 'Camera warming up...')
      } else {
        setLiveStatus('Camera ready.')
      }
      setError('')
      return true
    } catch (err) {
      setError(err.message || 'Unable to start camera.')
      setLiveStatus('Camera permission denied or unavailable.')
      return false
    }
  }

  const captureCurrentCameraFrame = async () => {
    if (!streamRef.current || !videoRef.current || !canvasRef.current) {
      throw new Error('Start camera first to capture a photo.')
    }

    const video = videoRef.current
    if (!video.videoWidth || !video.videoHeight) {
      const ready = await waitForCameraReady(video)
      if (!ready || !video.videoWidth || !video.videoHeight) {
        throw new Error('Camera is still warming up. Hold steady and try capture again.')
      }
    }

    const canvas = canvasRef.current
    const maxDimension = 1920
    const longestSide = Math.max(video.videoWidth, video.videoHeight)
    const scale = longestSide > maxDimension ? maxDimension / longestSide : 1
    canvas.width = Math.max(1, Math.floor(video.videoWidth * scale))
    canvas.height = Math.max(1, Math.floor(video.videoHeight * scale))

    const ctx = canvas.getContext('2d')
    if (!ctx) {
      throw new Error('Unable to access camera frame buffer.')
    }

    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.filter = 'contrast(1.15) brightness(1.05)'
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    ctx.filter = 'none'

    const frameDataUrl = canvas.toDataURL('image/jpeg', 0.85)
    const blob = await new Promise((resolve) => {
      canvas.toBlob(resolve, 'image/jpeg', 0.9)
    })

    if (!blob) {
      throw new Error('Unable to capture image from camera.')
    }

    return { frameDataUrl, blob, canvas }
  }

  const sendFrameForTextDetection = async (blob) => {
    const formData = new FormData()
    formData.append('file', blob, 'camera-frame.jpg')

    const response = await fetch(`${API_BASE}/api/ocr/fetch-text`, {
      method: 'POST',
      body: formData,
    })

    const raw = await response.text()
    let data = {}
    if (raw) {
      try {
        data = JSON.parse(raw)
      } catch {
        data = { detail: raw }
      }
    }
    if (!response.ok) {
      throw new Error(data.detail || 'Live text detection failed')
    }
    return data
  }

  const parseApiResponse = async (response) => {
    const raw = await response.text()
    if (!raw) {
      return {}
    }
    try {
      return JSON.parse(raw)
    } catch {
      return { detail: raw }
    }
  }

  const toReadableError = (err, fallbackMessage) => {
    const message = (err?.message || '').trim()
    if (!message) {
      return fallbackMessage
    }
    if (message === 'Failed to fetch') {
      return 'Cannot reach backend API. Start backend server on 127.0.0.1:8000 and retry.'
    }
    return message
  }

  const detectFromCameraFrame = async () => {
    if (!streamRef.current || !videoRef.current || !canvasRef.current || detectInFlightRef.current) {
      return
    }

    detectInFlightRef.current = true
    setLiveBusy(true)

    try {
      const { frameDataUrl, blob, canvas } = await captureCurrentCameraFrame()
      setLiveFramePreview(frameDataUrl)

      let data = await sendFrameForTextDetection(blob)
      let extractedText = (data.text || '').trim()
      let frameUsedForHistory = frameDataUrl
      let detectionNote = ''

      if (!extractedText) {
        // Retry with a center zoom crop to improve tiny text readability.
        const zoomCanvas = document.createElement('canvas')
        zoomCanvas.width = canvas.width
        zoomCanvas.height = canvas.height
        const zoomCtx = zoomCanvas.getContext('2d')

        if (zoomCtx) {
          const cropW = Math.floor(canvas.width * 0.7)
          const cropH = Math.floor(canvas.height * 0.7)
          const sx = Math.floor((canvas.width - cropW) / 2)
          const sy = Math.floor((canvas.height - cropH) / 2)

          zoomCtx.drawImage(canvas, sx, sy, cropW, cropH, 0, 0, zoomCanvas.width, zoomCanvas.height)

          const zoomBlob = await new Promise((resolve) => {
            zoomCanvas.toBlob(resolve, 'image/jpeg', 0.95)
          })

          if (zoomBlob) {
            data = await sendFrameForTextDetection(zoomBlob)
            const zoomText = (data.text || '').trim()
            if (zoomText) {
              extractedText = zoomText
              frameUsedForHistory = zoomCanvas.toDataURL('image/jpeg', 0.9)
              setLiveFramePreview(frameUsedForHistory)
              detectionNote = ' (zoom retry)'
            }
          }
        }
      }

      const snippet = extractedText ? extractedText.slice(0, 120) : '(no text detected)'
      const stamp = new Date().toLocaleTimeString()

      setLiveText(extractedText)
      setLiveFrameHistory((prev) => {
        const next = [
          {
            id: `${Date.now()}-${frameCounterRef.current++}`,
            stamp,
            snippet,
            image: frameUsedForHistory,
          },
          ...prev,
        ]
        return next.slice(0, MAX_LIVE_HISTORY)
      })
      if (extractedText) {
        setLiveStatus(`Live updated at ${stamp}${detectionNote}`)
      } else {
        setLiveStatus('No text detected in latest frame. Move page closer and increase lighting.')
      }
      setError('')
    } catch (err) {
      setError(err.message || 'Unable to detect text from camera.')
      setLiveStatus('Live detection failed. Please retry.')
    } finally {
      detectInFlightRef.current = false
      setLiveBusy(false)
    }
  }

  const capturePhotoFromCamera = async () => {
    if (liveDetecting) {
      stopLiveDetection()
    }

    if (!cameraActive || !streamRef.current) {
      const started = await startCamera()
      if (!started) {
        setError('Start camera first to capture a photo.')
        setLiveStatus('Camera is off.')
        return
      }
    }

    setCameraTranslateBusy(true)
    setError('')

    try {
      const { frameDataUrl } = await captureCurrentCameraFrame()

      setCapturedPhotoUrl(frameDataUrl)
      setLiveFramePreview(frameDataUrl)
      setLiveStatus('Photo captured successfully.')
    } catch (err) {
      const message = toReadableError(err, 'Unable to capture photo.')
      setError(message)
      setLiveStatus(`Photo capture failed: ${message}`)
    } finally {
      setCameraTranslateBusy(false)
    }
  }

  const startLiveDetection = async () => {
    if (!cameraActive) {
      await startCamera()
    }

    if (!streamRef.current) {
      setLiveStatus('Camera is off.')
      return
    }

    if (detectTimerRef.current) {
      return
    }

    setLiveDetecting(true)
    setLiveStatus('Live detection running...')

    await detectFromCameraFrame()
    detectTimerRef.current = setInterval(() => {
      void detectFromCameraFrame()
    }, 3000)
  }

  const base64ToBlob = (base64, mimeType) => {
    const binary = atob(base64)
    const bytes = new Uint8Array(binary.length)
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i)
    }
    return new Blob([bytes], { type: mimeType })
  }

  const stopSpeechRecording = () => {
    if (speechRecorderRef.current && speechRecorderRef.current.state !== 'inactive') {
      speechRecorderRef.current.stop()
    }

    if (speechStreamRef.current) {
      speechStreamRef.current.getTracks().forEach((track) => track.stop())
      speechStreamRef.current = null
    }

    setSpeechRecording(false)
    if (!speechBusy) {
      setSpeechStatus('Voice recording stopped.')
    }
  }

  const startSpeechRecording = async () => {
    if (speechRecording) {
      return
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Microphone API is not supported in this browser.')
      setSpeechStatus('Microphone unavailable in this browser.')
      return
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      })

      speechStreamRef.current = stream

      const preferredTypes = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus']
      const supportedType =
        preferredTypes.find((type) => MediaRecorder.isTypeSupported(type)) || ''

      const recorder = supportedType
        ? new MediaRecorder(stream, { mimeType: supportedType })
        : new MediaRecorder(stream)

      speechChunksRef.current = []

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          speechChunksRef.current.push(event.data)
        }
      }

      recorder.onstop = () => {
        const blob = new Blob(speechChunksRef.current, {
          type: recorder.mimeType || 'audio/webm',
        })
        speechBlobRef.current = blob

        const elapsedMs = speechStartMsRef.current ? Date.now() - speechStartMsRef.current : 0
        const elapsedSec = Math.max(0, Math.round((elapsedMs / 1000) * 10) / 10)
        setSpeechDurationSec(elapsedSec)

        if (blob.size > 0) {
          const url = URL.createObjectURL(blob)
          setSpeechClipUrl((prev) => {
            if (prev) {
              URL.revokeObjectURL(prev)
            }
            return url
          })
          if (elapsedSec > 0 && elapsedSec < 1.2) {
            setSpeechStatus('Voice clip is very short. Record 2-5 seconds for better detection.')
          } else {
            setSpeechStatus('Voice clip ready. Run speech translation.')
          }
        } else {
          setSpeechStatus('No audio captured. Please try again.')
        }

        speechChunksRef.current = []
      }

      recorder.start(300)
      speechRecorderRef.current = recorder
      speechStartMsRef.current = Date.now()
      setSpeechRecording(true)
      setSpeechStatus('Recording your voice...')
      setError('')
    } catch (err) {
      setError(err.message || 'Unable to start microphone recording.')
      setSpeechStatus('Microphone permission denied or unavailable.')
    }
  }

  const runSpeechPipeline = async () => {
    if (!speechBlobRef.current || !speechBlobRef.current.size) {
      setError('Record your voice first before running speech translation.')
      return
    }

    setSpeechBusy(true)
    setSpeechStatus('Transcribing speech and generating translated voice...')
    setError('')

    try {
      const formData = new FormData()
      const speechMime = speechBlobRef.current.type || 'audio/webm'
      let fileName = 'speech.webm'
      if (speechMime.includes('ogg')) {
        fileName = 'speech.ogg'
      } else if (speechMime.includes('wav')) {
        fileName = 'speech.wav'
      } else if (speechMime.includes('mp4') || speechMime.includes('m4a')) {
        fileName = 'speech.m4a'
      }

      formData.append('file', speechBlobRef.current, fileName)
      formData.append('target_language', normalizedSpeechTargetLanguage)

      const response = await fetch(`${API_BASE}/api/speech/process`, {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Speech pipeline failed')
      }

      setSpeechSourceText(data.source_text || '')
      setSpeechEnglishText(data.english_text || '')
      setSpeechTranslatedText(data.translated_text || '')

      if (data.audio_base64) {
        const audioBlob = base64ToBlob(data.audio_base64, data.audio_mime_type || 'audio/wav')
        const audioUrl = URL.createObjectURL(audioBlob)
        setSpeechAudioUrl((prev) => {
          if (prev) {
            URL.revokeObjectURL(prev)
          }
          return audioUrl
        })
      } else {
        setSpeechAudioUrl((prev) => {
          if (prev) {
            URL.revokeObjectURL(prev)
          }
          return ''
        })

        if (data.translated_text && window.speechSynthesis) {
          const utter = new SpeechSynthesisUtterance(data.translated_text)
          utter.lang = getBrowserTtsLang(normalizedSpeechTargetLanguage)
          window.speechSynthesis.cancel()
          window.speechSynthesis.speak(utter)
        }
      }

      if (data.audio_base64) {
        setSpeechStatus('Speech pipeline complete. Play translated audio below.')
      } else {
        setSpeechStatus(
          'Text translation completed. Backend TTS unavailable, used browser speech fallback.'
        )
      }
    } catch (err) {
      const message = err.message || 'Unable to process speech pipeline.'
      setError(message)
      if (message.toLowerCase().includes('no speech detected')) {
        setSpeechStatus('No speech detected. Speak louder for 2-5 seconds and keep mic closer.')
      } else {
        setSpeechStatus(`Speech pipeline failed: ${message}`)
      }
    } finally {
      setSpeechBusy(false)
    }
  }

  const onFileChange = (event) => {
    const file = event.target.files?.[0]
    setResult(null)
    setError('')

    if (!file) {
      setSelectedFile(null)
      setPreviewUrl('')
      return
    }

    const isValidType =
      file.type === 'application/pdf' ||
      file.type === 'image/png' ||
      file.type === 'image/jpeg' ||
      file.type === 'image/webp'

    if (!isValidType) {
      setSelectedFile(null)
      setPreviewUrl('')
      setError('Upload PNG, JPG, WEBP, or PDF only.')
      return
    }

    setSelectedFile(file)
    if (file.type.startsWith('image/')) {
      const objectUrl = URL.createObjectURL(file)
      setPreviewUrl(objectUrl)
    } else {
      setPreviewUrl('')
    }
  }

  const processDocument = async () => {
    if (!selectedFile) {
      setError('Please upload an image or PDF first.')
      return
    }

    setLoading(true)
    setError('')

    try {
      const formData = new FormData()
      formData.append('file', selectedFile)
      formData.append('target_language', normalizedTargetLanguage)
      formData.append('include_back_translation', String(includeBackTranslation))

      const response = await fetch(`${API_BASE}/api/ocr/process`, {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Processing failed')
      }

      setResult(data)
    } catch (err) {
      setError(err.message || 'Unable to process document.')
    } finally {
      setLoading(false)
    }
  }

  const exportJson = () => {
    if (!result) {
      return
    }

    const blob = new Blob([JSON.stringify(result, null, 2)], {
      type: 'application/json',
    })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${result.filename || 'ocr-result'}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  const exportPdf = () => {
    if (!result) {
      return
    }

    const pdf = new jsPDF({
      orientation: 'portrait',
      unit: 'mm',
      format: 'a4',
    })

    const pageWidth = 210
    const pageHeight = 297
    const margin = 12

    pdf.setFontSize(16)
    pdf.text('PS04 OCR Translation Report', margin, 14)
    pdf.setFontSize(10)
    pdf.text(`File: ${result.filename}`, margin, 20)
    pdf.text(`Target language: ${result.target_language}`, margin, 25)

    result.blocks.forEach((block) => {
      const [x, y, w, h] = block.bbox
      const boxX = margin + x * (pageWidth - margin * 2)
      const boxY = 35 + y * (pageHeight - 50)
      const boxW = Math.max(14, w * (pageWidth - margin * 2))
      const boxH = Math.max(10, h * (pageHeight - 50))

      pdf.setDrawColor(13, 110, 253)
      pdf.rect(boxX, boxY, boxW, boxH)

      pdf.setFontSize(8)
      const translated = pdf.splitTextToSize(block.translated_text, boxW - 2)
      pdf.text(translated, boxX + 1, boxY + 4)
    })

    pdf.save(`${result.filename || 'translated'}.pdf`)
  }

  return (
    <div className="app-shell">
      <header className="hero-head">
        <p className="eyebrow">CODESTORM Hackathon 2K26</p>
        <h1>AI OCR for Multi-Foreign Language Documents</h1>
        <p className="sub-head">
          Upload images or scanned PDFs, detect script blocks, translate to your selected
          target language (with English used internally), fetch source text, and export JSON or PDF.
        </p>
        <p className="sub-head" style={{ marginTop: '0.5rem' }}>
          <a href="/video">Open Video Subtitle Page</a>
        </p>
      </header>

      <section className="control-panel">
        <div className="field">
          <label htmlFor="docUpload">Upload image or PDF</label>
          <input id="docUpload" type="file" accept="image/*,.pdf" onChange={onFileChange} />
        </div>

        <div className="field">
          <label htmlFor="targetLanguage">Translate to</label>
          <select
            id="targetLanguage"
            value={targetLanguage}
            onChange={(event) => setTargetLanguage(event.target.value)}
          >
            {COMMON_TARGET_LANGUAGES.map((lang) => (
              <option key={lang} value={lang}>
                {lang}
              </option>
            ))}
          </select>
        </div>

        <div className="toggle-wrap">
          <label htmlFor="backTranslation">Enable back-translation</label>
          <input
            id="backTranslation"
            type="checkbox"
            checked={includeBackTranslation}
            onChange={(event) => setIncludeBackTranslation(event.target.checked)}
          />
        </div>

        <div className="actions-row">
          <button onClick={processDocument} disabled={loading || !selectedFile}>
            {loading ? 'Processing...' : 'Run OCR + Translation'}
          </button>
          <button onClick={exportJson} disabled={!result} className="secondary">
            Export JSON
          </button>
          <button onClick={exportPdf} disabled={!result} className="secondary">
            Export PDF
          </button>
        </div>
      </section>

      {error ? <p className="error-line">{error}</p> : null}

      <section className="speech-panel">
        <div className="speech-head">
          <h2>Voice Translation (Speech → Text → English → Target → Speech)</h2>
          <p className="speech-status">{speechStatus}</p>
        </div>

        <div className="speech-target-field">
          <label htmlFor="speechTargetLanguage">Voice target language</label>
          <select
            id="speechTargetLanguage"
            value={speechTargetLanguage}
            onChange={(event) => setSpeechTargetLanguage(event.target.value)}
          >
            {COMMON_TARGET_LANGUAGES.map((lang) => (
              <option key={lang} value={lang}>
                {lang}
              </option>
            ))}
          </select>
        </div>

        <div className="speech-actions">
          <button onClick={startSpeechRecording} disabled={speechRecording || speechBusy}>
            Start Voice Recording
          </button>
          <button onClick={stopSpeechRecording} disabled={!speechRecording} className="secondary">
            Stop Voice Recording
          </button>
          <button
            onClick={runSpeechPipeline}
            disabled={speechBusy || speechRecording || !speechClipUrl}
          >
            {speechBusy ? 'Processing Voice...' : `Translate Voice to ${normalizedSpeechTargetLanguage}`}
          </button>
        </div>

        <div className="speech-audio-wrap">
          <h3>Recorded input</h3>
          {speechClipUrl ? (
            <>
              <audio controls src={speechClipUrl} className="speech-audio-player" />
              <p className="speech-duration">Duration: {speechDurationSec.toFixed(1)}s</p>
            </>
          ) : (
            <p>No voice clip recorded yet.</p>
          )}
        </div>

        <div className="speech-grid">
          <article className="speech-card">
            <h3>Recognized speech</h3>
            {speechSourceText ? <pre className="text-output">{speechSourceText}</pre> : <p>No speech text yet.</p>}
          </article>

          <article className="speech-card">
            <h3>English bridge text</h3>
            {speechEnglishText ? <pre className="text-output">{speechEnglishText}</pre> : <p>No English bridge text yet.</p>}
          </article>

          <article className="speech-card">
            <h3>Target language text ({normalizedSpeechTargetLanguage})</h3>
            {speechTranslatedText ? (
              <pre className="text-output">{speechTranslatedText}</pre>
            ) : (
              <p>No target translation yet.</p>
            )}
          </article>
        </div>

        <div className="speech-audio-wrap">
          <h3>Translated voice output</h3>
          {speechAudioUrl ? (
            <audio controls src={speechAudioUrl} className="speech-audio-player" />
          ) : (
            <p>No translated voice yet.</p>
          )}
        </div>
      </section>

      <section className="camera-panel">
        <div className="camera-head">
          <h2>Live Camera Text Detection</h2>
          <p className="camera-status">{liveStatus}</p>
        </div>

        <div className="camera-layout">
          <div className="camera-view">
            {cameraActive ? (
              <video
                ref={videoRef}
                className="camera-video"
                autoPlay
                playsInline
                muted
              />
            ) : (
              <div className="camera-off">Camera preview is off. Start camera to detect live text.</div>
            )}
            <canvas ref={canvasRef} className="camera-canvas" />
          </div>

          <div className="camera-actions">
            <button onClick={startCamera} disabled={cameraActive}>
              Start Camera
            </button>
            <button onClick={stopCamera} disabled={!cameraActive} className="secondary">
              Stop Camera
            </button>
            <button onClick={startRecording} disabled={!cameraActive || recording}>
              Start Recording
            </button>
            <button onClick={stopRecording} disabled={!recording} className="secondary">
              Stop Recording
            </button>
            <button onClick={startLiveDetection} disabled={!cameraActive || liveDetecting}>
              Start Live Detect
            </button>
            <button onClick={stopLiveDetection} disabled={!liveDetecting} className="secondary">
              Stop Live Detect
            </button>
            <button
              onClick={detectFromCameraFrame}
              disabled={!cameraActive || liveBusy}
              className="secondary"
            >
              {liveBusy ? 'Detecting...' : 'Detect Once'}
            </button>
            <button
              onClick={capturePhotoFromCamera}
              disabled={cameraTranslateBusy}
            >
              {cameraTranslateBusy ? 'Capturing...' : 'Capture Photo'}
            </button>
            <button onClick={clearLiveHistory} className="secondary">
              Clear Debug
            </button>
          </div>
        </div>

        <div className="camera-debug-grid">
          <div className="camera-text-wrap">
            <h3>Live detected text</h3>
            {liveText ? <pre className="text-output">{liveText}</pre> : <p>No live text detected yet.</p>}
          </div>

          <div className="camera-text-wrap">
            <h3>Last frame sent to OCR</h3>
            {liveFramePreview ? (
              <img src={liveFramePreview} alt="Last frame sent for OCR" className="live-frame-preview" />
            ) : (
              <p>No frame sent yet.</p>
            )}
          </div>
        </div>

        <div className="camera-text-wrap">
          <h3>Captured photo</h3>
          {capturedPhotoUrl ? (
            <img
              src={capturedPhotoUrl}
              alt="Captured camera photo"
              className="live-frame-preview"
            />
          ) : (
            <p>No captured photo yet.</p>
          )}
        </div>

        <div className="camera-text-wrap">
          <h3>Detection timeline (mini recording)</h3>
          {!liveFrameHistory.length ? (
            <p>No detection timeline yet.</p>
          ) : (
            <div className="frame-history">
              {liveFrameHistory.map((item) => (
                <article key={item.id} className="frame-chip">
                  <img src={item.image} alt={`Detection frame at ${item.stamp}`} />
                  <p className="frame-stamp">{item.stamp}</p>
                  <p className="frame-snippet">{item.snippet}</p>
                </article>
              ))}
            </div>
          )}
        </div>

        <div className="camera-text-wrap">
          <h3>Recorded camera session</h3>
          {recordedVideoUrl ? (
            <video className="recorded-video" src={recordedVideoUrl} controls playsInline />
          ) : (
            <p>No recording yet. Start camera and recording to capture a session.</p>
          )}
        </div>
      </section>

      <section className="result-grid">
        <article className="card viewer">
          <h2>Source + bounding blocks</h2>
          {!selectedFile ? <p>Upload a file to preview content.</p> : null}

          {selectedFile?.type === 'application/pdf' ? (
            <div className="pdf-placeholder">PDF uploaded: {selectedFile.name}</div>
          ) : null}

          {imagePreview ? (
            <div className="image-stage">
              <img src={imagePreview} alt="Uploaded document preview" className="preview-image" />
              {activeBlocks.map((block) => {
                const [x, y, w, h] = block.bbox
                return (
                  <div
                    key={block.id}
                    className="bbox"
                    style={{
                      left: `${x * 100}%`,
                      top: `${y * 100}%`,
                      width: `${w * 100}%`,
                      height: `${h * 100}%`,
                    }}
                    title={`${block.language} (${Math.round(block.confidence * 100)}%)`}
                  />
                )
              })}
            </div>
          ) : null}
        </article>

        <article className="card">
          <h2>OCR output by block</h2>
          {!result?.blocks?.length ? (
            <p>No OCR result yet.</p>
          ) : (
            <div className="blocks-list">
              {result.blocks.map((block) => (
                <div key={block.id} className="block-row">
                  <div className="meta">
                    <span>{block.language}</span>
                    <strong>{Math.round(block.confidence * 100)}%</strong>
                  </div>
                  <p>
                    <b>Original:</b> {block.original_text}
                  </p>
                  <p>
                    <b>Translation:</b> {block.translated_text}
                  </p>
                  {block.back_translated_text ? (
                    <p>
                      <b>Back:</b> {block.back_translated_text}
                    </p>
                  ) : null}
                </div>
              ))}
            </div>
          )}
        </article>

        <article className="card">
          <h2>Extracted text from image/PDF</h2>
          {!result?.extracted_text ? (
            <p>No extracted text yet.</p>
          ) : (
            <pre className="text-output">{result.extracted_text}</pre>
          )}
        </article>
      </section>
    </div>
  )
}

export default App
