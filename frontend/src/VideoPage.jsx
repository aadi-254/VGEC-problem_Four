import { useEffect, useMemo, useState } from 'react'
import './VideoPage.css'

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

const TARGET_VIDEO_LANGUAGES = [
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

function VideoPage() {
  const [videoFile, setVideoFile] = useState(null)
  const [videoUrl, setVideoUrl] = useState('')
  const [sourceSubtitleText, setSourceSubtitleText] = useState('')
  const [translatedSubtitleText, setTranslatedSubtitleText] = useState('')
  const [subtitleFilePath, setSubtitleFilePath] = useState('')
  const [translatedSubtitleFilePath, setTranslatedSubtitleFilePath] = useState('')
  const [segments, setSegments] = useState([])
  const [translatedSegments, setTranslatedSegments] = useState([])
  const [targetLanguage, setTargetLanguage] = useState('Hindi')
  const [localizedVideoUrl, setLocalizedVideoUrl] = useState('')
  const [localizedVideoFileName, setLocalizedVideoFileName] = useState('localized_video.mp4')
  const [loading, setLoading] = useState(false)
  const [localizing, setLocalizing] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    return () => {
      if (videoUrl) {
        URL.revokeObjectURL(videoUrl)
      }
    }
  }, [videoUrl])

  const parseResponse = async (response) => {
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

  const toAbsoluteApiUrl = (path) => {
    if (!path) {
      return ''
    }
    if (/^https?:\/\//i.test(path)) {
      return path
    }
    return `${API_BASE}${path}`
  }

  const subtitleFileName = useMemo(() => {
    const preferredPath = translatedSubtitleFilePath || subtitleFilePath
    if (!preferredPath) {
      return 'subtitles.txt'
    }
    const normalized = preferredPath.replace(/\\/g, '/')
    return normalized.split('/').pop() || 'subtitles.txt'
  }, [subtitleFilePath, translatedSubtitleFilePath])

  const effectiveSubtitleText = translatedSubtitleText || sourceSubtitleText

  const onVideoChange = (event) => {
    const file = event.target.files?.[0]

    setError('')
    setSourceSubtitleText('')
    setTranslatedSubtitleText('')
    setSubtitleFilePath('')
    setTranslatedSubtitleFilePath('')
    setSegments([])
    setTranslatedSegments([])
    setLocalizedVideoUrl('')
    setLocalizedVideoFileName('localized_video.mp4')

    if (!file) {
      setVideoFile(null)
      setVideoUrl('')
      return
    }

    if (!file.type.startsWith('video/')) {
      setVideoFile(null)
      setVideoUrl('')
      setError('Please select a valid video file.')
      return
    }

    const objectUrl = URL.createObjectURL(file)
    setVideoFile(file)
    setVideoUrl((prev) => {
      if (prev) {
        URL.revokeObjectURL(prev)
      }
      return objectUrl
    })
  }

  const fetchSubtitles = async () => {
    if (!videoFile) {
      setError('Upload a video file first.')
      return
    }

    setLoading(true)
    setError('')

    try {
      const formData = new FormData()
      formData.append('file', videoFile)

      const response = await fetch(`${API_BASE}/process`, {
        method: 'POST',
        body: formData,
      })

      const data = await parseResponse(response)

      if (!response.ok) {
        throw new Error(data.detail || 'Video subtitle processing failed')
      }

      setSourceSubtitleText(data.subtitle_text || '')
      setTranslatedSubtitleText('')
      setSubtitleFilePath(data.subtitle_file || '')
      setTranslatedSubtitleFilePath('')
      setSegments(Array.isArray(data.segments) ? data.segments : [])
      setTranslatedSegments([])
    } catch (err) {
      setError(err.message || 'Unable to fetch subtitles from video.')
    } finally {
      setLoading(false)
    }
  }

  const localizeVideo = async () => {
    if (!videoFile) {
      setError('Upload a video file first.')
      return
    }

    setLocalizing(true)
    setError('')

    try {
      const formData = new FormData()
      formData.append('file', videoFile)
      formData.append('target_language', targetLanguage)

      const response = await fetch(`${API_BASE}/api/video/localize`, {
        method: 'POST',
        body: formData,
      })

      const data = await parseResponse(response)
      if (!response.ok) {
        throw new Error(data.detail || 'Video localization failed')
      }

      setSourceSubtitleText(data.subtitle_text || '')
      setTranslatedSubtitleText(data.translated_subtitle_text || '')
      setSubtitleFilePath(data.subtitle_file || '')
      setTranslatedSubtitleFilePath(data.translated_subtitle_file || '')
      setSegments(Array.isArray(data.segments) ? data.segments : [])
      setTranslatedSegments(Array.isArray(data.translated_segments) ? data.translated_segments : [])

      const downloadUrl = toAbsoluteApiUrl(data.download_url || '')
      setLocalizedVideoUrl(downloadUrl)

      const outputPath = (data.localized_video_file || '').replace(/\\/g, '/')
      const outputName = outputPath.split('/').pop() || 'localized_video.mp4'
      setLocalizedVideoFileName(outputName)
    } catch (err) {
      setError(err.message || 'Unable to localize video.')
    } finally {
      setLocalizing(false)
    }
  }

  const downloadSubtitleText = () => {
    if (!effectiveSubtitleText) {
      return
    }
    const blob = new Blob([effectiveSubtitleText], { type: 'text/plain;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = subtitleFileName
    anchor.click()
    URL.revokeObjectURL(url)
  }

  const downloadLocalizedVideo = () => {
    if (!localizedVideoUrl) {
      return
    }
    const anchor = document.createElement('a')
    anchor.href = localizedVideoUrl
    anchor.download = localizedVideoFileName || 'localized_video.mp4'
    anchor.click()
  }

  return (
    <div className="video-shell">
      <header className="video-head">
        <p className="video-eyebrow">Video Subtitle Page</p>
        <h1>Video Subtitle + Language Localization</h1>
        <p>
          Upload a video, extract timestamped subtitles, translate into a target language, and export
          a muted video with translated subtitle overlays.
        </p>
        <a href="/" className="video-back-link">
          Back to OCR Dashboard
        </a>
      </header>

      <section className="video-control-panel">
        <div className="video-field">
          <label htmlFor="videoUpload">Upload video</label>
          <input id="videoUpload" type="file" accept="video/*" onChange={onVideoChange} />
        </div>

        <div className="video-field">
          <label htmlFor="videoTargetLanguage">Target subtitle language</label>
          <select
            id="videoTargetLanguage"
            value={targetLanguage}
            onChange={(event) => setTargetLanguage(event.target.value)}
          >
            {TARGET_VIDEO_LANGUAGES.map((lang) => (
              <option key={lang} value={lang}>
                {lang}
              </option>
            ))}
          </select>
          <p className="video-note">Localized output keeps subtitles and removes original audio.</p>
        </div>

        <div className="video-actions">
          <button onClick={fetchSubtitles} disabled={loading || !videoFile}>
            {loading ? 'Fetching subtitles...' : 'Fetch Subtitles'}
          </button>
          <button onClick={localizeVideo} disabled={localizing || !videoFile}>
            {localizing ? 'Generating localized video...' : `Generate Localized Video (${targetLanguage})`}
          </button>
          <button onClick={downloadSubtitleText} disabled={!effectiveSubtitleText} className="secondary">
            Download Subtitle Text
          </button>
          <button onClick={downloadLocalizedVideo} disabled={!localizedVideoUrl} className="secondary">
            Download Localized Video
          </button>
        </div>
      </section>

      {error ? <p className="video-error">{error}</p> : null}

      <section className="video-grid">
        <article className="video-card">
          <h2>Video Preview</h2>
          {videoUrl ? (
            <video className="video-preview" src={videoUrl} controls playsInline />
          ) : (
            <p>No video selected.</p>
          )}
        </article>

        <article className="video-card">
          <h2>Localized Video Preview (Muted)</h2>
          {localizedVideoUrl ? (
            <video className="video-preview" src={localizedVideoUrl} controls playsInline />
          ) : (
            <p>No localized video generated yet.</p>
          )}
        </article>

        <article className="video-card">
          <h2>Saved Subtitle File (Original)</h2>
          {subtitleFilePath ? <p className="video-file-path">{subtitleFilePath}</p> : <p>No subtitle file generated yet.</p>}
        </article>

        <article className="video-card">
          <h2>Saved Subtitle File (Translated)</h2>
          {translatedSubtitleFilePath ? (
            <p className="video-file-path">{translatedSubtitleFilePath}</p>
          ) : (
            <p>No translated subtitle file generated yet.</p>
          )}
        </article>

        <article className="video-card full-width">
          <h2>Original Subtitle Text</h2>
          {sourceSubtitleText ? <pre className="video-subtitle-text">{sourceSubtitleText}</pre> : <p>No subtitle output yet.</p>}
        </article>

        <article className="video-card full-width">
          <h2>Translated Subtitle Text ({targetLanguage})</h2>
          {translatedSubtitleText ? (
            <pre className="video-subtitle-text">{translatedSubtitleText}</pre>
          ) : (
            <p>No translated subtitle output yet.</p>
          )}
        </article>

        <article className="video-card full-width">
          <h2>Timestamped Segments (Original)</h2>
          {!segments.length ? (
            <p>No segments yet.</p>
          ) : (
            <div className="video-segment-list">
              {segments.map((segment, index) => (
                <div key={`${segment.start}-${segment.end}-${index}`} className="video-segment-item">
                  <strong>
                    [{segment.start.toFixed(2)} - {segment.end.toFixed(2)}]
                  </strong>
                  <span>{segment.text}</span>
                </div>
              ))}
            </div>
          )}
        </article>

        <article className="video-card full-width">
          <h2>Timestamped Segments (Translated)</h2>
          {!translatedSegments.length ? (
            <p>No translated segments yet.</p>
          ) : (
            <div className="video-segment-list">
              {translatedSegments.map((segment, index) => (
                <div key={`${segment.start}-${segment.end}-${index}`} className="video-segment-item">
                  <strong>
                    [{segment.start.toFixed(2)} - {segment.end.toFixed(2)}]
                  </strong>
                  <span>{segment.text}</span>
                </div>
              ))}
            </div>
          )}
        </article>
      </section>
    </div>
  )
}

export default VideoPage
