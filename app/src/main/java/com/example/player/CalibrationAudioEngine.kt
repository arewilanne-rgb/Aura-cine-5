package com.example.player

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.os.Build
import com.example.player.dsp.HrirBank
import com.example.player.dsp.Spatial
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.tanh

/**
 * Real-time synthesized stereo test audio generator for the 10–15 s XTC & HRTF Calibration Assistant.
 * Usable anytime in Studio Aura Ciné even when no video is playing.
 */
class CalibrationAudioEngine(
    private val context: Context? = null,
) {

    enum class Mode {
        XTC_SPEAKERS,
        HRTF_HEADPHONES,
    }

    private val sampleRate = 48_000
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var playJob: Job? = null
    private var audioFocusRequest: AudioFocusRequest? = null

    @Volatile var activeMode: Mode = Mode.XTC_SPEAKERS
        private set
    @Volatile var distMeters: Float = 0.55f
        private set
    @Volatile var spkHalfMeters: Float = 0.163f
        private set
    @Volatile var hrtfProfile: Int = 0
        private set
    @Volatile private var stopRequested: Boolean = false
    @Volatile var isPlaying: Boolean = false
        private set

    fun updateParameters(
        mode: Mode,
        distMeters: Float,
        spkHalfMeters: Float,
        hrtfProfile: Int,
    ) {
        this.activeMode = mode
        this.distMeters = distMeters.coerceIn(0.30f, 1.10f)
        this.spkHalfMeters = spkHalfMeters.coerceIn(0.065f, 0.22f)
        this.hrtfProfile = hrtfProfile.coerceIn(0, 2)
    }

    private fun requestAudioFocus() {
        val am = context?.getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                val req = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_MOVIE)
                            .build()
                    )
                    .setOnAudioFocusChangeListener { change ->
                        if (change == AudioManager.AUDIOFOCUS_LOSS ||
                            change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT
                        ) {
                            stop()
                        }
                    }
                    .build()
                audioFocusRequest = req
                am.requestAudioFocus(req)
            }
        }
    }

    private fun abandonAudioFocus() {
        val am = context?.getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                audioFocusRequest?.let { am.abandonAudioFocusRequest(it) }
                audioFocusRequest = null
            }
        }
    }

    companion object {
        const val DURATION_SECONDS = 15.0
    }

    fun start(
        mode: Mode,
        distMeters: Float,
        spkHalfMeters: Float,
        hrtfProfile: Int,
        onFinished: (() -> Unit)? = null,
    ) {
        updateParameters(mode, distMeters, spkHalfMeters, hrtfProfile)
        if (playJob?.isActive == true) {
            stop()
        }
        stopRequested = false
        isPlaying = true
        requestAudioFocus()

        playJob = scope.launch {
            var track: AudioTrack? = null
            var completedNaturally = false
            try {
                val minBytes = AudioTrack.getMinBufferSize(
                    sampleRate,
                    AudioFormat.CHANNEL_OUT_STEREO,
                    AudioFormat.ENCODING_PCM_FLOAT,
                ).coerceAtLeast(4096)

                track = AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_MOVIE)
                            .build()
                    )
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                            .setSampleRate(sampleRate)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                            .build()
                    )
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .setBufferSizeInBytes(minBytes * 2)
                    .build()

                track.play()
                completedNaturally = renderLoop(track)
            } catch (_: Throwable) {
                // Safe no-op if audio hardware is unavailable
            } finally {
                isPlaying = false
                abandonAudioFocus()
                try {
                    track?.pause()
                    track?.flush()
                    track?.stop()
                    track?.release()
                } catch (_: Throwable) {
                }
                if (completedNaturally && !stopRequested) {
                    onFinished?.invoke()
                }
            }
        }
    }

    fun stop() {
        stopRequested = true
        playJob?.cancel()
        playJob = null
        isPlaying = false
        abandonAudioFocus()
    }

    fun release() {
        stop()
        scope.cancel()
    }

    private fun renderLoop(track: AudioTrack): Boolean {
        val fs = sampleRate.toDouble()
        val maxSamples = (DURATION_SECONDS * fs).toLong()
        val fadeOutStartSample = ((DURATION_SECONDS - 0.14) * fs).toLong()
        val fadeOutSpan = (maxSamples - fadeOutStartSample).coerceAtLeast(1L).toDouble()
        val blockFrames = 512
        val pcm = FloatArray(blockFrames * 2)

        // Real 64-tap Wiener-Hopf Stereo-Dipole XTC (Spatial) with click-free 20 ms dual-FIR crossfade
        val spatial = Spatial().apply { prepare(fs) }
        val sdK = spatial.sdTapCount().coerceIn(32, 64)
        val sdRing = DoubleArray(64)
        var sdW = 0
        var lastD = -1.0
        var lastSpkHalf = -1.0
        val tapL = DoubleArray(sdK)
        val tapR = DoubleArray(sdK)
        val prevTapL = DoubleArray(sdK)
        val prevTapR = DoubleArray(sdK)
        val xfadeLen = (fs * 0.020).toInt().coerceAtLeast(1)
        var xfadePos = xfadeLen

        // Real 64-tap KEMAR/SADIE-inspired Binaural HRIR bank (identical to headphone movie playback)
        val hrir = HrirBank().apply { prepare(fs) }
        var lastMode = activeMode

        var sampleIndex = 0L
        var masterFade = 0.0
        val fadeStep = 1.0 / (fs * 0.035) // 35 ms click-free fade

        while (scope.isActive && !stopRequested && sampleIndex < maxSamples) {
            val mode = activeMode
            if (mode != lastMode) {
                sdRing.fill(0.0)
                hrir.reset()
                lastMode = mode
            }
            val dCl = distMeters.toDouble().coerceIn(0.30, 1.10)
            val spkHalf = spkHalfMeters.toDouble().coerceIn(0.065, 0.22)
            if (mode == Mode.XTC_SPEAKERS && (abs(dCl - lastD) > 0.004 || abs(spkHalf - lastSpkHalf) > 0.002)) {
                val hadPrev = lastD > 0.0
                if (hadPrev) {
                    System.arraycopy(tapL, 0, prevTapL, 0, sdK)
                    System.arraycopy(tapR, 0, prevTapR, 0, sdK)
                }
                spatial.rebuildXtcStereoDipole(
                    d = dCl,
                    hx = 0.0,
                    spkHalf = spkHalf,
                    calOffS = 0.0,
                    isLand = spkHalf >= 0.11,
                    s8uCal = true,
                )
                for (k in 0 until sdK) {
                    tapL[k] = spatial.sdTapL(k)
                    tapR[k] = spatial.sdTapR(k)
                }
                xfadePos = if (hadPrev) 0 else xfadeLen
                lastD = dCl
                lastSpkHalf = spkHalf
            }

            val prof = hrtfProfile.coerceIn(0, 2)

            for (i in 0 until blockFrames) {
                val t = sampleIndex.toDouble() / fs
                val cycle = t % 2.5
                val tailFade = if (sampleIndex >= fadeOutStartSample) {
                    ((maxSamples - sampleIndex).toDouble() / fadeOutSpan).coerceIn(0.0, 1.0)
                } else {
                    1.0
                }
                masterFade = (masterFade + fadeStep).coerceAtMost(1.0) * tailFade

                // Synthesize pleasant acoustic calibration cue:
                // 0.0-0.75s: centered warm vocal formant anchor (185/555/1480 Hz)
                // 0.75-1.65s: smooth left-to-right stereo spatial sweep (330/660/1320/2640 Hz)
                // 1.65-2.40s: wide cinema chord shimmer showing stage width & externalization
                var srcL = 0.0
                var srcR = 0.0
                when {
                    cycle < 0.75 -> {
                        val env = sin(PI * cycle / 0.75).let { it * it } * 0.24
                        val voice = 0.52 * sin(2 * PI * 185.0 * t) +
                            0.30 * sin(2 * PI * 555.0 * t) +
                            0.18 * sin(2 * PI * 1480.0 * t)
                        srcL = env * voice
                        srcR = env * voice
                    }
                    cycle < 1.65 -> {
                        val u = (cycle - 0.75) / 0.90
                        val env = sin(PI * u) * 0.26
                        val pan = 0.5 * (1.0 - cos(2.0 * PI * u)) // L -> R -> L smooth arc
                        val tone = 0.45 * sin(2 * PI * 330.0 * t) +
                            0.30 * sin(2 * PI * 660.0 * t) +
                            0.15 * sin(2 * PI * 1320.0 * t) +
                            0.10 * sin(2 * PI * 2640.0 * t)
                        srcL = env * tone * (1.0 - 0.85 * pan)
                        srcR = env * tone * (0.15 + 0.85 * pan)
                    }
                    else -> {
                        val u = (cycle - 1.65) / 0.75
                        val env = sin(PI * u) * 0.22
                        val center = 0.35 * sin(2 * PI * 220.0 * t)
                        val wide = 0.35 * sin(2 * PI * 440.0 * t) +
                            0.25 * sin(2 * PI * 880.0 * t) +
                            0.20 * sin(2 * PI * 3100.0 * t)
                        srcL = env * (center + wide)
                        srcR = env * (center - wide)
                    }
                }

                val outL: Double
                val outR: Double
                if (mode == Mode.XTC_SPEAKERS) {
                    val mid = 0.5 * (srcL + srcR)
                    val side = 0.5 * (srcL - srcR)
                    sdRing[sdW] = side
                    var convL = 0.0
                    var convR = 0.0
                    if (xfadePos < xfadeLen) {
                        val wNew = xfadePos.toDouble() / xfadeLen.toDouble()
                        val wOld = 1.0 - wNew
                        var cOldL = 0.0
                        var cOldR = 0.0
                        var rIdx = sdW
                        for (k in 0 until sdK) {
                            val s = sdRing[rIdx]
                            convL += tapL[k] * s
                            convR += tapR[k] * s
                            cOldL += prevTapL[k] * s
                            cOldR += prevTapR[k] * s
                            rIdx = (rIdx - 1) and 63
                        }
                        convL = wOld * cOldL + wNew * convL
                        convR = wOld * cOldR + wNew * convR
                        xfadePos++
                    } else {
                        var rIdx = sdW
                        for (k in 0 until sdK) {
                            val s = sdRing[rIdx]
                            convL += tapL[k] * s
                            convR += tapR[k] * s
                            rIdx = (rIdx - 1) and 63
                        }
                    }
                    sdW = (sdW + 1) and 63
                    val rawXtcL = 0.82 * convL
                    val rawXtcR = -0.82 * convR
                    val pk = max(abs(rawXtcL), abs(rawXtcR))
                    val satScale = if (pk > 1e-12) (0.62 * tanh(pk / 0.62)) / pk else 1.0
                    outL = mid + side + rawXtcL * satScale
                    outR = mid - side + rawXtcR * satScale
                } else {
                    hrir.process(srcL, srcR, prof)
                    outL = srcL + hrir.outDeltaL
                    outR = srcR + hrir.outDeltaR
                }

                pcm[i * 2] = (outL * masterFade).toFloat().coerceIn(-0.95f, 0.95f)
                pcm[i * 2 + 1] = (outR * masterFade).toFloat().coerceIn(-0.95f, 0.95f)
                sampleIndex++
            }

            val written = track.write(pcm, 0, pcm.size, AudioTrack.WRITE_BLOCKING)
            if (written < 0) break
        }
        return sampleIndex >= maxSamples && !stopRequested
    }
}
