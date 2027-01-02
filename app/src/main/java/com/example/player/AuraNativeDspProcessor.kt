package com.example.player

import androidx.annotation.OptIn
import androidx.media3.common.C
import androidx.media3.common.audio.AudioProcessor
import androidx.media3.common.audio.BaseAudioProcessor
import androidx.media3.common.util.UnstableApi
import com.example.data.AuraCalMode
import com.example.data.AuraDeviceProfile
import com.example.data.AuraSceneRespiration
import com.example.data.AuraSettings
import com.example.data.AuraSoundLook
import com.example.data.AuraSpaceMode
import com.example.data.LiveHeadPose
import com.example.player.dsp.CpuBudgetGuard
import com.example.player.dsp.DeviceProfileSpec
import com.example.player.dsp.DspChain
import com.example.player.dsp.DspTuning
import com.example.player.dsp.LookSpec
import com.example.player.dsp.TelemetryCsvLogger
import com.example.player.dsp.TelemetrySnapshot
import com.example.player.dsp.VocalPlane
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Real-time native Jetpack Media3 [BaseAudioProcessor] powering the offline Cinema Player.
 *
 * Modular zero-allocation architecture delegating to [DspChain]:
 * - [com.example.player.dsp.StftDialogueAnalyzer]: 3-stream STFT Wiener + 8-band Bark (150 Hz–5 kHz) Side ducking
 *   + inter-channel coherence + F0/harmonicity estimator + speaker-change detector
 * - [com.example.player.dsp.VocalPlane]: sub-immune centered speech chain (zero-comb 100%-series EQ)
 * - [com.example.player.dsp.SidePlane]: <195 Hz isolation + 150 Hz–5 kHz Dialogue Priority + DeviceProfile Side cuts
 * - [com.example.player.dsp.SubBass]: <105 Hz sub + <165 Hz quadrature harmonics + split Attack/Body + >2 kHz verifier
 * - [com.example.player.dsp.Spatial]: Prime early reflections + 4x4 Hadamard FDN + Blauert Rear/Dome + calibrated XTC + HRTF
 * - [com.example.player.dsp.Limiter]: 3-band LR4 crest-adaptive headroom + DeviceProfile EQ + BS.1770 A/B + True-Peak
 * - [CpuBudgetGuard]: per-block nanoTime load tracking with progressive crossfaded degradation above 70% budget
 * - [TelemetryCsvLogger]: ring-buffered 1 Hz telemetry exportable as RFC-4180 CSV
 */
@OptIn(UnstableApi::class)
class AuraNativeDspProcessor(
    private val onTelemetry: (abGainDb: Float, abScene: String) -> Unit = { _, _ -> },
    private val onTelemetrySnapshot: (TelemetrySnapshot) -> Unit = {},
    val telemetryCsvLogger: TelemetryCsvLogger = TelemetryCsvLogger(),
) : BaseAudioProcessor() {

    data class DspConfig(
        val enabled: Boolean = true,
        val calMode: AuraCalMode = AuraCalMode.NEXT,
        val space: AuraSpaceMode = AuraSpaceMode.AURA,
        val voice: Float = 0.60f,
        val bass: Float = 0.55f,
        val immersion: Float = 0.50f,
        val punch: Float = 0.50f,
        val room: Float = 0.50f,
        val cinema: Boolean = false,
        val loud: Boolean = true,
        val nightMode: Boolean = false,
        val heightSound: Boolean = true,
        val calVoiceBody: Float = 1.00f,
        val calSighDetail: Float = 1.00f,
        val calPlaneSep: Float = 1.00f,
        val calAmbClarity: Float = 1.00f,
        val calSubImpact: Float = 1.00f,
        val abRefMode: AuraCalMode = AuraCalMode.V66,
        val abMatchEnabled: Boolean = false,
        val abMatchLocked: Boolean = false,
        val tabS8UltraCalEnabled: Boolean = true,
        val isExternalOutput: Boolean = false,
        val isLandscape: Boolean = true,
        val volumeDb: Float = -6f,
        val dist: Float = 0.55f,
        val spkHalfMeters: Float = 0f, // 0f = use active DeviceProfile default (0.159m S8U landscape, 0.155m generic)
        val headOffsetMeters: Float = 0f, // lateral head offset in meters (-0.20..+0.20) for asymmetric XTC
        val xtcCalOffsetUs: Float = 0f, // acoustic micro-measured XTC ITD trim (-60..+60 us)
        val hrtfProfile: Int = -1, // -1 = auto suggestion, 0 = Proximite, 1 = Cinema, 2 = Large
        val impactAttackMs: Float = 6.0f, // 3..10 ms
        val impactBodyMs: Float = 75.0f, // 40..120 ms
        val deviceProfile: AuraDeviceProfile = AuraDeviceProfile.AUTO,
        val look: AuraSoundLook = AuraSoundLook.AUTO,
        val reliefStrong: Boolean = false,
        val dolbyEnv: Boolean = true,
        val tuneGain: Float = 1.00f,
        val tuneBurst: Float = 1.00f,
        val tuneEnvDb: Float = 2.80f,
        val strictAbReference: Boolean = false, // Pure linear latency-aligned A/B reference (zero non-linearities)
        val roomEqBandsDb: List<Float> = AuraSettings.DEFAULT_ROOM_EQ_BANDS,
        val roomEqEnabled: Boolean = false,
        val sceneRespiration: AuraSceneRespiration = AuraSceneRespiration.NATURAL,
        val liveHeadActive: Boolean = false,
        val liveFaceDetected: Boolean = true,
        val roomEqBandsLeftDb: List<Float>? = null,
        val roomEqBandsRightDb: List<Float>? = null,
        val roomLrGainTrimDb: Float = 0f,
        val roomLrDelayMicros: Float = 0f,
        val roomPhaseFirLeft: List<Float> = emptyList(),
        val roomPhaseFirRight: List<Float> = emptyList(),
        val surfaceMode: com.example.data.AuraSurfaceMode = com.example.data.AuraSurfaceMode.NEUTRAL,
        val neuralBassDepth: Float = 1.00f,
        val neuralVoiceRemix: Float = 1.00f,
        val systemDspCompat: Boolean = false,
        val heritageEnabled: Boolean = false,
    ) {
        companion object {
            fun from(
                settings: AuraSettings,
                isExternalOutput: Boolean,
                isLandscape: Boolean,
                volumeDb: Float,
                liveHeadPose: LiveHeadPose? = null,
                detectedAutoSurface: com.example.data.AuraSurfaceMode = com.example.data.AuraSurfaceMode.NEUTRAL,
            ): DspConfig {
                val useLivePose = settings.liveHeadTrackingEnabled &&
                    liveHeadPose?.active == true &&
                    !isExternalOutput
                val resolvedSurface = if (settings.surfaceMode == com.example.data.AuraSurfaceMode.AUTO) {
                    if (detectedAutoSurface == com.example.data.AuraSurfaceMode.AUTO) {
                        com.example.data.AuraSurfaceMode.NEUTRAL
                    } else {
                        detectedAutoSurface
                    }
                } else {
                    settings.surfaceMode
                }
                return DspConfig(
                    enabled = settings.enabled,
                    calMode = settings.calMode,
                    space = settings.space,
                    voice = settings.voice,
                    bass = settings.bass,
                    immersion = settings.immersion,
                    punch = settings.punch,
                    room = settings.room,
                    cinema = settings.cinema,
                    loud = settings.loud,
                    nightMode = settings.nightMode,
                    heightSound = settings.heightSound,
                    calVoiceBody = settings.calVoiceBody,
                    calSighDetail = settings.calSighDetail,
                    calPlaneSep = settings.calPlaneSep,
                    calAmbClarity = settings.calAmbClarity,
                    calSubImpact = settings.calSubImpact,
                    abRefMode = settings.abRefMode,
                    abMatchEnabled = settings.abMatchEnabled,
                    abMatchLocked = settings.abMatchLocked,
                    tabS8UltraCalEnabled = settings.tabS8UltraCalEnabled,
                    isExternalOutput = isExternalOutput,
                    isLandscape = isLandscape,
                    volumeDb = volumeDb,
                    dist = if (useLivePose) liveHeadPose.distMeters else settings.dist,
                    spkHalfMeters = settings.spkHalfMeters,
                    headOffsetMeters = if (useLivePose) liveHeadPose.xMeters else settings.headOffsetMeters,
                    xtcCalOffsetUs = settings.xtcCalOffsetUs,
                    hrtfProfile = settings.hrtfProfile,
                    impactAttackMs = settings.impactAttackMs,
                    impactBodyMs = settings.impactBodyMs,
                    deviceProfile = settings.deviceProfile,
                    look = settings.look,
                    reliefStrong = settings.reliefStrong,
                    dolbyEnv = settings.dolbyEnv,
                    tuneGain = settings.tuneGain,
                    tuneBurst = settings.tuneBurst,
                    tuneEnvDb = settings.tuneEnvDb,
                    strictAbReference = settings.strictAbReference,
                    roomEqBandsDb = settings.roomEqBandsDb,
                    roomEqBandsLeftDb = settings.roomEqBandsLeftDb,
                    roomEqBandsRightDb = settings.roomEqBandsRightDb,
                    roomLrGainTrimDb = settings.roomLrGainTrimDb,
                    roomLrDelayMicros = settings.roomLrDelayMicros,
                    roomPhaseFirLeft = settings.roomPhaseFirLeft,
                    roomPhaseFirRight = settings.roomPhaseFirRight,
                    roomEqEnabled = settings.roomEqEnabled,
                    surfaceMode = resolvedSurface,
                    sceneRespiration = settings.sceneRespiration,
                    liveHeadActive = useLivePose,
                    liveFaceDetected = if (useLivePose) liveHeadPose.faceDetected else true,
                    neuralBassDepth = settings.neuralBassDepth.coerceIn(0.0f, 1.50f),
                    neuralVoiceRemix = settings.neuralVoiceRemix.coerceIn(0.0f, 1.50f),
                    systemDspCompat = settings.systemDspCompat,
                )
            }
        }
    }

    @Volatile
    private var config: DspConfig = DspConfig()

    @Volatile var lastAbGainDb: Float = 0f; private set
    @Volatile var lastAbScene: String = ""; private set
    @Volatile var lastTruePeakDb: Float = -96f; private set
    @Volatile var lastInCrestDb: Float = 4.1f; private set
    @Volatile var lastOutCrestDb: Float = 4.1f; private set
    @Volatile var lastCrestDropDb: Float = 0f; private set
    @Volatile var lastCorrelation: Float = 1f; private set
    @Volatile var lastStereoWidth: Float = 0f; private set
    @Volatile var lastXtcUs: Float = 137f; private set
    @Volatile var lastVocGate: Float = 0f; private set
    @Volatile var lastHarmonicity: Float = 0f; private set
    @Volatile var lastSpeakerChangeScore: Float = 0f; private set
    @Volatile var lastSyllabicMod: Float = 0f; private set
    @Volatile var lastCpuLoadPct: Float = 0f; private set
    @Volatile var lastQualityTier: Int = 0; private set
    @Volatile var lastStemVoice: Float = 0f; private set
    @Volatile var lastStemSfx: Float = 0f; private set
    @Volatile var lastStemMusic: Float = 0f; private set
    @Volatile var lastStemAmb: Float = 0f; private set
    @Volatile var lastStemBassClean: Float = 0f; private set
    @Volatile var lastStemLowOverlap: Float = 0f; private set
    @Volatile var lastStemVoiceMasking: Float = 0f; private set
    @Volatile var neuralBackendName: String = "INT8-Causal-CPU"; private set
    @Volatile var lastNeuralInferenceUs: Long = 0L; private set

    private val chain = DspChain()

    /** Exact end-to-end processing latency in samples (for strict latency-aligned A/B verification). */
    val totalLatencySamples: Int
        get() = chain.totalLatencySamples

    /** Active algorithmic latency in microseconds for ExoPlayer A/V lip-sync compensation (0 when bypassed). */
    val activeLatencyUs: Long
        get() {
            if (!isActive || bypassPassthroughActive || !config.enabled || sampleRateHz <= 0.0) return 0L
            return ((chain.totalLatencySamples * 1_000_000.0) / sampleRateHz).roundToInt().toLong()
        }

    private val cpuGuard = CpuBudgetGuard()
    private val windowMetricsBuf = FloatArray(5)

    private var sampleRateHz: Double = 48000.0
    private var channelCount: Int = 2
    private var encoding: Int = C.ENCODING_PCM_16BIT
    private var outEncoding: Int = C.ENCODING_PCM_16BIT
    // Partial-frame byte carry across queueInput calls (max frame size: 8 channels * 4 bytes = 32 bytes)
    private val carryBytes = ByteArray(32)
    private var carryLen = 0
    private val frameScratchBuf: ByteBuffer = ByteBuffer.wrap(carryBytes).order(ByteOrder.nativeOrder())

    // Telemetry throttle (~1 Hz)
    private var telemetryCounter = 0
    private var telemetryIntervalFrames = 48000

    // Per-sample ~12 ms gain smoothers + click-free bypass crossfade + post-flush fade-in
    private var paramsInitialized = false
    private var widthGainSm = 1.0
    private var roomMixSm = 0.0
    private var rearMixSm = 0.0
    private var domeMixSm = 0.0
    private var xtcMixSm = 0.0
    private var hrtfXfGainSm = 0.0
    private var hrtfConchaMixSm = 0.0
    private var subBoostSm = 0.0
    private var midGainSm = 1.0
    private var lookOutGainLinSm = 1.0
    private var deviceEqMixSm = 0.0
    private var roomEqMixSm = 0.0
    private var dolbyEnvGainSm = 0.0
    private var abGainLinSm = 1.0
    private var strictAbRefMixSm = 0.0
    private var wetSmooth = 1.0
    private var dryDelayTap = 0.0
    private var bypassPassthroughActive = false
    private var flushFadeFrames = 240
    private var flushFadePos = 240
    // Symmetric 8 ms fade-out -> atomic zero-crossing switch -> 8 ms fade-in on mode or speakers<->headphones switch
    private var modeSwitchPhase = 0 // 0 = idle, 1 = fading out previous config, 2 = fading in new config
    private var modeSwitchPos = 0
    private var modeSwitchFrames = 384
    private var latchedConfig: DspConfig? = null
    private var lastActiveIsNextOrCustom = false
    private var lastActiveExternal = false
    // Deterministic zero-alloc xorshift32 PRNG seed for 16-bit TPDF dithering (reset on flush/reset)
    private var ditherSeed: Int = 0x6D2B79F5
    // Block-level DspConfig preparation cache (skips redundant exp/pow/hypot/filter checks on identical consecutive blocks)
    private var lastPreparedCfg: DspConfig? = null
    private var lastPreparedTier: Int = -1
    private var lastPreparedSampleRate: Double = -1.0
    private var cIsNextOrCustom = false
    private var cIsExternalEffective = false
    private var cEffPlaneSep = 1.0
    private var cEffAmb = 1.0
    private var cWidthGain = 1.0
    private var cRoomMix = 0.0
    private var cRearMix = 0.0
    private var cDomeMix = 0.0
    private var cXtcMix = 0.0
    private var cHrtfXfGain = 0.0
    private var cHrtfConchaMix = 0.0
    private var cSubBoost = 0.0
    private var cMidGain = 1.0
    private var cLookOutGainLin = 1.0
    private var cDeviceEqMixTarget = 0.0
    private var cRoomEqMixTarget = 0.0
    private var cDolbyEnvGainTarget = 0.0
    private var cParamAlpha = 0.0026
    private var cStrictAbAlpha = 0.0041
    private var cWetRampStep = 0.0015
    private var cTargetDryDelay = 0.0
    private var cWetTarget = 1.0
    private var cStrictAbRefTarget = 0.0

    fun updateConfig(newConfig: DspConfig) {
        config = newConfig
    }

    /**
     * Attaches Android [android.content.Context] so the real-time 4-stem neural separator initializes
     * its deterministic INT8 causal GRU CPU backend on a dedicated lock-free background worker thread.
     */
    fun attachAndroidContext(context: android.content.Context) {
        chain.attachAndroidContext(context)
        neuralBackendName = chain.stft.neuralSeparator.backendName
    }

    /** Cleanly resets the INT8 stem backend and stops the background inference worker. */
    fun releaseNeuralBackend() {
        chain.shutdown()
    }

    /** Deterministic CPU load injection for unit-testing adaptive quality tier degradation. */
    fun setSimulatedCpuLoadRatioForTest(ratio: Double?) {
        cpuGuard.setSimulatedCpuLoadRatio(ratio)
    }

    fun exportTelemetryCsv(): String = telemetryCsvLogger.toCsv()

    override fun onConfigure(inputAudioFormat: AudioProcessor.AudioFormat): AudioProcessor.AudioFormat {
        if (inputAudioFormat.encoding != C.ENCODING_PCM_16BIT &&
            inputAudioFormat.encoding != C.ENCODING_PCM_24BIT &&
            inputAudioFormat.encoding != C.ENCODING_PCM_32BIT &&
            inputAudioFormat.encoding != C.ENCODING_PCM_FLOAT
        ) {
            throw AudioProcessor.UnhandledAudioFormatException(inputAudioFormat)
        }
        val inCh = inputAudioFormat.channelCount
        if (inCh !in 1..8) {
            return AudioProcessor.AudioFormat.NOT_SET
        }
        sampleRateHz = inputAudioFormat.sampleRate.toDouble().coerceIn(8000.0, 192000.0)
        channelCount = inCh
        encoding = inputAudioFormat.encoding
        outEncoding = if (inputAudioFormat.encoding == C.ENCODING_PCM_16BIT) {
            C.ENCODING_PCM_16BIT
        } else {
            C.ENCODING_PCM_FLOAT
        }
        carryLen = 0

        telemetryIntervalFrames = sampleRateHz.toInt().coerceAtLeast(8000)
        chain.prepare(sampleRateHz)
        cpuGuard.prepare(sampleRateHz)

        flushFadeFrames = (sampleRateHz * 0.005).toInt().coerceAtLeast(48)
        flushFadePos = flushFadeFrames
        modeSwitchFrames = (sampleRateHz * 0.008).toInt().coerceAtLeast(64)
        modeSwitchPhase = 0
        modeSwitchPos = 0
        latchedConfig = null
        lastPreparedCfg = null
        paramsInitialized = false
        dryDelayTap = 0.0

        val cfg = config
        val isNextOrCustom = cfg.calMode == AuraCalMode.NEXT || cfg.calMode == AuraCalMode.CUSTOM
        val devProfile = DeviceProfileSpec.resolve(
            requestedProfile = cfg.deviceProfile,
            isExternalOutput = cfg.isExternalOutput,
            tabS8UltraCalEnabled = cfg.tabS8UltraCalEnabled,
            isNextOrCustom = isNextOrCustom,
        )
        chain.ensureFilters(
            calMode = cfg.calMode,
            look = cfg.look,
            space = cfg.space,
            voice = cfg.voice,
            immersion = cfg.immersion,
            heightSound = cfg.heightSound,
            calSighDetail = cfg.calSighDetail,
            calAmbClarity = cfg.calAmbClarity,
            deviceProfile = devProfile,
        )
        chain.limiter.configureRoomEqAsymmetric(
            leftBandsDb = cfg.roomEqBandsLeftDb ?: cfg.roomEqBandsDb,
            rightBandsDb = cfg.roomEqBandsRightDb ?: cfg.roomEqBandsDb,
            lrGainTrimDb = cfg.roomLrGainTrimDb,
            lrDelayMicros = cfg.roomLrDelayMicros,
        )
        chain.spatial.configureRoomXtcRegularization(
            roomEqEnabled = isNextOrCustom && cfg.roomEqEnabled && !cfg.isExternalOutput,
            leftBandsDb = cfg.roomEqBandsLeftDb ?: cfg.roomEqBandsDb,
            rightBandsDb = cfg.roomEqBandsRightDb ?: cfg.roomEqBandsDb,
        )
        chain.limiter.configureRoomPhaseFir(cfg.roomPhaseFirLeft, cfg.roomPhaseFirRight)
        chain.limiter.configureSurfaceMode(cfg.surfaceMode)
        val outCh = if (channelCount >= 2) 2 else 1
        return if (outCh == inputAudioFormat.channelCount && outEncoding == inputAudioFormat.encoding) {
            inputAudioFormat
        } else {
            AudioProcessor.AudioFormat(inputAudioFormat.sampleRate, outCh, outEncoding)
        }
    }

    override fun onFlush() {
        chain.reset()
        cpuGuard.reset()
        telemetryCounter = 0
        carryLen = 0
        flushFadeFrames = (sampleRateHz * 0.005).toInt().coerceAtLeast(48)
        flushFadePos = 0
        modeSwitchPhase = 0
        modeSwitchPos = 0
        bypassPassthroughActive = false
        dryDelayTap = if (config.enabled) chain.totalLatencySamples.toDouble() else 0.0
        lastPreparedCfg = null
        ditherSeed = 0x6D2B79F5
    }

    override fun onReset() {
        chain.reset()
        cpuGuard.reset()
        chain.invalidateFilterCache()
        telemetryCounter = 0
        carryLen = 0
        paramsInitialized = false
        bypassPassthroughActive = false
        dryDelayTap = 0.0
        flushFadePos = flushFadeFrames
        modeSwitchPhase = 0
        modeSwitchPos = 0
        latchedConfig = null
        lastPreparedCfg = null
        ditherSeed = 0x6D2B79F5
    }

    override fun queueInput(inputBuffer: ByteBuffer) {
        val remaining = inputBuffer.remaining()
        if (remaining == 0) return

        val blockStartNs = System.nanoTime()
        val reqCfg = config
        val reqModeProfile = DspTuning.L3_ModeIsolation.forMode(reqCfg.calMode)
        val reqIsNextOrCustom = reqModeProfile.isNextOrCustom
        val reqDevProfile = DeviceProfileSpec.resolve(
            requestedProfile = reqCfg.deviceProfile,
            isExternalOutput = reqCfg.isExternalOutput,
            tabS8UltraCalEnabled = reqCfg.tabS8UltraCalEnabled,
            isNextOrCustom = reqIsNextOrCustom,
        )
        val reqIsExternalEffective = reqDevProfile.isHeadphones

        val inBytesPerSample = when (encoding) {
            C.ENCODING_PCM_FLOAT, C.ENCODING_PCM_32BIT -> 4
            C.ENCODING_PCM_24BIT -> 3
            else -> 2
        }
        val outBytesPerSample = if (outEncoding == C.ENCODING_PCM_FLOAT) 4 else 2
        val inCh = channelCount
        val outCh = if (inCh >= 2) 2 else 1
        val frameSize = inBytesPerSample * inCh

        // Fast bit-identical passthrough for 1ch/2ch when disabled and no partial carry is pending
        if (!reqCfg.enabled && inCh == outCh && encoding == outEncoding && carryLen == 0) {
            if (!paramsInitialized) {
                wetSmooth = 0.0
                dryDelayTap = 0.0
                paramsInitialized = true
                bypassPassthroughActive = true
                val outBuf = replaceOutputBuffer(remaining).order(ByteOrder.nativeOrder())
                outBuf.put(inputBuffer)
                outBuf.flip()
                return
            }
            if (wetSmooth <= 1e-4 && dryDelayTap <= 1e-4) {
                wetSmooth = 0.0
                dryDelayTap = 0.0
                bypassPassthroughActive = true
                val outBuf = replaceOutputBuffer(remaining).order(ByteOrder.nativeOrder())
                outBuf.put(inputBuffer)
                outBuf.flip()
                return
            }
        } else if (reqCfg.enabled && bypassPassthroughActive) {
            bypassPassthroughActive = false
            chain.reset()
            wetSmooth = 0.0
            dryDelayTap = 0.0
        }

        val totalBytes = carryLen + remaining
        val frameCount = totalBytes / frameSize
        val outByteCount = frameCount * outBytesPerSample * outCh
        val outBuf = replaceOutputBuffer(outByteCount)
        outBuf.order(ByteOrder.nativeOrder())

        if (frameCount <= 0) {
            inputBuffer.get(carryBytes, carryLen, remaining)
            carryLen += remaining
            outBuf.flip()
            return
        }

        var framesRemaining = frameCount
        while (framesRemaining > 0) {
            if (modeSwitchPhase == 0 && paramsInitialized && reqCfg.enabled &&
                (reqIsNextOrCustom != lastActiveIsNextOrCustom || reqIsExternalEffective != lastActiveExternal)
            ) {
                // Begin click-free 8 ms fade-out holding previous mode/output latched before switching at zero crossing
                modeSwitchPhase = 1
                modeSwitchPos = 0
            }
            val cfg = if (modeSwitchPhase == 1) (latchedConfig ?: reqCfg) else reqCfg
            val chunkFrames = if (modeSwitchPhase == 1) {
                min(framesRemaining, (modeSwitchFrames - modeSwitchPos).coerceAtLeast(1))
            } else {
                framesRemaining
            }

            val curTier = cpuGuard.qualityTier
            val f = chain.frame
            if (!paramsInitialized || cfg !== lastPreparedCfg || curTier != lastPreparedTier || sampleRateHz != lastPreparedSampleRate) {
                val modeProfile = DspTuning.L3_ModeIsolation.forMode(cfg.calMode)
                val isNextOrCustom = modeProfile.isNextOrCustom
                val isV66 = modeProfile.isV66
                val devProfile = DeviceProfileSpec.resolve(
                    requestedProfile = cfg.deviceProfile,
                    isExternalOutput = cfg.isExternalOutput,
                    tabS8UltraCalEnabled = cfg.tabS8UltraCalEnabled,
                    isNextOrCustom = isNextOrCustom,
                )
                chain.ensureFilters(
                    calMode = cfg.calMode,
                    look = cfg.look,
                    space = cfg.space,
                    voice = cfg.voice,
                    immersion = cfg.immersion,
                    heightSound = cfg.heightSound,
                    calSighDetail = cfg.calSighDetail,
                    calAmbClarity = cfg.calAmbClarity,
                    deviceProfile = devProfile,
                )
                chain.limiter.configureRoomEqAsymmetric(
                    leftBandsDb = cfg.roomEqBandsLeftDb ?: cfg.roomEqBandsDb,
                    rightBandsDb = cfg.roomEqBandsRightDb ?: cfg.roomEqBandsDb,
                    lrGainTrimDb = cfg.roomLrGainTrimDb,
                    lrDelayMicros = cfg.roomLrDelayMicros,
                )
                chain.spatial.configureRoomXtcRegularization(
                    roomEqEnabled = isNextOrCustom && cfg.roomEqEnabled && !cfg.isExternalOutput,
                    leftBandsDb = cfg.roomEqBandsLeftDb ?: cfg.roomEqBandsDb,
                    rightBandsDb = cfg.roomEqBandsRightDb ?: cfg.roomEqBandsDb,
                )
                chain.limiter.configureRoomPhaseFir(cfg.roomPhaseFirLeft, cfg.roomPhaseFirRight)
                chain.limiter.configureSurfaceMode(cfg.surfaceMode)

                val isExternalEffective = devProfile.isHeadphones
                val applyDeviceEq = isNextOrCustom && devProfile.applySpeakerEq && !isExternalEffective
                val deviceEqMixTarget = if (applyDeviceEq) {
                    if (cfg.isLandscape) 1.0 else devProfile.portraitEqScale
                } else {
                    0.0
                }
                val roomEqMixTarget = if (isNextOrCustom && cfg.roomEqEnabled && !isExternalEffective) 1.0 else 0.0

                val effPlaneSep = if (cfg.calMode == AuraCalMode.CUSTOM) {
                    cfg.calPlaneSep.toDouble().coerceIn(0.50, 1.80)
                } else {
                    modeProfile.defaultPlaneSep
                }
                val effSubImpact = if (cfg.calMode == AuraCalMode.CUSTOM) {
                    cfg.calSubImpact.toDouble().coerceIn(0.50, 1.80)
                } else {
                    modeProfile.defaultSubImpact
                }
                val effAmb = if (isNextOrCustom) cfg.calAmbClarity.toDouble().coerceIn(0.50, 1.80) else 1.0

                val tuneGainFactor = 0.45 + 0.55 * cfg.tuneGain.toDouble().coerceIn(0.60, 1.60)
                val tuneBurstFactor = (0.55 + 0.45 * cfg.tuneBurst.toDouble().coerceIn(0.50, 1.90)) *
                    (if (cfg.reliefStrong) 1.24 else 1.0)
                val dolbyEnvDb = if (isNextOrCustom && cfg.dolbyEnv && !isExternalEffective &&
                    cfg.space == AuraSpaceMode.DOLBY && cfg.isLandscape
                ) {
                    min(2.2, cfg.tuneEnvDb.toDouble().coerceIn(0.0, 6.0) * 0.35)
                } else {
                    0.0
                }
                val dolbyEnvGainTarget = if (dolbyEnvDb > 1e-4) (10.0.pow(dolbyEnvDb / 20.0) - 1.0) else 0.0

                val lk = LookSpec.forLook(cfg.look)
                val isAutoLook = cfg.look == AuraSoundLook.AUTO && isNextOrCustom
                val isBaselineLook = cfg.look == AuraSoundLook.AUTO || cfg.look == AuraSoundLook.NONE
                val nextLookHeadroomDb = if (isNextOrCustom) {
                    when (cfg.look) {
                        AuraSoundLook.ACTION -> 0.20
                        AuraSoundLook.EMOTION -> 0.20
                        AuraSoundLook.FANTASY -> 0.20
                        AuraSoundLook.CONCERT -> 0.18
                        else -> 0.0
                    }
                } else {
                    0.0
                }
                val effLookOutDb = lk.outLevelDb + nextLookHeadroomDb
                val lookOutGainLin = if (effLookOutDb != 0.0) 10.0.pow(effLookOutDb / 20.0) else 1.0

                val spaceWidthMul = when (cfg.space) {
                    AuraSpaceMode.DOLBY -> if (isNextOrCustom) {
                        if (isExternalEffective) 1.24 else if (cfg.isLandscape) 1.38 else 1.20
                    } else {
                        if (isExternalEffective) 1.20 else if (cfg.isLandscape) 1.30 else 1.15
                    }
                    AuraSpaceMode.AURA -> if (isNextOrCustom) {
                        if (isExternalEffective) 1.24 else if (cfg.isLandscape) 1.20 else 1.12
                    } else {
                        if (isExternalEffective) 1.15 else if (cfg.isLandscape) 1.24 else 1.12
                    }
                    AuraSpaceMode.STEREO -> 1.00
                }
                val systemDspCompatEffective = cfg.systemDspCompat && isNextOrCustom && !isExternalEffective
                val sysCompatAmbMul = if (systemDspCompatEffective) 0.55 else 1.0
                val sysCompatXtcMul = if (systemDspCompatEffective) 0.35 else 1.0
                val rawWidthGain = (1.0 + (spaceWidthMul - 1.0) * (0.45 + 0.55 * cfg.immersion.toDouble()) *
                    (if (modeProfile.widthV66Override > 0.0) modeProfile.widthV66Override else 0.90 + 0.20 * effPlaneSep) * tuneGainFactor) * lk.widthMul
                val widthGain = if (systemDspCompatEffective && rawWidthGain > 1.0) {
                    1.0 + (rawWidthGain - 1.0) * 0.50
                } else {
                    rawWidthGain
                }

                val roomMix = if (cfg.space == AuraSpaceMode.STEREO) {
                    lk.stereoRoomFloor
                } else {
                    val auraRoomTrim = if (isNextOrCustom && !isExternalEffective && cfg.space == AuraSpaceMode.AURA) 0.56 else 1.0
                    (0.05 + 0.16 * cfg.room.toDouble()) * auraRoomTrim * (if (cfg.cinema) 1.24 else 1.0) *
                        modeProfile.roomModeScale * lk.roomMul * (0.80 + 0.20 * tuneGainFactor) * sysCompatAmbMul
                }
                val rearMix = if (isNextOrCustom && cfg.space != AuraSpaceMode.STEREO) {
                    (0.16 + 0.26 * cfg.immersion.toDouble()) * lk.roomMul *
                        (if (cfg.space == AuraSpaceMode.AURA) 0.78 else 1.0) * tuneGainFactor * sysCompatAmbMul
                } else {
                    0.0
                }
                val domeMix = if (isNextOrCustom && cfg.heightSound && cfg.space != AuraSpaceMode.STEREO) {
                    (0.14 + 0.24 * cfg.immersion.toDouble()) *
                        (if (cfg.space == AuraSpaceMode.AURA) 0.96 else 1.0) * tuneGainFactor * sysCompatAmbMul
                } else {
                    0.0
                }
                val deepLowVolNative = if (isNextOrCustom && !isExternalEffective && cfg.loud) {
                    (((-18f - cfg.volumeDb) / 14f).coerceIn(0f, 1f)).toDouble()
                } else {
                    0.0
                }
                val fmContourNative = if (isNextOrCustom && !isExternalEffective) {
                    val t = ((cfg.volumeDb.toDouble() + 28.0) / 22.0).coerceIn(0.0, 1.0)
                    1.0 - t * t * (3.0 - 2.0 * t)
                } else {
                    0.0
                }
                val subBoost = (0.10 + 0.30 * cfg.bass.toDouble()) * effSubImpact * lk.subMul *
                    (if (cfg.loud && cfg.volumeDb < -12f) 1.15 else 1.0) *
                    (1.0 + 0.22 * deepLowVolNative) *
                    (if (isNextOrCustom && cfg.nightMode) 0.90 else 1.0)
                val punchScale = (0.08 + 0.26 * cfg.punch.toDouble()) * effSubImpact * lk.punchMul * tuneBurstFactor
                val midGain = if (isNextOrCustom) modeProfile.midBaseGain * lk.midMul else modeProfile.midBaseGain
                val fdnPollLp = 1.0 - exp(-2.0 * PI * lk.fdnCutHz / sampleRateHz)

                // Dual-Band Holographic Off-Screen XTC + Geometry-Coupled Early Reflections
                val dCl = cfg.dist.toDouble().coerceIn(0.30, 1.10)
                val spkHalf = if (cfg.spkHalfMeters > 0.05f) {
                    cfg.spkHalfMeters.toDouble().coerceIn(0.065, 0.22)
                } else {
                    devProfile.defaultSpkHalf(cfg.isLandscape)
                }
                val hx = if (isNextOrCustom) cfg.headOffsetMeters.toDouble().coerceIn(-0.20, 0.20) else 0.0
                val rLNear = hypot(if (cfg.isLandscape) max(0.02, spkHalf + hx - 0.0875) else kotlin.math.abs(spkHalf + hx - 0.0875), dCl)
                val rLFar = hypot(spkHalf + hx + 0.0875, dCl)
                val rRNear = hypot(if (cfg.isLandscape) max(0.02, spkHalf - hx - 0.0875) else kotlin.math.abs(spkHalf - hx - 0.0875), dCl)
                val rRFar = hypot(spkHalf - hx + 0.0875, dCl)
                val calOffS = if (isNextOrCustom) cfg.xtcCalOffsetUs.toDouble().coerceIn(-60.0, 60.0) * 1e-6 else 0.0
                val tauMin = if (cfg.isLandscape) 0.00007 else 0.000045
                val xtcTauL = ((rLFar - rLNear) / 343.0 + calOffS).coerceIn(tauMin, 0.00042)
                val xtcTauR = ((rRFar - rRNear) / 343.0 + calOffS).coerceIn(tauMin, 0.00042)
                val xtcTauS = 0.5 * (xtcTauL + xtcTauR)
                val maxXtcTap = (chain.spatial.xtcBufSize - 4).toDouble()
                val xtcTapF = (xtcTauS * sampleRateHz).coerceIn(1.0, maxXtcTap)
                val xtcTapFL = (xtcTauL * sampleRateHz).coerceIn(1.0, maxXtcTap)
                val xtcTapFR = (xtcTauR * sampleRateHz).coerceIn(1.0, maxXtcTap)
                val xtcTapLoFL = ((xtcTauL * 1.12).coerceIn(0.000075, 0.00046) * sampleRateHz).coerceIn(1.0, maxXtcTap)
                val xtcTapLoFR = ((xtcTauR * 1.12).coerceIn(0.000075, 0.00046) * sampleRateHz).coerceIn(1.0, maxXtcTap)
                val headIld = if (isNextOrCustom) (hx * 0.45).coerceIn(-0.12, 0.12) else 0.0
                val xtcIldL = 1.0 - headIld
                val xtcIldR = 1.0 + headIld
                val headIldLo = if (isNextOrCustom) (hx * 0.22).coerceIn(-0.07, 0.07) else 0.0
                val headIldHi = if (isNextOrCustom) (hx * 1.15).coerceIn(-0.24, 0.24) else 0.0
                val xtcIldLoL = 1.0 - headIldLo
                val xtcIldLoR = 1.0 + headIldLo
                val xtcIldHiL = 1.0 - headIldHi
                val xtcIldHiR = 1.0 + headIldHi
                chain.spatial.updateGeometry(spkHalf, dCl)
                val xtcBaseFc = if (cfg.isLandscape) devProfile.xtcBaseFcLandscapeHz else devProfile.xtcBaseFcPortraitHz
                val distFactor = ((0.85 - dCl) / 0.50).coerceIn(0.0, 1.0)
                val xtcFc = xtcBaseFc + 950.0 * distFactor
                val xtcLpA = 1.0 - exp(-2.0 * PI * xtcFc / sampleRateHz)
                val l5 = DspTuning.L5_SideAndSpatial
                val xtcLoLpA = 1.0 - exp(-2.0 * PI * l5.XTC_LO_LP_HZ / sampleRateHz)
                val xtcHiFc = (if (cfg.isLandscape) l5.XTC_HI_SHADOW_LANDSCAPE_HZ else l5.XTC_HI_SHADOW_PORTRAIT_HZ) + 450.0 * distFactor
                val xtcHiLpA = 1.0 - exp(-2.0 * PI * xtcHiFc / sampleRateHz)
                val xtcActive = isNextOrCustom && !isExternalEffective && cfg.space != AuraSpaceMode.STEREO
                val xtcMix = if (xtcActive) {
                    val portraitGuard = if (cfg.isLandscape) 1.0 else 0.56
                    val rawXtc = (0.38 + 0.24 * cfg.immersion.toDouble()) * portraitGuard *
                        (if (cfg.space == AuraSpaceMode.AURA) 0.84 else 0.96) * (0.80 + 0.20 * tuneGainFactor)
                    rawXtc.coerceIn(0.0, l5.XTC_RAW_MIX_CAP) * sysCompatXtcMul
                } else {
                    0.0
                }

                // 3-Profile Headphone HRTF (explicit user calibration 0..2 or auto suggestion)
                val hrtfIdx = if (cfg.hrtfProfile in 0..2) {
                    cfg.hrtfProfile
                } else when {
                    cfg.space == AuraSpaceMode.AURA -> 2
                    cfg.cinema -> 1
                    else -> 0
                }
                val hrtfActive = isNextOrCustom && isExternalEffective && cfg.space != AuraSpaceMode.STEREO
                val hrtfConchaMix = if (hrtfActive) {
                    val baseC = when (hrtfIdx) {
                        2 -> 0.22
                        1 -> 0.17
                        else -> 0.14
                    }
                    baseC * (0.45 + 0.55 * cfg.immersion.toDouble())
                } else {
                    0.0
                }
                val hrtfXfGain = if (hrtfActive) {
                    val profMul = when (hrtfIdx) {
                        1 -> 1.30
                        2 -> 1.46
                        else -> 1.12
                    }
                    0.17 * profMul * (0.45 + 0.55 * cfg.immersion.toDouble())
                } else {
                    0.0
                }

                val rawAtk = cfg.impactAttackMs.toDouble()
                val rawBody = cfg.impactBodyMs.toDouble()
                val atkMs = (if (isNextOrCustom && kotlin.math.abs(rawAtk - 6.0) < 0.05) lk.defaultImpactAttackMs else rawAtk).coerceIn(3.0, 10.0)
                val bodyMs = (if (isNextOrCustom && kotlin.math.abs(rawBody - 75.0) < 0.5) lk.defaultImpactBodyMs else rawBody).coerceIn(40.0, 120.0)
                chain.subBass.updateImpactTimes(atkMs, bodyMs)

                // Populate block-level invariants on DspFrame
                f.calMode = cfg.calMode
                f.modeIdx = cfg.calMode.index.coerceIn(0, 3)
                f.isNextOrCustom = isNextOrCustom
                f.isV66 = isV66
                f.isAutoLook = isAutoLook
                f.isBaselineLook = isBaselineLook
                f.isExternalEffective = isExternalEffective
                f.systemDspCompat = systemDspCompatEffective
                val volNorm = ((cfg.volumeDb + 36f) / 36f).coerceIn(0f, 1f).toDouble()
                val volT = ((volNorm - 0.35) / 0.45).coerceIn(0.0, 1.0)
                val volSs = volT * volT * (3.0 - 2.0 * volT)
                f.smartAmpVolDrive = if (isNextOrCustom && !isExternalEffective && cfg.tabS8UltraCalEnabled) {
                    0.35 + 0.65 * volSs
                } else {
                    0.0
                }
                f.isLandscape = cfg.isLandscape
                f.nightModeActive = cfg.nightMode
                f.abMatchEnabled = cfg.abMatchEnabled
                f.abMatchLocked = cfg.abMatchLocked
                f.hrtfActive = hrtfActive
                f.hrtfIdx = hrtfIdx
                f.look = lk
                f.deviceProfile = devProfile
                f.voiceNorm = cfg.voice.toDouble().coerceIn(0.0, 1.0)
                f.fmContour = fmContourNative
                f.voiceChestSpanDb = VocalPlane.chestSpanDb(f.voiceNorm, modeProfile)
                f.vBassDelta = cfg.calVoiceBody.toDouble().coerceIn(0.50, 1.80) - 1.0
                f.xtcTapF = xtcTapF
                f.xtcTapFL = xtcTapFL
                f.xtcTapFR = xtcTapFR
                f.xtcTapLoFL = xtcTapLoFL
                f.xtcTapLoFR = xtcTapLoFR
                f.xtcIldL = xtcIldL
                f.xtcIldR = xtcIldR
                f.xtcIldLoL = xtcIldLoL
                f.xtcIldLoR = xtcIldLoR
                f.xtcIldHiL = xtcIldHiL
                f.xtcIldHiR = xtcIldHiR
                f.xtcLpA = xtcLpA
                f.xtcLoLpA = xtcLoLpA
                f.xtcHiLpA = xtcHiLpA
                f.xtcTauS = xtcTauS
                f.spkHalfMeters = spkHalf
                f.distMeters = dCl
                f.headOffsetMeters = hx
                f.xtcCalOffsetSec = calOffS
                f.xtcHiCpuFade = if (curTier >= 2) 0.35 else 1.0
                f.punchScale = punchScale
                f.impactAttackMs = atkMs
                f.impactBodyMs = bodyMs
                f.fdnPollLp = fdnPollLp
                f.sceneRespirationMode = if (isNextOrCustom) cfg.sceneRespiration.index else 0
                f.liveHeadActive = cfg.liveHeadActive
                f.liveFaceDetected = cfg.liveFaceDetected
                f.liveHeadXMeters = hx
                f.isStereoSpace = (cfg.space == AuraSpaceMode.STEREO)
                f.immersionNorm = cfg.immersion.toDouble().coerceIn(0.0, 1.0)
                f.neuralBassDepth = cfg.neuralBassDepth.toDouble().coerceIn(0.0, 1.5)
                f.neuralVoiceRemix = cfg.neuralVoiceRemix.toDouble().coerceIn(0.0, 1.5)

                cIsNextOrCustom = isNextOrCustom
                cIsExternalEffective = isExternalEffective
                cEffPlaneSep = effPlaneSep
                cEffAmb = effAmb
                cWidthGain = widthGain
                cRoomMix = roomMix
                cRearMix = rearMix
                cDomeMix = domeMix
                cXtcMix = xtcMix
                cHrtfXfGain = hrtfXfGain
                cHrtfConchaMix = hrtfConchaMix
                cSubBoost = subBoost
                cMidGain = midGain
                cLookOutGainLin = lookOutGainLin
                cDeviceEqMixTarget = deviceEqMixTarget
                cRoomEqMixTarget = roomEqMixTarget
                cDolbyEnvGainTarget = dolbyEnvGainTarget
                cParamAlpha = 1.0 - exp(-1.0 / (sampleRateHz * 0.008))
                cStrictAbAlpha = 1.0 - exp(-1.0 / (sampleRateHz * 0.005))
                cWetRampStep = 1.0 / (sampleRateHz * 0.014).coerceAtLeast(32.0)
                cTargetDryDelay = if (isNextOrCustom) chain.limiter.lookaheadSamples.toDouble() else 0.0
                cWetTarget = if (cfg.enabled) 1.0 else 0.0
                cStrictAbRefTarget = if (cfg.strictAbReference) 1.0 else 0.0
                lastPreparedCfg = cfg
                lastPreparedTier = curTier
                lastPreparedSampleRate = sampleRateHz
            }

            val isNextOrCustom = cIsNextOrCustom
            val isExternalEffective = cIsExternalEffective
            val effPlaneSep = cEffPlaneSep
            val effAmb = cEffAmb
            val widthGain = cWidthGain
            val roomMix = cRoomMix
            val rearMix = cRearMix
            val domeMix = cDomeMix
            val xtcMix = cXtcMix
            val hrtfXfGain = cHrtfXfGain
            val hrtfConchaMix = cHrtfConchaMix
            val subBoost = cSubBoost
            val midGain = cMidGain
            val lookOutGainLin = cLookOutGainLin
            val deviceEqMixTarget = cDeviceEqMixTarget
            val roomEqMixTarget = cRoomEqMixTarget
            val dolbyEnvGainTarget = cDolbyEnvGainTarget
            val paramAlpha = cParamAlpha
            val strictAbAlpha = cStrictAbAlpha
            val wetRampStep = cWetRampStep
            val targetDryDelay = cTargetDryDelay
            // Single-tap fractional delay glide (0.05 samples/sample -> ~40 ms @ 48 kHz): 0.00 dB flat magnitude, zero comb notches
            val delayGlideStep = 0.05
            val wetTarget = cWetTarget
            val strictAbRefTarget = cStrictAbRefTarget
            if (!paramsInitialized) {
                widthGainSm = widthGain
                roomMixSm = roomMix
                rearMixSm = rearMix
                domeMixSm = domeMix
                xtcMixSm = xtcMix
                hrtfXfGainSm = hrtfXfGain
                hrtfConchaMixSm = hrtfConchaMix
                subBoostSm = subBoost
                midGainSm = midGain
                lookOutGainLinSm = lookOutGainLin
                deviceEqMixSm = deviceEqMixTarget
                roomEqMixSm = roomEqMixTarget
                dolbyEnvGainSm = dolbyEnvGainTarget
                abGainLinSm = chain.limiter.abGainLin
                strictAbRefMixSm = strictAbRefTarget
                wetSmooth = wetTarget
                dryDelayTap = if (cfg.enabled) targetDryDelay else 0.0
                lastActiveIsNextOrCustom = isNextOrCustom
                lastActiveExternal = isExternalEffective
                latchedConfig = cfg
                paramsInitialized = true
            } else if (modeSwitchPhase == 0) {
                latchedConfig = cfg
            }

        val inEnc = encoding
        val isFloatOut = outEncoding == C.ENCODING_PCM_FLOAT
        val isStereoOut = outCh == 2
        val reducedCpuTier = cpuGuard.qualityTier >= 1

        for (i in 0 until chunkFrames) {
            widthGainSm += paramAlpha * (widthGain - widthGainSm)
            roomMixSm += paramAlpha * (roomMix - roomMixSm)
            rearMixSm += paramAlpha * (rearMix - rearMixSm)
            domeMixSm += paramAlpha * (domeMix - domeMixSm)
            xtcMixSm += paramAlpha * (xtcMix - xtcMixSm)
            hrtfXfGainSm += paramAlpha * (hrtfXfGain - hrtfXfGainSm)
            hrtfConchaMixSm += paramAlpha * (hrtfConchaMix - hrtfConchaMixSm)
            subBoostSm += paramAlpha * (subBoost - subBoostSm)
            midGainSm += paramAlpha * (midGain - midGainSm)
            lookOutGainLinSm += paramAlpha * (lookOutGainLin - lookOutGainLinSm)
            deviceEqMixSm += paramAlpha * (deviceEqMixTarget - deviceEqMixSm)
            roomEqMixSm += paramAlpha * (roomEqMixTarget - roomEqMixSm)
            dolbyEnvGainSm += paramAlpha * (dolbyEnvGainTarget - dolbyEnvGainSm)
            abGainLinSm += paramAlpha * (chain.limiter.abGainLin - abGainLinSm)
            strictAbRefMixSm += strictAbAlpha * (strictAbRefTarget - strictAbRefMixSm)
            if (strictAbRefMixSm >= 0.9995 && strictAbRefTarget >= 1.0) {
                strictAbRefMixSm = 1.0
            } else if (strictAbRefMixSm <= 1e-4 && strictAbRefTarget <= 0.0) {
                strictAbRefMixSm = 0.0
            }

            if (cfg.enabled) {
                // Step 1 on re-enable: comb-free single-tap delay glide 0 -> lookaheadSamples (also warms up limiter buffer),
                // then Step 2: linear crossfade wetSmooth 0 -> 1 exclusively against f.refLatencyAlignedL/R (zero comb).
                if (dryDelayTap < targetDryDelay) {
                    dryDelayTap = min(targetDryDelay, dryDelayTap + delayGlideStep)
                    wetSmooth = 0.0
                } else {
                    dryDelayTap = targetDryDelay
                    wetSmooth = min(1.0, wetSmooth + wetRampStep)
                }
            } else {
                // Step 1 on disable: linear crossfade wetSmooth 1 -> 0 exclusively against f.refLatencyAlignedL/R (zero comb),
                // then Step 2: comb-free single-tap delay glide lookaheadSamples -> 0 to reach bit-identical passthrough.
                if (wetSmooth > 0.0) {
                    dryDelayTap = targetDryDelay
                    wetSmooth = max(0.0, wetSmooth - wetRampStep)
                } else if (dryDelayTap > 0.0) {
                    dryDelayTap = max(0.0, dryDelayTap - delayGlideStep)
                }
            }

            cpuGuard.stepSample()

            f.widthGainSm = widthGainSm
            f.roomMixSm = roomMixSm
            f.rearMixSm = rearMixSm
            f.domeMixSm = domeMixSm
            f.xtcMixSm = xtcMixSm
            f.hrtfXfGainSm = hrtfXfGainSm
            f.hrtfConchaMixSm = hrtfConchaMixSm
            f.subBoostSm = subBoostSm
            f.midGainSm = midGainSm
            f.lookOutGainLinSm = lookOutGainLinSm
            f.deviceEqMixSm = deviceEqMixSm
            f.roomEqMixSm = roomEqMixSm
            f.dolbyEnvGainSm = dolbyEnvGainSm
            f.abGainLinSm = abGainLinSm
            f.strictAbRefMixSm = strictAbRefMixSm
            f.wetSmooth = wetSmooth
            f.fdnCpuFade = cpuGuard.fdnFade
            f.xtcCpuFade = cpuGuard.xtcFade
            f.qualityTier = cpuGuard.qualityTier

            val frameBuf: ByteBuffer
            if (carryLen > 0) {
                val needed = frameSize - carryLen
                inputBuffer.get(carryBytes, carryLen, needed)
                carryLen = 0
                frameScratchBuf.clear()
                frameBuf = frameScratchBuf
            } else {
                frameBuf = inputBuffer
            }

            val rawL: Double
            val rawR: Double
            when (inCh) {
                1 -> {
                    rawL = readSample(frameBuf, inEnc)
                    rawR = rawL
                    f.hasDiscreteMultichannel = false; f.frontL = 0.0; f.frontR = 0.0; f.fc = 0.0; f.lfe = 0.0; f.surL = 0.0; f.surR = 0.0
                }
                2 -> {
                    rawL = readSample(frameBuf, inEnc)
                    rawR = readSample(frameBuf, inEnc)
                    f.hasDiscreteMultichannel = false; f.frontL = 0.0; f.frontR = 0.0; f.fc = 0.0; f.lfe = 0.0; f.surL = 0.0; f.surR = 0.0
                }
                3 -> {
                    // 3.0 (FL, FR, FC)
                    val fl = readSample(frameBuf, inEnc)
                    val fr = readSample(frameBuf, inEnc)
                    val fc = readSample(frameBuf, inEnc)
                    val c = 0.70710678 * fc
                    rawL = (fl + c) * 0.70710678
                    rawR = (fr + c) * 0.70710678
                    f.hasDiscreteMultichannel = false; f.frontL = 0.0; f.frontR = 0.0; f.fc = 0.0; f.lfe = 0.0; f.surL = 0.0; f.surR = 0.0
                }
                4 -> {
                    // 4.0 Quad (FL, FR, BL, BR)
                    val fl = readSample(frameBuf, inEnc)
                    val fr = readSample(frameBuf, inEnc)
                    val bl = readSample(frameBuf, inEnc)
                    val br = readSample(frameBuf, inEnc)
                    rawL = (fl + 0.70710678 * bl) * 0.70710678
                    rawR = (fr + 0.70710678 * br) * 0.70710678
                    f.hasDiscreteMultichannel = false; f.frontL = 0.0; f.frontR = 0.0; f.fc = 0.0; f.lfe = 0.0; f.surL = 0.0; f.surR = 0.0
                }
                5 -> {
                    // 5.0 (FL, FR, FC, BL, BR)
                    val fl = readSample(frameBuf, inEnc)
                    val fr = readSample(frameBuf, inEnc)
                    val fc = readSample(frameBuf, inEnc)
                    val bl = readSample(frameBuf, inEnc)
                    val br = readSample(frameBuf, inEnc)
                    val c = 0.70710678 * fc
                    rawL = (fl + c + 0.70710678 * bl) * 0.62
                    rawR = (fr + c + 0.70710678 * br) * 0.62
                    f.hasDiscreteMultichannel = false; f.frontL = 0.0; f.frontR = 0.0; f.fc = 0.0; f.lfe = 0.0; f.surL = 0.0; f.surR = 0.0
                }
                6 -> {
                    // ITU-R BS.775 5.1 (FL, FR, FC, LFE, BL/SL, BR/SR) -> Stereo downmix + exact BS.775-scaled discrete stems
                    val fl = readSample(frameBuf, inEnc)
                    val fr = readSample(frameBuf, inEnc)
                    val fc = readSample(frameBuf, inEnc)
                    val lfe = readSample(frameBuf, inEnc)
                    val sl = readSample(frameBuf, inEnc)
                    val sr = readSample(frameBuf, inEnc)
                    val cMix = 0.70710678 * fc + 0.50 * lfe
                    rawL = (fl + cMix + 0.70710678 * sl) * 0.58
                    rawR = (fr + cMix + 0.70710678 * sr) * 0.58
                    f.hasDiscreteMultichannel = true
                    f.frontL = fl * 0.58
                    f.frontR = fr * 0.58
                    f.fc = 0.70710678 * fc * 0.58
                    f.lfe = 0.50 * lfe * 0.58
                    f.surL = 0.70710678 * sl * 0.58
                    f.surR = 0.70710678 * sr * 0.58
                }
                7 -> {
                    // 6.1 (FL, FR, FC, LFE, BC, SL, SR)
                    val fl = readSample(frameBuf, inEnc)
                    val fr = readSample(frameBuf, inEnc)
                    val fc = readSample(frameBuf, inEnc)
                    val lfe = readSample(frameBuf, inEnc)
                    val bc = readSample(frameBuf, inEnc)
                    val sl = readSample(frameBuf, inEnc)
                    val sr = readSample(frameBuf, inEnc)
                    val cMix = 0.70710678 * fc + 0.50 * lfe + 0.50 * bc
                    rawL = (fl + cMix + 0.70710678 * sl) * 0.55
                    rawR = (fr + cMix + 0.70710678 * sr) * 0.55
                    f.hasDiscreteMultichannel = true
                    f.frontL = fl * 0.55
                    f.frontR = fr * 0.55
                    f.fc = 0.70710678 * fc * 0.55
                    f.lfe = 0.50 * lfe * 0.55
                    f.surL = (0.70710678 * sl + 0.50 * bc) * 0.55
                    f.surR = (0.70710678 * sr + 0.50 * bc) * 0.55
                }
                else -> {
                    // ITU-R BS.775 7.1 (FL, FR, FC, LFE, BL, BR, SL, SR) -> Stereo downmix + exact BS.775-scaled discrete stems
                    val fl = readSample(frameBuf, inEnc)
                    val fr = readSample(frameBuf, inEnc)
                    val fc = readSample(frameBuf, inEnc)
                    val lfe = readSample(frameBuf, inEnc)
                    val bl = readSample(frameBuf, inEnc)
                    val br = readSample(frameBuf, inEnc)
                    val sl = readSample(frameBuf, inEnc)
                    val sr = readSample(frameBuf, inEnc)
                    val cMix = 0.70710678 * fc + 0.50 * lfe
                    rawL = (fl + cMix + 0.58 * (sl + bl)) * 0.52
                    rawR = (fr + cMix + 0.58 * (sr + br)) * 0.52
                    f.hasDiscreteMultichannel = true
                    f.frontL = fl * 0.52
                    f.frontR = fr * 0.52
                    f.fc = 0.70710678 * fc * 0.52
                    f.lfe = 0.50 * lfe * 0.52
                    f.surL = 0.58 * (sl + bl) * 0.52
                    f.surR = 0.58 * (sr + br) * 0.52
                }
            }

            chain.processSample(
                rawL = rawL,
                rawR = rawR,
                effPlaneSep = effPlaneSep,
                effAmb = effAmb,
                voiceSetting = cfg.voice.toDouble(),
                reducedCpuTier = reducedCpuTier,
                heritageEnabled = cfg.heritageEnabled,
            )

            // Strict Latency-Aligned A/B Reference (zero non-linearities, exact vfN + lookahead alignment)
            val procL: Double
            val procR: Double
            if (strictAbRefMixSm >= 0.9999) {
                procL = f.refLatencyAlignedL
                procR = f.refLatencyAlignedR
            } else if (strictAbRefMixSm > 1e-4) {
                procL = f.outL.toDouble() * (1.0 - strictAbRefMixSm) + f.refLatencyAlignedL * strictAbRefMixSm
                procR = f.outR.toDouble() * (1.0 - strictAbRefMixSm) + f.refLatencyAlignedR * strictAbRefMixSm
            } else {
                procL = f.outL.toDouble()
                procR = f.outR.toDouble()
            }

            // Click-free, comb-free latency-aligned wet/dry crossfade on master toggle + 10 ms fade-in after flush/seek
            var finL: Float
            var finR: Float
            if (wetSmooth >= 0.9999) {
                finL = procL.toFloat()
                finR = procR.toFloat()
            } else if (wetSmooth > 1e-6) {
                // Pure latency-aligned crossfade against f.refLatencyAlignedL/R (exact 0-sample offset -> zero comb filtering)
                finL = (f.refLatencyAlignedL * (1.0 - wetSmooth) + procL * wetSmooth).toFloat()
                finR = (f.refLatencyAlignedR * (1.0 - wetSmooth) + procR * wetSmooth).toFloat()
            } else if (isNextOrCustom && dryDelayTap > 1e-4) {
                // Single-tap fractional delay glide between lookaheadSamples and 0 (never sums two time-shifted copies -> zero comb)
                finL = chain.limiter.readDryRefL(dryDelayTap).toFloat()
                finR = chain.limiter.readDryRefR(dryDelayTap).toFloat()
            } else {
                finL = rawL.toFloat()
                finR = rawR.toFloat()
            }
            if (modeSwitchPhase == 1) {
                val fadeOut = (1.0 - modeSwitchPos.toDouble() / modeSwitchFrames.toDouble()).coerceIn(0.0, 1.0).toFloat()
                finL *= fadeOut
                finR *= fadeOut
                modeSwitchPos++
            } else if (modeSwitchPhase == 2) {
                val fadeIn = (modeSwitchPos.toDouble() / modeSwitchFrames.toDouble()).coerceIn(0.0, 1.0).toFloat()
                finL *= fadeIn
                finR *= fadeIn
                modeSwitchPos++
                if (modeSwitchPos >= modeSwitchFrames) {
                    modeSwitchPhase = 0
                    modeSwitchPos = 0
                }
            }
            if (flushFadePos < flushFadeFrames) {
                val fade = (flushFadePos.toDouble() / flushFadeFrames.toDouble()).toFloat()
                finL *= fade
                finR *= fade
                flushFadePos++
            }

            chain.limiter.trackFinalOutput(finL, finR)

            if (isFloatOut) {
                outBuf.putFloat(finL)
                if (isStereoOut) outBuf.putFloat(finR)
            } else {
                val applyDither = wetSmooth > 1e-6 && isNextOrCustom
                outBuf.putShort(floatToPcm16(finL, applyDither))
                if (isStereoOut) outBuf.putShort(floatToPcm16(finR, applyDither))
            }

            telemetryCounter++
            if (telemetryCounter >= telemetryIntervalFrames) {
                telemetryCounter = 0
                emitTelemetrySnapshot(isNextOrCustom, cfg, f.deviceProfile, f.look.label)
            }
        }

            if (modeSwitchPhase == 1 && modeSwitchPos >= modeSwitchFrames) {
                // Exact zero crossing reached -> switch mode/output atomically and begin 8 ms fade-in
                chain.reset()
                chain.invalidateFilterCache()
                dryDelayTap = if (reqIsNextOrCustom) chain.limiter.lookaheadSamples.toDouble() else 0.0
                lastActiveIsNextOrCustom = reqIsNextOrCustom
                lastActiveExternal = reqIsExternalEffective
                latchedConfig = reqCfg
                modeSwitchPhase = 2
                modeSwitchPos = 0
            }
            framesRemaining -= chunkFrames
        }

        if (inputBuffer.hasRemaining()) {
            val rem = inputBuffer.remaining()
            inputBuffer.get(carryBytes, 0, rem)
            carryLen = rem
        }
        outBuf.flip()

        // Measure per-block CPU load against real-time audio budget
        val f = chain.frame
        val elapsedNs = System.nanoTime() - blockStartNs
        cpuGuard.onBlockCompleted(elapsedNs, frameCount, sampleRateHz)
        lastCpuLoadPct = (cpuGuard.cpuLoadRatio * 100.0).toFloat()
        lastQualityTier = cpuGuard.qualityTier
        lastVocGate = f.vocGateSmooth.toFloat()
        lastHarmonicity = f.stftHarmonicity.toFloat()
        lastSpeakerChangeScore = f.stftSpeakerChange.toFloat()
        lastSyllabicMod = f.stftSyllabicMod.toFloat()
        lastXtcUs = (f.xtcTauS * 1e6).toFloat()
        lastStemVoice = f.stemVoice.toFloat()
        lastStemSfx = f.stemSfx.toFloat()
        lastStemMusic = f.stemMusic.toFloat()
        lastStemAmb = f.stemAmb.toFloat()
        lastStemBassClean = f.stemBassClean.toFloat()
        lastStemLowOverlap = f.stemLowOverlap.toFloat()
        lastStemVoiceMasking = f.stemVoiceMasking.toFloat()
        neuralBackendName = chain.stft.neuralSeparator.backendName
        lastNeuralInferenceUs = chain.stft.neuralSeparator.lastInferenceUs.toLong()
    }

    private fun emitTelemetrySnapshot(
        isNextOrCustom: Boolean,
        cfg: DspConfig,
        devProfile: DeviceProfileSpec,
        lookLabel: String?,
    ) {
        val f = chain.frame
        chain.limiter.consumeWindowMetrics(windowMetricsBuf)
        val reportedDb = if (isNextOrCustom && cfg.abMatchEnabled) chain.limiter.abGainDbSmooth.toFloat() else 0f
        val scene = buildSceneLabel(
            speechProb = f.speechProb,
            isImpact = f.isImpact,
            profileLabel = if (isNextOrCustom) devProfile.label else "",
            isExternal = f.isExternalEffective,
            lookLabel = lookLabel,
        )
        val truePeakDb = windowMetricsBuf[0]
        val inCrestDb = windowMetricsBuf[1]
        val outCrestDb = windowMetricsBuf[2]
        val crestDropDb = (inCrestDb - outCrestDb).coerceAtLeast(0f)
        val corr = windowMetricsBuf[3]
        val width = windowMetricsBuf[4]
        val xtcUs = (f.xtcTauS * 1e6).toFloat()
        val vocGate = f.vocGateSmooth.toFloat()
        val harmonicity = f.stftHarmonicity.toFloat()
        val spkChange = f.stftSpeakerChange.toFloat()
        val cpuPct = (cpuGuard.cpuLoadRatio * 100.0).toFloat()
        val tier = cpuGuard.qualityTier
        val stemVoice = f.stemVoice.toFloat()
        val stemSfx = f.stemSfx.toFloat()
        val stemMusic = f.stemMusic.toFloat()
        val stemAmb = f.stemAmb.toFloat()
        val backendName = chain.stft.neuralSeparator.backendName
        val inferUs = chain.stft.neuralSeparator.lastInferenceUs.toLong()

        lastAbGainDb = reportedDb
        lastAbScene = scene
        lastTruePeakDb = truePeakDb
        lastInCrestDb = inCrestDb
        lastOutCrestDb = outCrestDb
        lastCrestDropDb = crestDropDb
        lastCorrelation = corr
        lastStereoWidth = width
        lastXtcUs = xtcUs
        lastVocGate = vocGate
        lastHarmonicity = harmonicity
        lastSpeakerChangeScore = spkChange
        lastCpuLoadPct = cpuPct
        lastQualityTier = tier
        lastStemVoice = stemVoice
        lastStemSfx = stemSfx
        lastStemMusic = stemMusic
        lastStemAmb = stemAmb
        neuralBackendName = backendName
        lastNeuralInferenceUs = inferUs

        val snap = TelemetrySnapshot(
            timestampMs = System.currentTimeMillis(),
            scene = scene,
            abGainDb = reportedDb,
            crestInDb = inCrestDb,
            crestOutDb = outCrestDb,
            crestDropDb = crestDropDb,
            truePeakDb = truePeakDb,
            corrLr = corr,
            stereoWidth = width,
            xtcUs = xtcUs,
            vocGate = vocGate,
            harmonicity = harmonicity,
            speakerChange = spkChange,
            cpuLoadPct = cpuPct,
            qualityTier = tier,
            stemVoice = stemVoice,
            stemSfx = stemSfx,
            stemMusic = stemMusic,
            stemAmb = stemAmb,
            neuralBackend = backendName,
            neuralInferenceUs = inferUs,
        )
        telemetryCsvLogger.append(snap)
        onTelemetry(reportedDb, scene)
        onTelemetrySnapshot(snap)
    }

    private fun buildSceneLabel(
        speechProb: Double,
        isImpact: Boolean,
        profileLabel: String,
        isExternal: Boolean,
        lookLabel: String? = null,
    ): String {
        val base = when {
            lookLabel != null && isImpact -> "$lookLabel · Impact"
            lookLabel != null && speechProb > 0.45 -> "$lookLabel · Voix"
            lookLabel != null -> lookLabel
            isImpact -> "Impact"
            speechProb > 0.45 -> "Voix"
            else -> "Cinéma"
        }
        return when {
            profileLabel.isNotBlank() -> "$base · $profileLabel"
            isExternal -> "$base · Casque"
            else -> base
        }
    }

    override fun onQueueEndOfStream() {
        carryLen = 0
        if (bypassPassthroughActive || !config.enabled || !paramsInitialized) {
            return
        }
        val tailFrames = chain.totalLatencySamples
        if (tailFrames <= 0) return
        val outCh = if (channelCount >= 2) 2 else 1
        val outBytesPerSample = if (outEncoding == C.ENCODING_PCM_FLOAT) 4 else 2
        val outBuf = replaceOutputBuffer(tailFrames * outBytesPerSample * outCh).order(ByteOrder.nativeOrder())
        val cfg = config
        val effPlaneSep = when (cfg.calMode) {
            AuraCalMode.V66 -> 0.0
            AuraCalMode.CURRENT, AuraCalMode.NEXT -> 1.0
            AuraCalMode.CUSTOM -> cfg.calPlaneSep.toDouble().coerceIn(0.50, 1.80)
        }
        val isNextOrCustom = cfg.calMode == AuraCalMode.NEXT || cfg.calMode == AuraCalMode.CUSTOM
        val effAmb = if (isNextOrCustom) cfg.calAmbClarity.toDouble().coerceIn(0.50, 1.80) else 1.0
        val reducedCpuTier = cpuGuard.qualityTier >= 1
        val isFloatOut = outEncoding == C.ENCODING_PCM_FLOAT
        val isStereoOut = outCh == 2
        val f = chain.frame
        f.hasDiscreteMultichannel = false; f.fc = 0.0; f.lfe = 0.0; f.surL = 0.0; f.surR = 0.0
        for (i in 0 until tailFrames) {
            chain.processSample(
                rawL = 0.0,
                rawR = 0.0,
                effPlaneSep = effPlaneSep,
                effAmb = effAmb,
                voiceSetting = cfg.voice.toDouble(),
                reducedCpuTier = reducedCpuTier,
                heritageEnabled = cfg.heritageEnabled,
            )
            val finL = (f.outL.toDouble() * wetSmooth).toFloat()
            val finR = (f.outR.toDouble() * wetSmooth).toFloat()
            if (isFloatOut) {
                outBuf.putFloat(finL)
                if (isStereoOut) outBuf.putFloat(finR)
            } else {
                val applyDither = wetSmooth > 1e-6 && isNextOrCustom
                outBuf.putShort(floatToPcm16(finL, applyDither))
                if (isStereoOut) outBuf.putShort(floatToPcm16(finR, applyDither))
            }
        }
        outBuf.flip()
    }

    private fun readSample(buf: ByteBuffer, encoding: Int): Double = when (encoding) {
        C.ENCODING_PCM_FLOAT -> buf.float.toDouble()
        C.ENCODING_PCM_32BIT -> buf.int.toDouble() / 2147483648.0
        C.ENCODING_PCM_24BIT -> {
            val b0 = buf.get().toInt() and 0xFF
            val b1 = buf.get().toInt() and 0xFF
            val b2 = buf.get().toInt() // sign-extended MSB in little-endian 24-bit PCM
            val sample24 = (b2 shl 16) or (b1 shl 8) or b0
            sample24.toDouble() / 8388608.0
        }
        else -> buf.short.toDouble() / 32768.0
    }

    /** Zero-alloc triangular-PDF (+/-1.0 LSB) dither generator using xorshift32. */
    private fun nextTpdfLsb(): Float {
        var s = ditherSeed
        s = s xor (s shl 13)
        s = s xor (s ushr 17)
        s = s xor (s shl 5)
        val u1 = (s ushr 8) * (1.0f / 16777216.0f)
        s = s xor (s shl 13)
        s = s xor (s ushr 17)
        s = s xor (s shl 5)
        val u2 = (s ushr 8) * (1.0f / 16777216.0f)
        ditherSeed = s
        return u1 - u2
    }

    internal fun floatToPcm16(x: Float, applyDither: Boolean = false): Short {
        val clamped = x.coerceIn(-1f, 1f)
        val dithered = if (applyDither && kotlin.math.abs(clamped) >= 1e-7f) {
            clamped * 32767f + nextTpdfLsb()
        } else {
            clamped * 32767f
        }
        val scaled = dithered.roundToInt().coerceIn(-32768, 32767)
        return scaled.toShort()
    }

    companion object {
        private val jitWarmedUp = AtomicBoolean(false)

        /**
         * One-shot off-audio-thread JIT warm-up for STFT, Spatial, SubBass and Limiter hot loops so
         * cold ART compilation never stalls the first seconds of ExoPlayer AudioTrack playback.
         */
        fun warmUpJitOnce() {
            if (!jitWarmedUp.compareAndSet(false, true)) return
            runCatching {
                val proc = AuraNativeDspProcessor()
                proc.updateConfig(DspConfig())
                proc.configure(AudioProcessor.AudioFormat(48_000, 2, C.ENCODING_PCM_FLOAT))
                proc.flush()
                val frames = 2048
                val buf = ByteBuffer.allocateDirect(frames * 2 * 4).order(ByteOrder.nativeOrder())
                for (i in 0 until frames) {
                    val t = i / 48_000.0
                    buf.putFloat((0.08 * kotlin.math.sin(2.0 * PI * 440.0 * t)).toFloat())
                    buf.putFloat((0.06 * kotlin.math.sin(2.0 * PI * 880.0 * t)).toFloat())
                }
                buf.flip()
                proc.queueInput(buf)
                proc.getOutput()
                proc.reset()
            }
        }
    }
}
