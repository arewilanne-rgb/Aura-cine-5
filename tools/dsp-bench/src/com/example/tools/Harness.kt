package com.example.tools

import androidx.media3.common.C
import androidx.media3.common.audio.AudioProcessor
import com.example.data.AuraCalMode
import com.example.data.AuraDeviceProfile
import com.example.data.AuraSoundLook
import com.example.player.AuraNativeDspProcessor
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.sin

/**
 * dsp-bench: drives the real AuraNativeDspProcessor on raw f32le stereo files, off-Android.
 *
 * Usage: harness <in.raw> <out.raw>
 * Portrait mode: -Daura.landscape=false
 *
 * Runs 1 s of prime-up (modulated 210 Hz sine) so STFT/A-B/detectors reach steady state
 * before the measured scene; the prime audio is discarded. Does NOT attach an Android
 * Context, so the neural stem separator runs in its documented inline synchronous JVM mode.
 */
object Harness {
    const val SR = 48000

    fun defaultConfig() = AuraNativeDspProcessor.DspConfig(
        enabled = true,
        calMode = AuraCalMode.NEXT,
        voice = 0.66f,
        bass = 0.55f,
        immersion = 0.54f,
        loud = true,
        heightSound = true,
        abMatchEnabled = true,
        tabS8UltraCalEnabled = true,
        isExternalOutput = false,
        isLandscape = System.getProperty("aura.landscape", "true") == "true",
        deviceProfile = AuraDeviceProfile.TAB_S8_ULTRA,
        look = AuraSoundLook.NONE,
    )

    fun run(input: FloatArray, blockFrames: Int = 512): FloatArray {
        val processor = AuraNativeDspProcessor()
        processor.updateConfig(defaultConfig())
        val format = AudioProcessor.AudioFormat(SR, 2, C.ENCODING_PCM_FLOAT)
        processor.configure(format)
        processor.flush()

        val totalFrames = input.size / 2
        val out = FloatArray(totalFrames * 2)
        var outPos = 0
        var framePos = 0

        val primeFrames = SR
        var primePhase = 0.0

        while (framePos < totalFrames + primeFrames) {
            val isPrime = framePos < primeFrames
            val count = minOf(blockFrames, (totalFrames + primeFrames) - framePos)
            val inBuf = ByteBuffer.allocate(count * 2 * 4).order(ByteOrder.nativeOrder())
            for (i in 0 until count) {
                if (isPrime) {
                    val s = (0.12 * sin(2.0 * Math.PI * 210.0 * primePhase) * (0.6 + 0.4 * sin(2.0 * Math.PI * 0.7 * primePhase)))
                    primePhase += 1.0 / SR
                    inBuf.putFloat(s.toFloat())
                    inBuf.putFloat(s.toFloat())
                } else {
                    val src = (framePos - primeFrames + i) * 2
                    inBuf.putFloat(input[src])
                    inBuf.putFloat(input[src + 1])
                }
            }
            inBuf.flip()
            processor.queueInput(inBuf)
            val outBuf = processor.output
            val fb = outBuf.order(ByteOrder.nativeOrder()).asFloatBuffer()
            val chunk = FloatArray(fb.remaining())
            fb.get(chunk)
            if (!isPrime) {
                val keep = minOf(chunk.size, out.size - outPos)
                System.arraycopy(chunk, 0, out, outPos, keep)
                outPos += keep
            }
            framePos += count
        }
        println(
            "TELEMETRY truePeakDb=${processor.lastTruePeakDb} inCrestDb=${processor.lastInCrestDb} " +
                "outCrestDb=${processor.lastOutCrestDb} corr=${processor.lastCorrelation} " +
                "width=${processor.lastStereoWidth} xtcUs=${processor.lastXtcUs} " +
                "latencySamples=${processor.totalLatencySamples} qualityTier=${processor.lastQualityTier}"
        )
        return out
    }

    fun loadRaw(path: String): FloatArray {
        val bytes = File(path).readBytes()
        val fb = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val out = FloatArray(fb.remaining())
        fb.get(out)
        return out
    }

    fun saveRaw(path: String, data: FloatArray) {
        val bb = ByteBuffer.allocate(data.size * 4).order(ByteOrder.nativeOrder())
        val fb = bb.asFloatBuffer()
        fb.put(data)
        File(path).writeBytes(bb.array())
    }
}

fun main(args: Array<String>) {
    if (args.size < 2) {
        println("usage: harness <in.raw> <out.raw>")
        return
    }
    val input = Harness.loadRaw(args[0])
    val out = Harness.run(input)
    Harness.saveRaw(args[1], out)
    var bad = 0
    var peak = 0.0
    for (v in out) {
        if (!v.isFinite()) bad++
        if (abs(v.toDouble()) > peak) peak = abs(v.toDouble())
    }
    println("OK frames=${out.size / 2} peak=$peak nonFinite=$bad")
}
