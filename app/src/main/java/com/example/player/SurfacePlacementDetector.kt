package com.example.player

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.SystemClock
import com.example.data.AuraSurfaceMode
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.sqrt

/**
 * Zero-permission IMU accelerometer detector for automatic physical surface placement
 * (TABLE / BED_SOFA / HANDHELD) with 2.5 s hysteresis so brief gestures or taps never
 * flicker the acoustic EQ profile.
 */
class SurfacePlacementDetector(context: Context) {

    /**
     * Pure JVM-testable gravity-tilt + micro-tremor classifier.
     * - Flat & stationary (tilt < 14 deg, dynamic jitter < 0.045 m/s^2) -> TABLE
     * - Tilted & active micro-motion (tilt >= 18 deg, jitter >= 0.055 m/s^2) -> HANDHELD
     * - Tilted & resting steadily (tilt >= 14 deg, jitter < 0.045 m/s^2) -> BED_SOFA
     * Requires [holdMs] continuous confirmation before committing any mode transition.
     */
    class Classifier(private val holdMs: Long = DEFAULT_HOLD_MS) {
        private var hasGravity = false
        private var gx = 0.0
        private var gy = 0.0
        private var gz = 9.81
        private var dynEnv = 0.0

        private var committed: AuraSurfaceMode = AuraSurfaceMode.NEUTRAL
        private var pending: AuraSurfaceMode = AuraSurfaceMode.NEUTRAL
        private var pendingSinceMs: Long = -1L

        fun reset() {
            hasGravity = false
            gx = 0.0
            gy = 0.0
            gz = 9.81
            dynEnv = 0.0
            committed = AuraSurfaceMode.NEUTRAL
            pending = AuraSurfaceMode.NEUTRAL
            pendingSinceMs = -1L
        }

        fun currentMode(): AuraSurfaceMode = committed

        fun classifySample(ax: Float, ay: Float, az: Float, nowMs: Long): AuraSurfaceMode {
            if (!ax.isFinite() || !ay.isFinite() || !az.isFinite()) return committed
            val x = ax.toDouble()
            val y = ay.toDouble()
            val z = az.toDouble()

            if (!hasGravity) {
                gx = x
                gy = y
                gz = z
                hasGravity = true
                dynEnv = 0.0
            } else {
                val alpha = 0.12
                gx += alpha * (x - gx)
                gy += alpha * (y - gy)
                gz += alpha * (z - gz)
                val gMag = sqrt(gx * gx + gy * gy + gz * gz)
                val aMag = sqrt(x * x + y * y + z * z)
                val dyn = abs(aMag - gMag)
                dynEnv += 0.14 * (dyn - dynEnv)
            }

            val gNorm = sqrt(gx * gx + gy * gy + gz * gz)
            if (gNorm < 2.0) return committed

            val cosFlat = (abs(gz) / gNorm).coerceIn(0.0, 1.0)
            val tiltDeg = acos(cosFlat) * (180.0 / PI)

            val instant = when {
                tiltDeg < 14.0 && dynEnv < 0.045 -> AuraSurfaceMode.TABLE
                tiltDeg >= 18.0 && dynEnv >= 0.055 -> AuraSurfaceMode.HANDHELD
                tiltDeg >= 14.0 && dynEnv < 0.045 -> AuraSurfaceMode.BED_SOFA
                else -> if (pending != AuraSurfaceMode.NEUTRAL) pending else committed
            }

            if (instant == AuraSurfaceMode.NEUTRAL) return committed

            if (instant == committed) {
                pending = committed
                pendingSinceMs = -1L
                return committed
            }

            if (instant != pending || pendingSinceMs < 0L) {
                pending = instant
                pendingSinceMs = nowMs
            } else if (nowMs - pendingSinceMs >= holdMs) {
                committed = instant
                pendingSinceMs = -1L
            }
            return committed
        }
    }

    private val sensorManager: SensorManager? =
        context.applicationContext.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    private val accelerometer: Sensor? = sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val classifier = Classifier()
    private var running = false
    private var listener: SensorEventListener? = null

    fun start(onSurfaceChanged: (AuraSurfaceMode) -> Unit) {
        if (running) return
        val sm = sensorManager ?: return
        val sensor = accelerometer ?: return
        classifier.reset()
        var lastEmitted = AuraSurfaceMode.NEUTRAL
        val evListener = object : SensorEventListener {
            override fun onSensorChanged(event: SensorEvent) {
                val vals = event.values
                if (vals.size < 3) return
                val mode = classifier.classifySample(
                    vals[0],
                    vals[1],
                    vals[2],
                    SystemClock.elapsedRealtime(),
                )
                if (mode != lastEmitted) {
                    lastEmitted = mode
                    onSurfaceChanged(mode)
                }
            }

            override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
        }
        val registered = runCatching {
            sm.registerListener(evListener, sensor, SensorManager.SENSOR_DELAY_UI)
        }.getOrDefault(false)
        if (registered) {
            listener = evListener
            running = true
        }
    }

    fun stop() {
        if (!running) return
        running = false
        val l = listener
        listener = null
        if (l != null) {
            runCatching { sensorManager?.unregisterListener(l) }
        }
        classifier.reset()
    }

    companion object {
        const val DEFAULT_HOLD_MS = 2500L
    }
}
